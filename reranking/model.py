"""Initialize and train the cross-encoder reranker and score candidates."""

from __future__ import annotations



import math

import random

from typing import Dict, Iterable, List, Optional, Sequence, Tuple



from ir_code.common import log

from ir_code.config import CRITERIA

from ir_code.reranking.data import format_pair_text, sample_topic_rows



def make_model_classes(torch, nn, AutoModelForSequenceClassification):
    class MultiTaskPairScorer(nn.Module):
        def __init__(self, model_name: str):
            super().__init__()
            pretrained = AutoModelForSequenceClassification.from_pretrained(model_name)
            self.encoder = pretrained.base_model
            self.pretrained_relevance_head = pretrained.classifier
            self.dropout = getattr(pretrained, "dropout", nn.Dropout(0.1))
            hidden_size = pretrained.config.hidden_size
            self.residual_head = nn.Linear(hidden_size, len(CRITERIA))
            # Start from the pretrained MS MARCO score for relevance. The
            # quality/coherence outputs learn task-specific residuals.
            nn.init.zeros_(self.residual_head.weight)
            nn.init.zeros_(self.residual_head.bias)

        def forward(self, input_ids, attention_mask, token_type_ids=None):
            kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
            if token_type_ids is not None:
                kwargs["token_type_ids"] = token_type_ids
            output = self.encoder(**kwargs, return_dict=True)
            pooled = output.pooler_output
            if pooled is None:
                pooled = output.last_hidden_state[:, 0, :]
            representation = self.dropout(pooled)
            prior_relevance = self.pretrained_relevance_head(representation)
            residual = self.residual_head(representation)
            return torch.cat([prior_relevance + residual[:, :1], residual[:, 1:]], dim=1)

    return MultiTaskPairScorer

def neural_loss(torch, functional, prediction, targets, masks, pairwise_weight: float):
    active = masks.bool()
    if active.any():
        point_loss = functional.smooth_l1_loss(prediction[active], targets[active])
    else:
        point_loss = prediction.sum() * 0.0
    rank_losses = []
    count = prediction.shape[0]
    for column in range(len(CRITERIA)):
        usable = active[:, column]
        if int(usable.sum()) < 2:
            continue
        target_delta = targets[usable, column][:, None] - targets[usable, column][None, :]
        predicted_delta = prediction[usable, column][:, None] - prediction[usable, column][None, :]
        upper_local = torch.triu(torch.ones_like(target_delta, dtype=torch.bool), diagonal=1)
        different = upper_local & (target_delta != 0)
        if different.any():
            signed = torch.sign(target_delta[different])
            rank_losses.append(functional.softplus(-signed * predicted_delta[different]).mean())
    pairwise = torch.stack(rank_losses).mean() if rank_losses else point_loss * 0.0
    return point_loss + pairwise_weight * pairwise

def fit_fold_model(train_rows, dev_rows, args, fold_num: int):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    rng = random.Random(args.seed + fold_num)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    ModelClass = make_model_classes(torch, nn, AutoModelForSequenceClassification)
    model = ModelClass(args.model_name)
    use_cuda = torch.cuda.is_available()
    if use_cuda:
        torch.cuda.set_device(0)
        model = model.to(torch.device("cuda:0"))
        if torch.cuda.device_count() > 1:
            log(f"Fold {fold_num}: using DataParallel across {torch.cuda.device_count()} visible GPUs")
            model = nn.DataParallel(model, device_ids=list(range(torch.cuda.device_count())))
        device = torch.device("cuda:0")
    else:
        log("WARNING: CUDA is unavailable; cross-encoder training will use CPU")
        device = torch.device("cpu")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=use_cuda)

    train_topics = sorted(train_rows)
    best_loss = float("inf")
    best_state = None
    stale_epochs = 0

    def run_examples(rows: List[dict], training: bool) -> float:
        if not rows:
            return float("nan")
        losses = []
        batch_size = args.batch_size
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            encoded = tokenizer(
                [r["query"] for r in batch], [format_pair_text(r) for r in batch],
                padding=True, truncation=True, max_length=args.max_length, return_tensors="pt",
            )
            encoded = {key: value.to(device) for key, value in encoded.items()}
            targets = torch.tensor([r["targets"] for r in batch], dtype=torch.float32, device=device)
            masks = torch.tensor([r["mask"] for r in batch], dtype=torch.bool, device=device)
            with torch.set_grad_enabled(training):
                with torch.cuda.amp.autocast(enabled=use_cuda):
                    prediction = model(**encoded)
                    loss = neural_loss(torch, F, prediction.float(), targets, masks, args.pairwise_weight)
                if training:
                    optimizer.zero_grad(set_to_none=True)
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
            losses.append(float(loss.detach().cpu()))
        return sum(losses) / max(1, len(losses))

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_losses = []
        for qid in train_topics:
            selected = sample_topic_rows(train_rows[qid], args.max_train_pairs_per_topic, rng)
            rng.shuffle(selected)
            for start in range(0, len(selected), args.batch_size):
                loss = run_examples(selected[start:start + args.batch_size], training=True)
                if math.isfinite(loss):
                    epoch_losses.append(loss)
        train_loss = sum(epoch_losses) / max(1, len(epoch_losses))

        model.eval()
        with torch.no_grad():
            val_losses = []
            for qid in sorted(dev_rows):
                selected = sample_topic_rows(dev_rows[qid], args.max_dev_pairs_per_topic, rng)
                loss = run_examples(selected, training=False)
                if math.isfinite(loss):
                    val_losses.append(loss)
        val_loss = sum(val_losses) / max(1, len(val_losses)) if val_losses else train_loss
        log(f"Fold {fold_num}, epoch {epoch}/{args.epochs}: train loss={train_loss:.5f}, dev loss={val_loss:.5f}")

        if val_loss < best_loss:
            best_loss = val_loss
            core = model.module if isinstance(model, nn.DataParallel) else model
            best_state = {key: value.detach().cpu().clone() for key, value in core.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= args.patience:
                log(f"Fold {fold_num}: stopping after {stale_epochs} non-improving dev epochs")
                break

    if best_state is not None:
        core = model.module if isinstance(model, nn.DataParallel) else model
        core.load_state_dict(best_state)
    model.eval()

    def score_rows(rows: Dict[str, List[dict]]) -> Dict[str, Dict[str, List[float]]]:
        output: Dict[str, Dict[str, List[float]]] = {}
        with torch.no_grad():
            for qid, topic_candidates in rows.items():
                values: List[List[float]] = []
                for start in range(0, len(topic_candidates), args.batch_size):
                    batch = topic_candidates[start:start + args.batch_size]
                    encoded = tokenizer(
                        [r["query"] for r in batch], [format_pair_text(r) for r in batch],
                        padding=True, truncation=True, max_length=args.max_length, return_tensors="pt",
                    )
                    encoded = {key: value.to(device) for key, value in encoded.items()}
                    with torch.cuda.amp.autocast(enabled=use_cuda):
                        prediction = model(**encoded)
                    values.extend(prediction.float().cpu().numpy().tolist())
                output[qid] = {row["pair"]: value for row, value in zip(topic_candidates, values)}
        return output

    if args.keep_fold_checkpoints:
        output_dir = args.output_dir
        output_dir.mkdir(parents=True, exist_ok=True)
        core = model.module if isinstance(model, nn.DataParallel) else model
        torch.save(core.state_dict(), output_dir / f"fold_{fold_num}_model.pt")
    return score_rows

def predict_candidates(score_rows_fn, candidates, topics, qids):
    input_rows = {}
    for qid in qids:
        if qid not in topics:
            continue
        input_rows[qid] = [dict(row, query=topics[qid]) for row in candidates.get(qid, [])]
    return score_rows_fn(input_rows)
