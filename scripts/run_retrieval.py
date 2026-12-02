"""Run the BM25 + semantic Touché retrieval pipeline."""
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ir_code.retrieval.pipeline import main

if __name__ == "__main__":
    main()
