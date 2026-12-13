"""One isolated native DeepSWE attempt owned by the collector."""
from pathlib import Path
import sys

from .collection import worker

if __name__ == "__main__":
    raise SystemExit(worker(Path(sys.argv[1])))
