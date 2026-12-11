import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

for rel_path in ("models/smpl_model/smpl", "models/smal_model"):
    full_path = str(REPO_ROOT / rel_path)
    if full_path not in sys.path:
        sys.path.insert(0, full_path)