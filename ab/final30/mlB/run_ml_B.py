import sys, json, runpy
from pathlib import Path
ROOT = Path(r"c:/Users/kelly/OneDrive/Desktop/hkt-2026")
sys.path.insert(0, str(ROOT / "ithackathon-2026-nesting"))
sys.path.insert(0, str(ROOT / "ithackathon-2026-nesting" / "scripts"))
import train_ml
a = {json.loads(l)["idx"] for l in open(ROOT / "ml/data/labels.jsonl", encoding="utf8") if l.strip()}
train_ml._fetch_teammate_indices = lambda: a | {186, 496, 767}
if __name__ == "__main__":
    out = str(ROOT / "ab/final30/mlB")
    sys.argv = ["train_ml.py", "--samples", "240", "--labels", out + "/labels_B.jsonl", "--out", out + "/models_B.json"]
    train_ml.main()
