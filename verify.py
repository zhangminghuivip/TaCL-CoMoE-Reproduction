"""Verify the archived run, or rebuild its adapter with Python 3.10+."""
import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ADAPTER = "f3e08461ba49f8f7de8cd473b35835964f3b670d1cbd4441d94e8757933fd4d4"
TRUTH = "chatglm3-moelora-new/datasets/test_all4true_tasks.json"
PRED = ROOT / "test_predictions.json"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify():
    for line in (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        path = ROOT / name
        require(path.resolve().parent == ROOT, name)
        require(hashlib.sha256(path.read_bytes()).hexdigest() == expected, name)
    with zipfile.ZipFile(ROOT / "experiment.zip") as archive:
        require(archive.testzip() is None, "archive is damaged")
        keys = set()
        exact = 0
        with archive.open(TRUTH) as gold, PRED.open("rb") as preds:
            for a, b in zip(gold, preds, strict=True):
                r, p = json.loads(a), json.loads(b)
                key = (r["task_type"], r["sample_id"])
                require(key not in keys and dict(p, target=r["target"]) == r, key)
                keys.add(key)
                exact += p["target"] == r["target"]
    require((len(keys), exact) == (14988, 7645), "record counts changed")
    print("Verified 14988 aligned rows, 7645 exact text matches.")


def adapter(save=False):
    parts = [ROOT / f"adapter.bin.{i:03d}" for i in range(1, 7)]
    h = hashlib.sha256()
    for p in parts:
        h.update(p.read_bytes())
    require(h.hexdigest() == ADAPTER, "invalid adapter parts")
    print("Adapter SHA-256 verified:", h.hexdigest())
    if save:
        dest = ROOT / "checkpoint-5713"
        dest.mkdir(exist_ok=False)
        with (dest / "adapter_model.bin").open("xb") as out:
            for p in parts:
                with p.open("rb") as src:
                    shutil.copyfileobj(src, out)
        shutil.copyfile(ROOT / "adapter_config.json", dest / "adapter_config.json")
        print("Restored", dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--restore", action="store_true", help="write adapter files to a new directory")
    args = parser.parse_args()
    verify()
    adapter(args.restore)
