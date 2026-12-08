"""Data-root checks shared by preflight, run and calibrate."""

import csv
import hashlib
import json
from pathlib import Path

KIT_ROOT = Path(__file__).resolve().parent
SRC_ROOT = KIT_ROOT.parent
CONFIG = KIT_ROOT / "configs" / "hcrc_native_seven_v1.json"
SPLITS = ("train", "eval", "test")
SEED = 576
# exports/splits/*.json inside updated-top10-sol-v1/build/dist/exports.tar.gz
# (sha256 375761d7d06fd9c98ba7fc8a1c161e7e2aea20faaee3840d707ad80b832859e9).
EXPECTED_SPLIT_SHA256 = {
    "train": "1616e39148bb127923619cd9eae0ee949f0ea40dbe635db2a814cccb7117378b",
    "eval": "fde5331d9b002aa14da0e226a1d36a008c906a41fb802b2a8544351229889938",
    "test": "97623c6ce48cb7a44f76867cf01489e7ae69dd382af7e1895b5d4756895388af",
}
EXPECTED_ROWS = {"train": 2791, "eval": 2664, "test": 2667}
EXPECTED_GAP_ROWS = 90  # q6ec2, eval, qc/qc_rows.csv row_flag=flagged


class DataRootError(RuntimeError):
    pass


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check_data_root(root):
    """Confirm ``root/exports`` is the updated-top10-sol-v1 export. Returns a summary dict."""
    root = Path(root).resolve()
    exports = root / "exports"
    if not (exports / "splits").is_dir():
        raise DataRootError(f"{exports / 'splits'} not found; --data-root must hold the extracted exports/")
    hashes = {}
    for split in SPLITS:
        path = exports / "splits" / f"{split}.json"
        if not path.is_file():
            raise DataRootError(f"missing {path}")
        hashes[split] = sha256_file(path)
        if hashes[split] != EXPECTED_SPLIT_SHA256[split]:
            raise DataRootError(f"{path} sha256 {hashes[split]} is not the updated-top10-sol-v1 split")
    return {"data_root": str(root), "split_sha256": hashes, "build_info": (exports / "BUILD_INFO.json").is_file(),
            "qc_rows": (exports / "qc" / "qc_rows.csv").is_file()}


def flagged_rows(root):
    """sample_ids the build flagged (truncated q6ec2 source mix); failures expected there."""
    path = Path(root) / "exports" / "qc" / "qc_rows.csv"
    with open(path, newline="", encoding="utf-8") as handle:
        return {row["sample_id"] for row in csv.DictReader(handle) if row["row_flag"] == "flagged"}


def load_config():
    from baselines.prompts import load_config as load
    return load(CONFIG)


def kit_info():
    path = SRC_ROOT.parent / "KIT_INFO.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def package_versions():
    import importlib
    import sys
    versions = {"python": sys.version.split()[0]}
    for name in ("numpy", "torch", "transformers", "accelerate", "huggingface_hub"):
        try:
            versions[name] = importlib.import_module(name).__version__
        except Exception:  # noqa: BLE001 - absence is what gets recorded
            versions[name] = None
    return versions
