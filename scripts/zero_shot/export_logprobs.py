"""Copy the per-tag log-probs of scored runs into compact files for the repo.

    python scripts/zero_shot/export_logprobs.py RUNS_DIR

RUNS_DIR holds the run folders written by
``python -m baselines --backend qwen --score-labels --config baselines/configs/hcrc_native_six_v1.json``:
train, eval, test, test-pitch_flat_v1 and test-transplant_v1 (each with
predictions.jsonl, diagnostics.jsonl and metadata.json). Writes
results/zero_shot_scored/logprobs/<run>.jsonl.gz with one row per clip and
condition: sample_id, condition, true_label, status, and logprobs
({tag: summed log-prob of the answer}, null on a failed row).
"""

import argparse
import gzip
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RUNS = ("train", "eval", "test", "test-pitch_flat_v1", "test-transplant_v1")
OUT = REPO / "results" / "zero_shot_scored" / "logprobs"


def export(run_dir, out_path):
    meta = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    if meta["status"] != "complete":
        sys.exit(f"{run_dir}: run status {meta['status']!r}")
    if meta["config"]["config_id"] != "hcrc_native_six_v1" or not meta["run_notes"].get("label_scoring"):
        sys.exit(f"{run_dir}: not a six-tag label-scoring run")
    predictions = [json.loads(line) for line in (run_dir / "predictions.jsonl").open(encoding="utf-8")]
    diagnostics = [json.loads(line) for line in (run_dir / "diagnostics.jsonl").open(encoding="utf-8")]
    if len(predictions) != len(diagnostics):
        sys.exit(f"{run_dir}: {len(predictions)} predictions but {len(diagnostics)} diagnostics")
    rows = []
    for p, d in zip(predictions, diagnostics):
        if (p["sample_id"], p["experiment_id"]) != (d["sample_id"], d["experiment_id"]):
            sys.exit(f"{run_dir}: predictions and diagnostics are out of order")
        scores = d.get("label_logprobs")
        rows.append({"sample_id": p["sample_id"], "condition": d["condition"], "true_label": p["true_label"],
                     "status": p["status"],
                     "logprobs": {k: round(v, 4) for k, v in scores.items()} if scores else None})
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out_path, "wt", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    return {"rows": len(rows), "experiments": [e["experiment_id"] for e in meta["experiments"]],
            "status_counts": {e["condition"]: e["status_counts"] for e in meta["experiments"]},
            "audio_variant": meta["inputs"].get("audio_variant"), "split": meta["inputs"].get("split"),
            "model": {k: meta["backend"][k] for k in ("model_id", "revision", "decoding")},
            "config_sha256": meta["config"]["sha256"], "prompt_template_sha256": meta["prompt"]["template_sha256"],
            "started_at": meta["started_at"], "finished_at": meta["finished_at"],
            "device": meta["runtime"].get("device_name")}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs_dir", type=Path)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    manifest = {run: export(args.runs_dir / run, args.out / f"{run}.jsonl.gz") for run in RUNS}
    (args.out / "runs.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    for run, entry in manifest.items():
        print(f"{run}: {entry['rows']} rows {entry['status_counts']}")


if __name__ == "__main__":
    main()
