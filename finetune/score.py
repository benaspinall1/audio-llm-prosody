"""Score baseline-format predictions: python -m finetune.score --help

Truth is the split record's ``true_label``, joined on the move id in
``sample_id``. Both row formats are read (``baselines/rows.py``): shared rows
with a class index and ``<tag>/<move>/target/0`` ids, and older rows with the
tag as text and ``corpus:conversation:move`` ids. For a run on ``transplant_v1``
audio (``--truth twin``) the truth is the twin's label from the manifest, and
only accepted twins count. ``--compare`` takes the same model's predictions on
the original audio and adds the flip rate: the share of twins whose answer
changed when only the intonation changed.

Failed rows (status not ok) count as wrong.
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

from . import TRANSPLANT_VARIANT


def macro_f1(truth, predicted):
    """Macro-F1 over every label in ``truth`` or ``predicted`` (None is never a label)."""
    labels = sorted({t for t in truth} | {p for p in predicted if p is not None})
    scores = []
    for label in labels:
        tp = sum(1 for t, p in zip(truth, predicted) if t == label and p == label)
        fp = sum(1 for t, p in zip(truth, predicted) if t != label and p == label)
        fn = sum(1 for t, p in zip(truth, predicted) if t == label and p != label)
        scores.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return sum(scores) / len(scores) if scores else 0.0


def metrics(truth, predicted):
    n = len(truth)
    return {"n": n,
            "accuracy": sum(1 for t, p in zip(truth, predicted) if t == p) / n if n else 0.0,
            "macro_f1": macro_f1(truth, predicted),
            "failed": sum(1 for p in predicted if p is None)}


def flip_metrics(original, twin, twin_truth):
    """Over twins with both predictions: share whose answer changed, and share that moved to the twin's label."""
    keys = [k for k in twin_truth if k in original and k in twin]
    if not keys:
        return {"pairs": 0, "flip_rate": 0.0, "follows_twin_label": 0.0}
    return {"pairs": len(keys),
            "flip_rate": sum(1 for k in keys if twin[k] != original[k]) / len(keys),
            "follows_twin_label": sum(1 for k in keys if twin[k] == twin_truth[k]) / len(keys)}


def _read(path):
    """{experiment_id: {move: tag or None}} from either predictions row format."""
    from baselines.rows import read_rows
    by_experiment = defaultdict(dict)
    for row in read_rows(path):
        by_experiment[row["experiment_id"]][row["move"]] = row["predicted_label"]
    return by_experiment


def _condition(experiment_id, rows):
    for condition in ("text_only", "text_context", "audio_only", "audio_context"):
        if f"_{condition}_" in experiment_id:
            return condition
    return experiment_id


def main(argv=None):
    from .data import read_manifest, split_records

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--split", choices=["train", "eval", "test"], required=True)
    parser.add_argument("--splits-dir", type=Path)
    parser.add_argument("--truth", choices=["original", "twin"], default="original")
    parser.add_argument("--compare", type=Path, help="with --truth twin: predictions on the original audio")
    parser.add_argument("--json", type=Path, help="also write the scores here")
    args = parser.parse_args(argv)

    if args.truth == "twin":
        truth = {r["move"]: r["twin_label"] for r in read_manifest(TRANSPLANT_VARIANT)
                 if r["split"] == args.split}
    else:
        truth = {r["move"]: r["true_label"] for r in split_records(args.split, args.splits_dir)}
    predictions = _read(args.predictions)
    compare = _read(args.compare) if args.compare else {}
    report = {}
    for experiment, rows in sorted(predictions.items()):
        moves = [m for m in rows if m in truth]
        entry = metrics([truth[m] for m in moves], [rows[m] for m in moves])
        if args.truth == "twin" and compare:
            condition = _condition(experiment, rows)
            match = next((v for k, v in compare.items() if _condition(k, v) == condition), None)
            if match is not None:
                entry.update(flip_metrics(match, rows, truth))
        report[experiment] = entry
        print(f"{experiment}: " + ", ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}"
                                            for k, v in entry.items()))
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
