"""Seven-tag label-likelihood run on one split, padded (default) or original target audio.

    python -m padded_kit.run --data-root DIR --split eval --model 3b --output runs/x/eval
    python -m padded_kit.run ... --sample-ids smoke_ids.txt          # smoke subset
    python -m padded_kit.run ... --backend fake                      # CPU plumbing only

``--data-root`` is the folder holding the extracted ``exports/`` of
updated-top10-sol-v1 (split files are checked by sha256). Writes the usual
``predictions.jsonl`` / ``diagnostics.jsonl`` / ``metadata.json`` from
``baselines.runner`` plus ``RUN_INFO.json`` and ``GATE.json``. Exit 0 only when
the gate passes: every row written; every failure is a row the build flagged
(q6ec2); in padded mode those are exactly the rows without a padded clip and
are ``missing_audio``; ok rows have seven finite log-probs; every audio request
passed the 20 kHz -> 16 kHz check; ``check_predictions`` accepts the file.
"""

import argparse
import functools
import json
import math
import os
import platform
import random
import socket
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from .common import (EXPECTED_ROWS, SEED, DataRootError, check_data_root, flagged_rows, kit_info,
                     load_config, package_versions)


class FakeScorer:
    """CPU stand-in for plumbing tests: deterministic pseudo log-probs from the request only.

    Sees exactly what the model would (prompt text, audio bytes), never the sample id or label.
    """

    name = "fake"
    real_model = False
    label_scoring = True

    def describe(self):
        return {"backend": self.name, "real_model": False, "model_id": None, "revision": None,
                "behaviour": "log-prob = -(sha256(prompt|audio sha|label) mod 1000)/100"}

    def score_labels(self, request):
        import hashlib
        audio = hashlib.sha256(request.audio.wav_bytes).hexdigest() if request.audio else ""
        return {label: -(int.from_bytes(hashlib.sha256(
                    f"{request.user_prompt}|{audio}|{label}".encode()).digest()[:4], "big") % 1000) / 100
                for label in request.allowed_labels}


def set_seeds(seed=SEED):
    random.seed(seed)
    logged = {"random": seed}
    try:
        import numpy as np
        np.random.seed(seed)
        logged["numpy"] = seed
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        logged["torch"] = seed
    except ImportError:
        pass
    return logged


def select(examples, sample_ids=None, limit=None):
    if sample_ids is not None:
        wanted = [s.strip() for s in Path(sample_ids).read_text(encoding="utf-8").splitlines() if s.strip()]
        known = {e.sample_id for e in examples}
        unknown = [s for s in wanted if s not in known]
        if unknown:
            raise SystemExit(f"{len(unknown)} --sample-ids are not in this split, e.g. {unknown[0]}")
        keep = set(wanted)
        examples = [e for e in examples if e.sample_id in keep]
    if limit is not None:
        examples = sorted(examples, key=lambda e: e.key)[:limit]
    return examples


def gate(output, examples, mode, flagged, backend, conditions, labels, splits_dir):
    """Checks on the written run; returns (passed, report)."""
    from .audio import LOADERS

    problems = []
    metadata = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
    if metadata["status"] != "complete":
        problems.append(f"metadata status {metadata['status']}")
    with open(output / "diagnostics.jsonl", encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle]
    expected = len(examples) * len(conditions)
    if len(rows) != expected:
        problems.append(f"{len(rows)} diagnostics rows, expected {expected}")
    no_padded = set()
    if mode == "padded":
        from baselines.audio_input import AudioInputError
        for example in examples:
            try:
                LOADERS["padded"](example)
            except AudioInputError as error:
                if error.status == "missing_audio":
                    no_padded.add(example.sample_id)
    by_condition = defaultdict(Counter)
    failed = defaultdict(set)
    for row in rows:
        by_condition[row["condition"]][row["reason"]] += 1
        if row["reason"] != "ok":
            failed[row["condition"]].add(row["sample_id"])
            if row["sample_id"] not in flagged:
                problems.append(f"{row['condition']} {row['reason']} on an unflagged row")
        elif getattr(backend, "label_scoring", False):
            scores = row.get("label_logprobs") or {}
            if sorted(scores) != sorted(labels) or not all(math.isfinite(v) for v in scores.values()):
                problems.append(f"{row['condition']}: ok row without {len(labels)} finite log-probs")
    for condition in conditions:
        if condition.startswith("text_") and failed[condition]:
            problems.append(f"{condition}: {len(failed[condition])} failures in a text condition")
        if condition.startswith("audio_") and mode == "padded":
            reasons = {r["reason"] for r in rows if r["condition"] == condition and r["reason"] != "ok"}
            if failed[condition] != no_padded or reasons - {"missing_audio"}:
                problems.append(f"{condition}: failures {len(failed[condition])} {sorted(reasons)} != "
                                f"{len(no_padded)} rows without a padded clip")
    audio_ok = sum(by_condition[c]["ok"] for c in conditions if c.startswith("audio_"))
    checks = getattr(backend, "audio_checks", None)
    if checks is not None and checks["requests"] != audio_ok:
        problems.append(f"resample checks {checks['requests']} != ok audio rows {audio_ok}")
    import data_loader
    try:
        accepted = len(data_loader.check_predictions(output / "predictions.jsonl", splits_dir))
    except ValueError as error:
        accepted = None
        problems.append(f"check_predictions: {str(error)[:300]}")
    report = {"passed": not problems, "problems": problems[:50], "problem_count": len(problems),
              "reason_counts": {c: dict(sorted(v.items())) for c, v in by_condition.items()},
              "rows_without_padded_clip": len(no_padded) if mode == "padded" else None,
              "flagged_rows_in_selection": len({e.sample_id for e in examples} & flagged),
              "check_predictions_accepted": accepted, "audio_checks": checks}
    return report["passed"], report


def main(argv=None):
    from baselines import CONDITIONS
    from baselines.__main__ import _conditions

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, default=os.environ.get("PADDED_KIT_DATA_ROOT"),
                        help="folder that holds exports/ (or $PADDED_KIT_DATA_ROOT)")
    parser.add_argument("--split", choices=["train", "eval", "test"], required=True)
    parser.add_argument("--model", choices=["3b", "7b"], default="3b")
    parser.add_argument("--backend", choices=["qwen", "fake"], default="qwen")
    parser.add_argument("--audio-mode", choices=["padded", "original"], default="padded")
    parser.add_argument("--conditions", type=_conditions, default=list(CONDITIONS))
    parser.add_argument("--sample-ids", type=Path, help="file with one sample_id per line (smoke subset)")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output", type=Path, required=True, help="new directory")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="bfloat16")
    args = parser.parse_args(argv)
    if args.data_root is None:
        parser.error("--data-root (or PADDED_KIT_DATA_ROOT) is required")
    if args.output.exists():
        parser.error(f"output exists; choose a new directory: {args.output}")

    from baselines import runner
    from baselines.data import load_examples, split_records
    from baselines.prompts import build_request

    from .audio import LOADERS, POLICIES
    from .models import MODELS, CheckedQwenBackend

    started = time.time()
    seeds = set_seeds()
    try:
        root_info = check_data_root(args.data_root)
    except DataRootError as error:
        parser.exit(2, f"data root rejected: {error}\n")
    root = Path(root_info["data_root"])
    splits_dir = root / "exports" / "splits"
    config = load_config()
    labels = list(config["label_policy"]["labels"])
    rows = split_records(args.split, splits_dir, repo_root=root)
    if len(rows) != EXPECTED_ROWS[args.split]:
        parser.exit(2, f"{args.split} has {len(rows)} rows, expected {EXPECTED_ROWS[args.split]}\n")
    examples, inputs = load_examples(rows, context_words=config["context_policy"]["before"])
    inputs.update({"source": "split", "split": args.split, "split_sha256": root_info["split_sha256"][args.split]})
    examples = select(examples, args.sample_ids, args.limit)
    if args.sample_ids or args.limit:
        import hashlib
        inputs["selected_example_count"] = len(examples)
        inputs["selected_sample_ids_sha256"] = hashlib.sha256(
            "\n".join(sorted(e.sample_id for e in examples)).encode()).hexdigest()
    flagged = flagged_rows(root)

    # The runner builds requests with the default (cropping) audio loader and records its
    # policy name; point both at the selected mode for this process.
    runner.build_request = functools.partial(build_request, audio_loader=LOADERS[args.audio_mode])
    runner.AUDIO_POLICY = POLICIES[args.audio_mode]
    model_id, revision = MODELS[args.model]
    if args.backend == "qwen":
        backend = CheckedQwenBackend(model_id=model_id, revision=revision, device=args.device, dtype=args.dtype)
        backend.label_scoring = True
        backend.experiment_prefix = f"{backend.experiment_prefix}_scored7_{args.audio_mode}"
    else:
        backend = FakeScorer()
        backend.experiment_prefix = f"fake_scored7_{args.audio_mode}"
    notes = {"kit": "updated-top10-baselines-v1", "audio_mode": args.audio_mode,
             "audio_policy": POLICIES[args.audio_mode], "label_scoring": args.backend == "qwen",
             "labels": labels, "seeds": seeds}
    if args.limit:
        notes["limit"] = args.limit
    if args.sample_ids:
        notes["sample_ids_file"] = args.sample_ids.name
    metadata = runner.run_experiment(examples, config, backend, args.output, args.conditions,
                                     inputs_provenance=inputs, run_notes=notes)
    passed, report = gate(args.output, examples, args.audio_mode, flagged, backend, args.conditions,
                          labels, splits_dir)
    info = {"argv": sys.argv if argv is None else argv, "split": args.split, "model": args.model,
            "model_id": model_id if args.backend == "qwen" else None,
            "revision": revision if args.backend == "qwen" else None,
            "backend": args.backend, "audio_mode": args.audio_mode, "conditions": args.conditions,
            "examples": len(examples), "seeds": seeds, "data": root_info, "kit": kit_info(),
            "packages": package_versions(), "host": socket.gethostname(), "platform": platform.platform(),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "metadata_status": metadata["status"], "runtime": metadata.get("runtime"),
            "seconds": round(time.time() - started, 1), "gate_passed": passed}
    (args.output / "RUN_INFO.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    (args.output / "GATE.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"status: {metadata['status']}; records {metadata['written_records']}/{metadata['expected_records']}")
    for entry in metadata["experiments"]:
        print(f"  {entry['experiment_id']}: {entry['reason_counts']}")
    print(f"gate: {'PASS' if passed else 'FAIL'} {report['problems'][:5]}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
