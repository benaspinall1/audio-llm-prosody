"""CPU-only checks before any GPU job; no model weights are loaded.

    python -m padded_kit.preflight --data-root DIR --out PREFLIGHT.json [--smoke-ids smoke_ids.txt]
                                   [--models 3b,7b] [--require-models 3b,7b] [--skip-resample]

1. The data root is the updated-top10-sol-v1 export (split sha256) and each split
   resolves through ``baselines.data.split_records`` (``eval`` -> ``validation``).
2. Every split row loads as a ``BaselineExample`` (annotations, 8-word context
   verified against the export), including the ``uncodable`` rows; the split's tags
   are exactly the config's seven labels.
3. The padded loader runs on every row: rows without a padded clip must be exactly
   the build's flagged q6ec2 rows (90, eval). Original-mode results are counted too.
4. 20 kHz -> 16 kHz: ``wav_to_mono_float`` on every padded clip (needs numpy) gives
   round(frames * 0.8) finite float32 samples.
5. No gold leakage: no request (prompt, labels offered, audio description) contains
   a sample id, move id, conversation id, path, or the instance folder name; offered
   labels are the same seven for every row; audio bytes do not contain tag names.
6. Model cache (``--models``): pinned snapshot present locally, resolved folder name
   equals the revision, preprocessor sampling_rate 16000. Nothing is downloaded.
"""

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

from .common import (EXPECTED_GAP_ROWS, EXPECTED_ROWS, SPLITS, check_data_root, flagged_rows, load_config,
                     package_versions)


def check_models(names):
    from .models import MODELS
    out = {}
    for name in names:
        model_id, revision = MODELS[name]
        entry = {"model_id": model_id, "revision": revision}
        try:
            from huggingface_hub import snapshot_download
            path = Path(snapshot_download(model_id, revision=revision, local_files_only=True))
            pre = json.loads((path / "preprocessor_config.json").read_text(encoding="utf-8"))
            weights = sorted(path.glob("*.safetensors"))
            index = path / "model.safetensors.index.json"
            needed = set(json.loads(index.read_text())["weight_map"].values()) if index.is_file() else set()
            missing = sorted(n for n in needed if not (path / n).is_file())
            entry.update({"present": True, "snapshot_dir_name": path.name,
                          "revision_matches": path.name == revision,
                          "sampling_rate": pre.get("sampling_rate"),
                          "safetensors_files": len(weights), "missing_shards": missing,
                          "weights_gib": round(sum(w.stat().st_size for w in weights) / 2**30, 2)})
            entry["ok"] = entry["revision_matches"] and entry["sampling_rate"] == 16000 and weights and not missing
        except Exception as error:  # noqa: BLE001 - reported, not raised
            entry.update({"present": False, "ok": False, "error": f"{type(error).__name__}: {str(error)[:200]}"})
        out[name] = entry
    return out


def leakage_problems(request, example):
    text = json.dumps(request.describe(), ensure_ascii=False)
    folder = example.audio.clip_path.parent if example.audio.clip_path else None
    needles = [example.sample_id, example.target_id, example.conversation_id, "exports", "instance_",
               "/target/", ".wav"]
    if folder is not None:
        needles += [str(folder), folder.name]
    found = [n for n in needles if n and n in text]
    if request.audio is not None:
        found += [f"audio bytes contain {tag}" for tag in request.allowed_labels
                  if tag.encode() in request.audio.wav_bytes]
    return found


def smoke_ids(by_split, flagged, per_label=2, gap_rows=2):
    """Eval rows for the GPU smoke job: up to two per tag, plus two flagged q6ec2 rows."""
    eval_examples = sorted(by_split["eval"], key=lambda e: e.key)
    chosen, counts = [], Counter()
    for example in eval_examples:
        if example.sample_id in flagged:
            continue
        if counts[example.true_label] < per_label:
            counts[example.true_label] += 1
            chosen.append(example.sample_id)
    chosen += [e.sample_id for e in eval_examples if e.sample_id in flagged][:gap_rows]
    return chosen


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke-ids", type=Path, help="write the smoke sample ids here")
    parser.add_argument("--models", default="", help="comma list of 3b,7b to check in the HF cache")
    parser.add_argument("--require-models", default="", help="fail unless these are cached and valid")
    parser.add_argument("--skip-resample", action="store_true")
    args = parser.parse_args(argv)

    from baselines import CONDITIONS
    from baselines.audio_input import AudioInputError
    from baselines.data import load_examples, split_records
    from baselines.prompts import build_request

    from .audio import LOADERS

    started = time.time()
    problems = []
    report = {"packages": package_versions()}
    report["data"] = root = check_data_root(args.data_root)
    root = Path(root["data_root"])
    flagged = flagged_rows(root)
    report["flagged_rows"] = len(flagged)
    if len(flagged) != EXPECTED_GAP_ROWS:
        problems.append(f"{len(flagged)} flagged rows, expected {EXPECTED_GAP_ROWS}")
    config = load_config()
    labels = tuple(config["label_policy"]["labels"])
    report["labels"] = list(labels)
    try:
        import numpy as np
        from baselines.qwen_backend import wav_to_mono_float
    except ImportError:
        np = None
    by_split, conversations = {}, {}
    for split in SPLITS:
        t0 = time.time()
        rows = split_records(split, root / "exports" / "splits", repo_root=root)
        examples, inputs = load_examples(rows, context_words=config["context_policy"]["before"])
        by_split[split] = examples
        tags = Counter(e.true_label for e in examples)
        entry = {"rows": len(rows), "examples": len(examples),
                 "conversations": len({e.conversation_id for e in examples}),
                 "labels": dict(tags.most_common()),
                 "context_verified": inputs["context_verified_against_export"],
                 "context_unverified": inputs["context_without_exported_window"]}
        if len(rows) != EXPECTED_ROWS[split]:
            problems.append(f"{split}: {len(rows)} rows != {EXPECTED_ROWS[split]}")
        if set(tags) - set(labels):
            problems.append(f"{split}: tags outside the config {sorted(set(tags) - set(labels))}")
        conversations[split] = {r["conversation_id"] for r in rows}
        # audio, both modes
        audio = {mode: Counter() for mode in LOADERS}
        missing_padded, lengths, resample_bad, seconds = set(), Counter(), 0, []
        for example in examples:
            for mode, loader in LOADERS.items():
                try:
                    clip = loader(example)
                except AudioInputError as error:
                    audio[mode][f"{error.status}: {error}"] += 1
                    if mode == "padded" and error.status == "missing_audio":
                        missing_padded.add(example.sample_id)
                    continue
                audio[mode][f"ok {clip.sample_rate}Hz {clip.channels}ch"] += 1
                if mode == "padded":
                    seconds.append(clip.num_frames / clip.sample_rate)
                    if np is not None and not args.skip_resample:
                        samples = wav_to_mono_float(clip.wav_bytes)
                        good = (len(samples) == clip.expected_model_samples and samples.dtype == np.float32
                                and bool(np.isfinite(samples).all()))
                        resample_bad += not good
                        lengths["checked"] += 1
        entry["audio"] = {mode: dict(c.most_common()) for mode, c in audio.items()}
        entry["padded_missing"] = len(missing_padded)
        entry["padded_missing_equals_flagged"] = missing_padded == ({e.sample_id for e in examples} & flagged)
        if not entry["padded_missing_equals_flagged"]:
            problems.append(f"{split}: rows without padded clip != flagged rows")
        bad = sum(v for k, v in audio["padded"].items() if not k.startswith(("ok", "missing_audio")))
        if bad:
            problems.append(f"{split}: {bad} padded clips failed checks other than missing")
        if seconds:
            s = sorted(seconds)
            entry["padded_seconds"] = {"min": round(s[0], 4), "median": round(s[len(s) // 2], 4),
                                       "max": round(s[-1], 4)}
        entry["resample_20k_to_16k"] = ({"checked": lengths["checked"], "bad": resample_bad}
                                        if np is not None and not args.skip_resample else "skipped (no numpy)")
        if resample_bad:
            problems.append(f"{split}: {resample_bad} clips failed the 16 kHz resample check")
        # leakage
        leaks, offered = Counter(), set()
        for example in examples:
            for condition in CONDITIONS:
                if condition.startswith("audio_") and example.sample_id in missing_padded:
                    continue
                request = build_request(example, condition, config, audio_loader=LOADERS["padded"])
                offered.add(request.allowed_labels)
                for found in leakage_problems(request, example):
                    leaks[found if found.startswith("audio") else "id/path in request"] += 1
        entry["leakage"] = dict(leaks) or "none"
        entry["offered_label_sets"] = [list(o) for o in offered]
        if leaks:
            problems.append(f"{split}: leakage {dict(leaks)}")
        if offered != {labels}:
            problems.append(f"{split}: offered label sets {offered}")
        entry["seconds"] = round(time.time() - t0, 1)
        report[split] = entry
        print(f"{split}: {entry['examples']} examples, labels {entry['labels']}, padded "
              f"{entry['audio']['padded']}, resample {entry['resample_20k_to_16k']}, leakage {entry['leakage']}",
              flush=True)
    report["conversation_overlap"] = {f"{a}&{b}": len(conversations[a] & conversations[b])
                                      for a, b in (("train", "eval"), ("train", "test"), ("eval", "test"))}
    if any(report["conversation_overlap"].values()):
        problems.append("splits share conversations")
    if args.smoke_ids:
        ids = smoke_ids(by_split, flagged)
        args.smoke_ids.write_bytes(("\n".join(ids) + "\n").encode())  # LF on every OS (sbatch cmp's it)
        report["smoke_ids"] = {"file": args.smoke_ids.name, "count": len(ids),
                               "flagged": sum(1 for i in ids if i in flagged)}
    names = [m for m in args.models.split(",") if m]
    required = [m for m in args.require_models.split(",") if m]
    if names or required:
        report["models"] = check_models(sorted(set(names) | set(required)))
        for name in required:
            if not report["models"][name]["ok"]:
                problems.append(f"model {name} not cached/valid: {report['models'][name]}")
    report["problems"] = problems
    report["passed"] = not problems
    report["seconds"] = round(time.time() - started, 1)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"preflight: {'PASS' if not problems else 'FAIL'} {problems[:5]}")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
