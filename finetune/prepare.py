"""Build the prosody inputs for fine-tuning: python -m finetune.prepare --help

Run after the clips are downloaded and the split files are written. It writes:

1. ``exports/prosody/speaker_stats.json``: per-speaker log-F0 and energy
   mean/std, for normalizing the prosody features (unsupervised; no labels).
2. A ``pitch_flat_v1`` variant of every clip (contour replaced by its median F0).
3. A ``transplant_v1`` twin of every clip whose word occurs with another label
   in the same split: the partner's contour on this clip's words and voice.

Variants go through ``DataWriter.write_variant`` into ``instance_N/variants/``.
Each step records every clip, accepted or not, in
``exports/counterfactuals/<variant>.jsonl``. A step whose manifest exists is
skipped unless ``--force``.
"""

import argparse
import json
import os
import sys
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from . import FLAT_VARIANT, TRANSPLANT_VARIANT
from .data import (COUNTERFACTUAL_DIR, REPO, SPEAKER_STATS, all_split_records,
                   manifest_path, pair_partners, speaker_key)

_STATS = None


def _init(stats):
    global _STATS
    _STATS = stats


def _clip_path(record):
    """The clip the variants are made from: the padded speaker-channel target by default
    (``<instance>/padded/<instance>.padded.target.wav``, what the padded_target_v1 config feeds
    the model), or the original target clip with ``--audio original``. Read from the
    environment so the worker processes see the same choice."""
    directory = REPO / record["directory"]
    if os.environ.get("FINETUNE_PREPARE_AUDIO", "padded") == "padded":
        from dialogue_data.speaker_clip import padded_clip_path
        return padded_clip_path(directory)
    row = json.loads((directory / f"{directory.name}.json").read_text())
    return directory / (row.get("audio") or f"{directory.name}.wav")


def _measure(record):
    from .prosody import clip_measurements, read_wav
    try:
        samples, rate, _ = read_wav(_clip_path(record))
    except (OSError, ValueError, EOFError) as error:
        return record["move"], None, None, f"{type(error).__name__}: {error}"
    _times, f0, db = clip_measurements(samples, rate)
    return record["move"], f0, db, None


def _save_variant(record, samples, rate, frames, variant_id):
    from data_writer import write_variant
    from .prosody import write_wav
    with tempfile.TemporaryDirectory(prefix="variant-") as tmp:
        path = Path(tmp) / f"{variant_id}.wav"
        write_wav(path, samples, rate, frames)
        write_variant(str(REPO / record["directory"]), path, variant_id, overwrite=True)


def _flatten(record):
    from .prosody import ProsodyError, flatten, read_wav
    row = {"move": record["move"], "sample_id": record["sample_id"], "word": record["word"],
           "label": record["true_label"], "variant_id": FLAT_VARIANT}
    try:
        samples, rate, frames = read_wav(_clip_path(record))
        out, error = flatten(samples, rate)
        _save_variant(record, out, rate, frames, FLAT_VARIANT)
        return {**row, "accepted": True, "error_semitones": round(error, 3)}
    except (ProsodyError, OSError, ValueError, EOFError) as error:
        return {**row, "accepted": False, "reason": str(error)[:200]}


def _transplant(job):
    from .prosody import ProsodyError, read_wav, stats_for, transplant
    record, partner, pairing, split = job
    row = {"move": record["move"], "sample_id": record["sample_id"], "split": split,
           "word": record["word"], "label": record["true_label"], "twin_label": partner["true_label"],
           "partner_move": partner["move"], "partner_sample_id": partner["sample_id"],
           "pairing": pairing, "variant_id": TRANSPLANT_VARIANT}
    try:
        target, rate, frames = read_wav(_clip_path(record))
        source, source_rate, _ = read_wav(_clip_path(partner))
        out, error = transplant(target, rate, stats_for(_STATS, speaker_key(record["move"])),
                                source, source_rate, stats_for(_STATS, speaker_key(partner["move"])))
        _save_variant(record, out, rate, frames, TRANSPLANT_VARIANT)
        return {**row, "accepted": True, "error_semitones": round(error, 3)}
    except (ProsodyError, OSError, ValueError, EOFError) as error:
        return {**row, "accepted": False, "reason": str(error)[:200]}


def _write_manifest(variant_id, rows):
    path = manifest_path(variant_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = sorted(rows, key=lambda r: r["move"])
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    tmp.replace(path)
    accepted = sum(1 for r in rows if r["accepted"])
    print(f"{variant_id}: {accepted}/{len(rows)} accepted -> {path.relative_to(REPO)}", flush=True)


def _progress(results, total, what, every=500):
    rows, started = [], time.time()
    for row in results:
        rows.append(row)
        if len(rows) % every == 0 or len(rows) == total:
            print(f"  {what}: {len(rows)}/{total} ({time.time() - started:.0f}s)", flush=True)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--splits-dir", type=Path, help="default exports/splits")
    parser.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1)))
    parser.add_argument("--limit", type=int, help="first N clips per split (smoke test)")
    parser.add_argument("--force", action="store_true", help="redo steps whose output exists")
    parser.add_argument("--seed", type=int, default=576, help="partner choice")
    parser.add_argument("--audio", choices=["padded", "original"], default="padded",
                        help="make variants from the padded speaker-channel clip (default; matches "
                             "hcrc_native_seven_padded_v1) or the original target clip")
    args = parser.parse_args(argv)
    os.environ["FINETUNE_PREPARE_AUDIO"] = args.audio
    print(f"audio: {args.audio} target clips", flush=True)

    splits = all_split_records(args.splits_dir)
    if args.limit:
        splits = {k: sorted(v, key=lambda r: r["move"])[:args.limit] for k, v in splits.items()}
    # Every clip gets speaker stats and a flattened copy (uncodable is a label in the seven-tag
    # config, so its clips are evaluated on flattened audio too); EXCLUDED_LABELS only keeps
    # uncodable out of transplant pairing (data.pair_partners).
    everything = [r for records in splits.values() for r in records]
    print(f"{len(everything)} clips: " + ", ".join(f"{k} {len(v)}" for k, v in splits.items()), flush=True)

    from .prosody import GLOBAL_SPEAKER, speaker_stats
    if SPEAKER_STATS.is_file() and not args.force:
        stats = json.loads(SPEAKER_STATS.read_text())
        print(f"speaker stats: {SPEAKER_STATS.relative_to(REPO)} exists, kept", flush=True)
    else:
        by_speaker, failed = defaultdict(list), []
        with ProcessPoolExecutor(args.workers) as pool:
            for move, f0, db, error in _progress(pool.map(_measure, everything, chunksize=16),
                                                 len(everything), "measure"):
                if error:
                    failed.append((move, error))
                else:
                    by_speaker[speaker_key(move)].append((f0, db))
        stats = {key: speaker_stats(values) for key, values in sorted(by_speaker.items())}
        stats[GLOBAL_SPEAKER] = speaker_stats(v for values in by_speaker.values() for v in values)
        if stats[GLOBAL_SPEAKER] is None:
            sys.exit("no voiced audio found; are the clips downloaded?")
        SPEAKER_STATS.parent.mkdir(parents=True, exist_ok=True)
        SPEAKER_STATS.write_text(json.dumps(stats, indent=2) + "\n")
        print(f"speaker stats: {len(stats) - 1} speakers, {len(failed)} unreadable clips "
              f"-> {SPEAKER_STATS.relative_to(REPO)}", flush=True)
        for move, error in failed[:10]:
            print(f"  unreadable {move}: {error}")

    if manifest_path(FLAT_VARIANT).is_file() and not args.force:
        print(f"{FLAT_VARIANT}: manifest exists, kept", flush=True)
    else:
        with ProcessPoolExecutor(args.workers) as pool:
            rows = _progress(pool.map(_flatten, everything, chunksize=16), len(everything), "flatten")
        _write_manifest(FLAT_VARIANT, rows)

    if manifest_path(TRANSPLANT_VARIANT).is_file() and not args.force:
        print(f"{TRANSPLANT_VARIANT}: manifest exists, kept", flush=True)
    else:
        jobs = []
        for split, records in splits.items():
            by_move = {r["move"]: r for r in records}
            for move, (partner, pairing) in sorted(pair_partners(records, args.seed).items()):
                jobs.append((by_move[move], partner, pairing, split))
        with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(stats,)) as pool:
            rows = _progress(pool.map(_transplant, jobs, chunksize=8), len(jobs), "transplant")
        _write_manifest(TRANSPLANT_VARIANT, rows)
    print(f"done; manifests in {COUNTERFACTUAL_DIR.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
