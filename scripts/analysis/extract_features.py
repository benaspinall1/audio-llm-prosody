"""Per-clip prosodic summary features for the pitch-feature classifier (RQ2/RQ3).

    python scripts/analysis/extract_features.py --out runs/analysis/features.jsonl

Runs on the machine that holds the exported clips (Sol). For every clip in the
train, eval and test splits it reads the same target audio the zero-shot and
fine-tuned models get (the padded speaker-channel clip of the seven-tag config),
and, for the test split, the ``pitch_flat_v1`` variant of that clip. Each row
holds the split, conversation, word, true tag, the eight preceding context
words, and summary statistics of the speaker-normalized pitch, energy and
duration track from ``finetune.prosody.features``. Labels are copied for
scoring only; the features never see them.
"""

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from baselines.data import load_examples, split_records, with_variant  # noqa: E402
from baselines.prompts import build_request, load_config  # noqa: E402
from finetune import FLAT_VARIANT  # noqa: E402
from finetune.data import SPEAKER_STATS, speaker_key  # noqa: E402
from finetune.prosody import features, read_wav, stats_for  # noqa: E402

CONFIG = REPO / "baselines" / "configs" / "hcrc_native_seven_v1.json"


def _slope(values):
    import numpy as np
    if len(values) < 2:
        return 0.0
    x = np.linspace(0.0, 1.0, len(values))
    return float(np.polyfit(x, values, 1)[0])


def _ends(values):
    """Mean of the last quarter minus mean of the first quarter."""
    if len(values) < 4:
        return 0.0
    q = max(1, len(values) // 4)
    return float(values[-q:].mean() - values[:q].mean())


def summarize(table):
    """Fixed-length summary of a (T, 5) feature table: z_log_f0, voiced, z_energy_db, delta, log_duration."""
    import numpy as np
    z_f0, voiced, z_db, delta = table[:, 0], table[:, 1] > 0.5, table[:, 2], table[:, 3]
    f0 = z_f0[voiced]
    has_pitch = len(f0) >= 3
    row = {
        "log_duration": float(table[0, 4]),
        "voiced_frac": float(voiced.mean()),
        "no_pitch": 0.0 if has_pitch else 1.0,
        "f0_mean": float(f0.mean()) if has_pitch else 0.0,
        "f0_std": float(f0.std()) if has_pitch else 0.0,
        "f0_min": float(f0.min()) if has_pitch else 0.0,
        "f0_max": float(f0.max()) if has_pitch else 0.0,
        "f0_slope": _slope(f0) if has_pitch else 0.0,
        "f0_end_minus_start": _ends(f0) if has_pitch else 0.0,
        "f0_final": float(f0[-max(1, len(f0) // 5):].mean()) if has_pitch else 0.0,
        "abs_delta_mean": float(np.abs(delta[1:][voiced[1:] & voiced[:-1]]).mean())
        if (voiced[1:] & voiced[:-1]).any() else 0.0,
        "db_mean": float(z_db.mean()),
        "db_std": float(z_db.std()),
        "db_slope": _slope(z_db),
        "db_end_minus_start": _ends(z_db),
    }
    return row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--limit", type=int, help="first N clips per split (smoke test)")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    stats = json.loads(SPEAKER_STATS.read_text())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    counts = {}
    with open(args.out, "w", encoding="utf-8") as out:
        for split in ("train", "eval", "test"):
            examples, _ = load_examples(split_records(split), context_words=config["context_policy"]["before"])
            examples = sorted(examples, key=lambda e: e.key)[:args.limit] if args.limit else examples
            versions = [("original", None)] + ([("pitch_flat_v1", FLAT_VARIANT)] if split == "test" else [])
            for version, variant in versions:
                ok = failed = 0
                for example in examples:
                    source = with_variant(example, variant) if variant else example
                    base = {"split": split, "version": version, "sample_id": example.sample_id,
                            "conversation_id": example.conversation_id, "speaker": speaker_key(example.target_id),
                            "word": example.target_text.strip().lower(), "true_label": example.true_label,
                            "context": " ".join(f"{u.speaker}: {u.text}" for u in example.context)}
                    try:
                        request = build_request(source, "audio_only", config)
                        samples, rate, _ = read_wav(request.audio.wav_bytes)
                        table = features(samples, rate, stats_for(stats, base["speaker"]))
                        row = {**base, "status": "ok", **summarize(table)}
                        ok += 1
                    except Exception as error:  # a missing or unusable clip is recorded, not dropped
                        row = {**base, "status": f"{type(error).__name__}: {str(error)[:120]}"}
                        failed += 1
                    out.write(json.dumps(row) + "\n")
                counts[f"{split}/{version}"] = {"ok": ok, "failed": failed}
                print(split, version, counts[f"{split}/{version}"], flush=True)
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
