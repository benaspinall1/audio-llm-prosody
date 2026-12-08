"""Listening test: does the zero-shot model's answer follow the pitch contour?

    python scripts/zero_shot/score_listening.py

Needs numpy and scikit-learn; no audio or GPU. Compares the answers on the
original test clips (results/initial_zero_shot/predictions.jsonl) with the
answers on two altered versions of the same clips, made by
``python -m finetune.prepare``:

- pitch_flat_v1: the pitch contour flattened to its median;
- transplant_v1: the pitch contour of a partner clip with the same word and
  a different tag (same speaker when possible), resynthesized with PSOLA.

Only matched clips count: the variant was accepted by finetune.prepare and
both the original and the variant answer are ``ok``.

- flip rate: share of clips whose answer changed.
- moved to twin's tag (transplant only): among clips whose original answer
  was not the twin's tag, the share whose transplant answer is. The control
  is the same share for the flattened version of the same clips (both
  variants accepted): flattening resynthesizes the clip but carries no
  contour from the twin, so a transplant that conveys the twin's intent
  should move more answers to the twin's tag than flattening does.
- accuracy is against the clip's own tag for both versions.
- 95% CIs: 2,000 bootstrap resamples of test conversations (seed 576).
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from baselines.rows import read_rows  # noqa: E402

AUDIO = ("audio_only", "audio_context")
VARIANTS = ("pitch_flat_v1", "transplant_v1")
B, SEED = 2000, 576
RESULTS = REPO / "results" / "zero_shot_test"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--original", type=Path, default=REPO / "results/initial_zero_shot/predictions.jsonl")
    parser.add_argument("--variant-predictions", type=Path, default=RESULTS,
                        help="folder with predictions_<variant>.jsonl")
    parser.add_argument("--counterfactuals", type=Path, default=RESULTS / "counterfactuals",
                        help="folder with <variant>_test.jsonl (finetune.prepare manifests, test rows)")
    parser.add_argument("--splits-dir", type=Path, default=RESULTS / "split")
    parser.add_argument("--out", type=Path, default=RESULTS)
    args = parser.parse_args(argv)

    test = {r["move"]: r for r in json.loads((args.splits_dir / "test.json").read_text())}
    labels = sorted({r["true_label"] for r in test.values()})
    manifests = {v: {r["move"]: r for r in map(json.loads, (args.counterfactuals / f"{v}_test.jsonl")
                                                 .read_text().splitlines()) if r["move"] in test}
                 for v in VARIANTS}

    def answers(path):
        out = defaultdict(dict)
        for r in read_rows(path):
            out[r["condition"]][r["move"]] = r["predicted_label"]
        return out

    original = answers(args.original)
    variant = {v: answers(args.variant_predictions / f"predictions_{v}.jsonl") for v in VARIANTS}

    rng = np.random.default_rng(SEED)
    conversations = sorted({r["conversation_id"] for r in test.values()})
    draws = [rng.choice(len(conversations), size=len(conversations), replace=True) for _ in range(B)]

    def boot(moves, stat):
        by_conv = defaultdict(list)
        for m in moves:
            by_conv[test[m]["conversation_id"]].append(m)
        values = []
        for d in draws:
            sample = [m for i in d for m in by_conv.get(conversations[i], [])]
            values.append(stat(sample) if sample else np.nan)
        values = np.array(values)
        return [round(float(np.nanpercentile(values, 2.5)), 4), round(float(np.nanpercentile(values, 97.5)), 4)]

    report = {"bootstrap": {"resamples": B, "seed": SEED, "unit": "conversation"}, "results": {}}
    for v in VARIANTS:
        man = manifests[v]
        for c in AUDIO:
            o, a = original[c], variant[v][c]
            moves = sorted(m for m, row in man.items()
                           if row["accepted"] and o.get(m) is not None and a.get(m) is not None)
            truth = [test[m]["true_label"] for m in moves]
            acc = lambda ms, p: sum(p[m] == test[m]["true_label"] for m in ms) / len(ms)
            flip = lambda ms: sum(o[m] != a[m] for m in ms) / len(ms)
            entry = {"matched_clips": len(moves),
                     "skipped": {"variant_rejected": sum(1 for r in man.values() if not r["accepted"]),
                                 "no_ok_answer": sum(1 for m, r in man.items() if r["accepted"]
                                                     and (o.get(m) is None or a.get(m) is None))},
                     "accuracy_original": round(acc(moves, o), 4),
                     "accuracy_variant": round(acc(moves, a), 4),
                     "accuracy_change": round(acc(moves, a) - acc(moves, o), 4),
                     "accuracy_change_ci95": boot(moves, lambda ms: acc(ms, a) - acc(ms, o)),
                     "macro_f1_original": round(f1_score(truth, [o[m] for m in moves], labels=labels,
                                                         average="macro", zero_division=0), 4),
                     "macro_f1_variant": round(f1_score(truth, [a[m] for m in moves], labels=labels,
                                                        average="macro", zero_division=0), 4),
                     "flip_rate": round(flip(moves), 4),
                     "flip_rate_ci95": boot(moves, flip),
                     "answers_original": dict(Counter(o[m] for m in moves).most_common(6)),
                     "answers_variant": dict(Counter(a[m] for m in moves).most_common(6)),
                     "top_changes": {f"{x} -> {y}": n for (x, y), n in
                                     Counter((o[m], a[m]) for m in moves if o[m] != a[m]).most_common(6)}}
            if v == "transplant_v1":
                twin = {m: man[m]["twin_label"] for m in moves}
                eligible = [m for m in moves if o[m] != twin[m]]
                moved = lambda ms: sum(a[m] == twin[m] for m in ms) / len(ms)
                entry.update({
                    "already_twin_label_on_original": round(sum(o[m] == twin[m] for m in moves) / len(moves), 4),
                    "moved_to_twin_label": round(moved(eligible), 4) if eligible else None,
                    "moved_to_twin_label_ci95": boot(eligible, moved) if eligible else None,
                    "moved_eligible_clips": len(eligible),
                    # Answers that changed but not to the twin's tag.
                    "changed_to_another_tag": round(sum(a[m] != o[m] and a[m] != twin[m] for m in moves)
                                                    / len(moves), 4)})
                flat = variant["pitch_flat_v1"][c]
                both = [m for m in eligible if manifests["pitch_flat_v1"].get(m, {}).get("accepted")
                        and flat.get(m) is not None]
                if both:
                    to_twin_flat = lambda ms: sum(flat[m] == twin[m] for m in ms) / len(ms)
                    entry["control_flattened"] = {
                        "clips": len(both),
                        "moved_to_twin_label_transplant": round(moved(both), 4),
                        "moved_to_twin_label_flattened": round(to_twin_flat(both), 4),
                        "difference": round(moved(both) - to_twin_flat(both), 4),
                        "difference_ci95": boot(both, lambda ms: moved(ms) - to_twin_flat(ms))}
            report["results"][f"{v}/{c}"] = entry

    pct = lambda x: f"{100 * x:.1f}"
    lines = ["# Listening test: Qwen2.5-Omni-3B zero-shot, test split", "",
             "| Variant / condition | Clips | Accuracy orig -> variant (change, 95% CI) | Flip rate (95% CI) |",
             "|---|---|---|---|"]
    for k, e in report["results"].items():
        lines.append(f"| {k} | {e['matched_clips']} | {pct(e['accuracy_original'])} -> {pct(e['accuracy_variant'])} "
                     f"({100 * e['accuracy_change']:+.1f}, {100 * e['accuracy_change_ci95'][0]:+.1f} to "
                     f"{100 * e['accuracy_change_ci95'][1]:+.1f}) | {pct(e['flip_rate'])} "
                     f"({pct(e['flip_rate_ci95'][0])}-{pct(e['flip_rate_ci95'][1])}) |")
    lines += ["", "| Transplant / condition | Already twin's tag | Moved to twin's tag (95% CI) | Changed to another tag "
              "| Control: transplant vs flattened to twin's tag (difference, 95% CI) |",
              "|---|---|---|---|---|"]
    for c in AUDIO:
        e = report["results"][f"transplant_v1/{c}"]
        k = e.get("control_flattened")
        control = (f"{pct(k['moved_to_twin_label_transplant'])} vs {pct(k['moved_to_twin_label_flattened'])} "
                   f"({100 * k['difference']:+.1f}, {100 * k['difference_ci95'][0]:+.1f} to "
                   f"{100 * k['difference_ci95'][1]:+.1f}), n={k['clips']}") if k else "n/a"
        lines.append(f"| {c} | {pct(e['already_twin_label_on_original'])} | {pct(e['moved_to_twin_label'])} "
                     f"({pct(e['moved_to_twin_label_ci95'][0])}-{pct(e['moved_to_twin_label_ci95'][1])}), "
                     f"n={e['moved_eligible_clips']} | {pct(e['changed_to_another_tag'])} | {control} |")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "listening_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    (args.out / "listening_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
