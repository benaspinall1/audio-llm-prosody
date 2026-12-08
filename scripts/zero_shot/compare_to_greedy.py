"""Paired test-split comparison: calibrated six-tag scoring vs the original greedy run.

    python scripts/zero_shot/compare_to_greedy.py

Needs numpy and scikit-learn. Reads the original greedy predictions
(results/initial_zero_shot/predictions.jsonl, 12 labels offered) and a
scored prediction file (default: the rule calibrate.py chose), and reports
per condition the change in accuracy and macro-F1 with 95% intervals from
2,000 bootstrap resamples of test conversations (seed 576), resampling both
systems together. Failed rows count as wrong in both. Writes
results/zero_shot_scored/gain_over_greedy.{json,md}.
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from baselines import CONDITIONS  # noqa: E402
from baselines.rows import read_rows  # noqa: E402

SCORED = REPO / "results" / "zero_shot_scored"
B, SEED = 2000, 576


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--greedy", type=Path, default=REPO / "results/initial_zero_shot/predictions.jsonl")
    parser.add_argument("--scored", type=Path, default=None,
                        help="default: results/zero_shot_scored/predictions_<chosen rule>.jsonl")
    parser.add_argument("--splits-dir", type=Path, default=REPO / "results/zero_shot_test/split")
    parser.add_argument("--out", type=Path, default=SCORED)
    args = parser.parse_args(argv)
    if args.scored is None:
        rule = json.loads((SCORED / "calibration.json").read_text())["chosen_rule"]
        args.scored = SCORED / f"predictions_{rule}.jsonl"

    test = {r["move"]: r for r in json.loads((args.splits_dir / "test.json").read_text())}
    labels = sorted({r["true_label"] for r in test.values()})
    moves = sorted(test)

    def answers(path):
        out = defaultdict(dict)
        for row in read_rows(path):
            if row["move"] in test:
                out[row["condition"]][row["move"]] = row["predicted_label"] or "__failed__"
        return out

    greedy, scored = answers(args.greedy), answers(args.scored)
    for c in CONDITIONS:
        for name, system in (("greedy", greedy), ("scored", scored)):
            if set(system[c]) != set(moves):
                sys.exit(f"{name}/{c}: {len(system[c])} rows for {len(moves)} test clips")

    conversations = sorted({r["conversation_id"] for r in test.values()})
    by_conv = defaultdict(list)
    for m in moves:
        by_conv[test[m]["conversation_id"]].append(m)
    rng = np.random.default_rng(SEED)
    draws = [rng.choice(len(conversations), size=len(conversations), replace=True) for _ in range(B)]

    def score(pred, ms):
        truth = [test[m]["true_label"] for m in ms]
        p = [pred[m] for m in ms]
        return (sum(a == b for a, b in zip(truth, p)) / len(ms),
                f1_score(truth, p, labels=labels, average="macro", zero_division=0))

    ci = lambda x: [round(float(np.percentile(x, 2.5)), 4), round(float(np.percentile(x, 97.5)), 4)]
    report = {"greedy": args.greedy.name, "scored": args.scored.name,
              "bootstrap": {"resamples": B, "seed": SEED, "unit": "conversation"}, "conditions": {}}
    for c in CONDITIONS:
        (ga, gf), (sa, sf) = score(greedy[c], moves), score(scored[c], moves)
        diffs = []
        for d in draws:
            ms = [m for i in d for m in by_conv[conversations[i]]]
            (a1, f1), (a2, f2) = score(greedy[c], ms), score(scored[c], ms)
            diffs.append((a2 - a1, f2 - f1))
        diffs = np.array(diffs)
        report["conditions"][c] = {
            "greedy": {"accuracy": round(ga, 4), "macro_f1": round(gf, 4)},
            "scored": {"accuracy": round(sa, 4), "macro_f1": round(sf, 4)},
            "accuracy_gain": round(sa - ga, 4), "accuracy_gain_ci95": ci(diffs[:, 0]),
            "macro_f1_gain": round(sf - gf, 4), "macro_f1_gain_ci95": ci(diffs[:, 1])}

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "gain_over_greedy.json").write_text(json.dumps(report, indent=2) + "\n")
    lines = [f"# {args.scored.name} vs greedy generation ({args.greedy.name}), test split", "",
             "| Condition | Accuracy %: greedy -> scored (gain, 95% CI) | Macro-F1: greedy -> scored (gain, 95% CI) |",
             "|---|---|---|"]
    for c, e in report["conditions"].items():
        lines.append(f"| {c} | {100 * e['greedy']['accuracy']:.1f} -> {100 * e['scored']['accuracy']:.1f} "
                     f"({100 * e['accuracy_gain']:+.1f}, {100 * e['accuracy_gain_ci95'][0]:+.1f} to "
                     f"{100 * e['accuracy_gain_ci95'][1]:+.1f}) | {e['greedy']['macro_f1']:.3f} -> "
                     f"{e['scored']['macro_f1']:.3f} ({e['macro_f1_gain']:+.3f}, {e['macro_f1_gain_ci95'][0]:+.3f} "
                     f"to {e['macro_f1_gain_ci95'][1]:+.3f}) |")
    (args.out / "gain_over_greedy.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
