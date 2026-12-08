"""Score the zero-shot predictions on the held-out test split.

    python scripts/zero_shot/score_test_split.py

Needs numpy and scikit-learn; no audio or GPU. Defaults:

- predictions: results/initial_zero_shot/predictions.jsonl
  (Qwen2.5-Omni-3B, zs_prompt_v2, all 8,353 clips x 4 conditions)
- split: results/zero_shot_test/split/{train,test}.json
  (write_instance_splits over all 8,353 clips: split by conversation, tags balanced)
- output: results/zero_shot_test/summary.{md,json}

Failed rows count as wrong. Macro-F1 averages over the tags that occur in
the test truth (scikit-learn ``labels=`` those tags), as evaluation.py does.
Two references use the training split only: always answering its most
common tag, and answering each word's most common tag. 95% CIs: 2,000
bootstrap resamples of test conversations (seed 576).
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
from baselines import CONDITIONS  # noqa: E402
from baselines.rows import read_rows  # noqa: E402

PAIRS = (("audio_only", "text_only"), ("text_context", "text_only"),
         ("audio_context", "audio_only"), ("audio_context", "text_context"))
B, SEED = 2000, 576
RESULTS = REPO / "results" / "zero_shot_test"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", type=Path, default=REPO / "results/initial_zero_shot/predictions.jsonl")
    parser.add_argument("--splits-dir", type=Path, default=RESULTS / "split")
    parser.add_argument("--out", type=Path, default=RESULTS)
    args = parser.parse_args(argv)

    train = json.loads((args.splits_dir / "train.json").read_text())
    test = json.loads((args.splits_dir / "test.json").read_text())
    truth = {r["move"]: r["true_label"] for r in test}
    word = {r["move"]: r["word"] for r in test}
    conv = {r["move"]: r["conversation_id"] for r in test}
    labels = sorted(set(truth.values()))
    moves = sorted(truth)

    pred, status = defaultdict(dict), defaultdict(Counter)
    for row in read_rows(args.predictions):
        if row["move"] in truth:
            pred[row["condition"]][row["move"]] = row["predicted_label"]
            status[row["condition"]][row["status"]] += 1
    for c in CONDITIONS:
        if set(pred[c]) != set(truth):
            sys.exit(f"{c}: {len(pred[c])} predictions for {len(truth)} test clips")

    train_tags = Counter(r["true_label"] for r in train)
    majority = train_tags.most_common(1)[0][0]
    by_word = defaultdict(Counter)
    for r in train:
        by_word[r["word"]][r["true_label"]] += 1
    pred["majority_label (train)"] = {m: majority for m in moves}
    pred["word_majority (train)"] = {m: (by_word[word[m]].most_common(1)[0][0] if by_word[word[m]] else majority)
                                     for m in moves}
    systems = list(CONDITIONS) + ["majority_label (train)", "word_majority (train)"]

    conversations = sorted(set(conv.values()))
    by_conv = defaultdict(list)
    for m in moves:
        by_conv[conv[m]].append(m)
    rng = np.random.default_rng(SEED)
    draws = [rng.choice(len(conversations), size=len(conversations), replace=True) for _ in range(B)]

    def scores(system, ms):
        t = [truth[m] for m in ms]
        p = [pred[system][m] or "__failed__" for m in ms]
        acc = sum(a == b for a, b in zip(t, p)) / len(ms)
        return acc, f1_score(t, p, labels=labels, average="macro", zero_division=0)

    def resampled(system):
        accs, f1s = [], []
        for d in draws:
            a, f = scores(system, [m for i in d for m in by_conv[conversations[i]]])
            accs.append(a)
            f1s.append(f)
        return np.array(accs), np.array(f1s)

    boot = {s: resampled(s) for s in systems}
    ci = lambda x: [round(float(np.percentile(x, 2.5)), 4), round(float(np.percentile(x, 97.5)), 4)]
    summary = {"predictions": args.predictions.resolve().relative_to(REPO).as_posix()
               if args.predictions.resolve().is_relative_to(REPO) else args.predictions.name,
               "n_test_clips": len(moves), "n_test_conversations": len(conversations),
               "test_label_counts": dict(sorted(Counter(truth.values()).items())),
               "train_majority_label": majority, "macro_f1_labels": labels,
               "bootstrap": {"resamples": B, "seed": SEED, "unit": "conversation"},
               "systems": {}, "paired_differences": {}}
    for s in systems:
        acc, f1 = scores(s, moves)
        entry = {"accuracy": round(acc, 4), "accuracy_ci95": ci(boot[s][0]),
                 "macro_f1": round(f1, 4), "macro_f1_ci95": ci(boot[s][1])}
        if s in CONDITIONS:
            predicted = Counter(pred[s][m] or "(failed)" for m in moves)
            entry["status_counts"] = dict(status[s])
            entry["predicted_label_share"] = {k: round(v / len(moves), 4) for k, v in predicted.most_common()}
            per = f1_score([truth[m] for m in moves], [pred[s][m] or "__failed__" for m in moves],
                           labels=labels, average=None, zero_division=0)
            entry["per_label_f1"] = {l: round(float(v), 4) for l, v in zip(labels, per)}
            words = defaultdict(lambda: [0, 0])
            for m in moves:
                words[word[m]][0] += 1
                words[word[m]][1] += pred[s][m] == truth[m]
            entry["accuracy_by_word"] = {w: {"n": n, "accuracy": round(k / n, 4)}
                                         for w, (n, k) in sorted(words.items(), key=lambda kv: -kv[1][0])}
        summary["systems"][s] = entry
    for a, b in PAIRS:
        ea, eb = summary["systems"][a], summary["systems"][b]
        summary["paired_differences"][f"{a} - {b}"] = {
            "accuracy": round(ea["accuracy"] - eb["accuracy"], 4), "accuracy_ci95": ci(boot[a][0] - boot[b][0]),
            "macro_f1": round(ea["macro_f1"] - eb["macro_f1"], 4), "macro_f1_ci95": ci(boot[a][1] - boot[b][1])}

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    pct = lambda x: f"{100 * x:.1f}"
    lines = [f"# Qwen2.5-Omni-3B zero-shot, test split ({len(moves)} clips, {len(conversations)} conversations)", "",
             "| System | Accuracy % (95% CI) | Macro-F1 (95% CI) |", "|---|---|---|"]
    for s in systems:
        e = summary["systems"][s]
        lines.append(f"| {s} | {pct(e['accuracy'])} ({pct(e['accuracy_ci95'][0])}-{pct(e['accuracy_ci95'][1])}) "
                     f"| {e['macro_f1']:.3f} ({e['macro_f1_ci95'][0]:.3f}-{e['macro_f1_ci95'][1]:.3f}) |")
    lines += ["", "| Paired difference | Accuracy pp (95% CI) | Macro-F1 (95% CI) |", "|---|---|---|"]
    for k, e in summary["paired_differences"].items():
        lines.append(f"| {k} | {100 * e['accuracy']:+.1f} ({100 * e['accuracy_ci95'][0]:+.1f} to "
                     f"{100 * e['accuracy_ci95'][1]:+.1f}) | {e['macro_f1']:+.3f} ({e['macro_f1_ci95'][0]:+.3f} to "
                     f"{e['macro_f1_ci95'][1]:+.3f}) |")
    (args.out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
