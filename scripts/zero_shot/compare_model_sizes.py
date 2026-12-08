"""Paired 7B - 3B test-split comparison of the scored six-tag predictions.

    python scripts/zero_shot/compare_model_sizes.py

Needs numpy only (macro-F1 computed directly, matching scikit-learn
f1_score(labels=<test truth tags>, average="macro", zero_division=0)).
Reads predictions_<rule>.jsonl, calibration.json and test_<rule>/summary.json
from results/zero_shot_scored (3B) and results/zero_shot_scored_7b (7B).

Pairs, each per condition, delta = 7B - 3B:
- eval_selected: 3B meannorm vs 7B meannorm_prior (each model's
  calibration.json chosen_rule, picked on the eval split)
- fixed_meannorm: 3B meannorm vs 7B meannorm

Method follows compare_to_greedy.py: 2,000 resamples of the 42 test
conversations (numpy default_rng(576), one rng.choice per draw), both systems
scored on the same draw; failed/error rows count as wrong (predicted
"__failed__"); macro-F1 over the tags in the test truth; 95% percentile
intervals. Recomputed single-model metrics must match each saved summary.json.
Writes results/zero_shot_scored_7b/paired_bootstrap.json. Paths in the output
are relative to the repo root; file hashes are SHA-256 after CRLF -> LF, so
they agree between Windows and Linux checkouts.
"""

import argparse
import hashlib
import json
import platform
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from baselines import CONDITIONS  # noqa: E402
from baselines.rows import read_rows  # noqa: E402

B, SEED = 2000, 576
FAILED = "__failed__"
PAIRS = {"eval_selected": {"3b": "meannorm", "7b": "meannorm_prior"},
         "fixed_meannorm": {"3b": "meannorm", "7b": "meannorm"}}


def sha256_lf(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def rel(path):
    """Repo-relative POSIX path, or the bare file name for files outside the repo."""
    path = Path(path).resolve()
    try:
        return path.relative_to(REPO).as_posix()
    except ValueError:
        return path.name


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir-3b", type=Path, default=REPO / "results/zero_shot_scored")
    parser.add_argument("--dir-7b", type=Path, default=REPO / "results/zero_shot_scored_7b")
    parser.add_argument("--test-split", type=Path, default=REPO / "results/zero_shot_test/split/test.json")
    parser.add_argument("--out", type=Path, default=None, help="default: <dir-7b>/paired_bootstrap.json")
    args = parser.parse_args(argv)
    args.out = args.out or args.dir_7b / "paired_bootstrap.json"

    dirs = {"3b": args.dir_3b, "7b": args.dir_7b}
    chosen = {k: json.loads((d / "calibration.json").read_text())["chosen_rule"] for k, d in dirs.items()}
    if chosen != PAIRS["eval_selected"]:
        sys.exit(f"eval-selected rules changed: {chosen}")

    test = json.loads(args.test_split.read_text())
    truth = {r["move"]: r["true_label"] for r in test}
    if len(truth) != len(test):
        sys.exit("duplicate moves in test split")
    conv = {r["move"]: r["conversation_id"] for r in test}
    labels = sorted(set(truth.values()))
    moves = sorted(truth)
    conversations = sorted(set(conv.values()))
    ci_of = {c: i for i, c in enumerate(conversations)}
    conv_idx = np.array([ci_of[conv[m]] for m in moves])
    lab_idx = {l: i for i, l in enumerate(labels)}
    y = np.array([lab_idx[truth[m]] for m in moves])

    # Same draws as the repo scorers, then per-draw conversation multiplicities.
    rng = np.random.default_rng(SEED)
    draws = [rng.choice(len(conversations), size=len(conversations), replace=True) for _ in range(B)]
    W = np.stack([np.bincount(d, minlength=len(conversations)) for d in draws]).astype(np.float64)  # (B, C)

    def conv_stats(pred):
        """Per-conversation counts: n, correct, tp/pred/truth per label (pred index len(labels) = other/failed)."""
        p = np.array([lab_idx.get(pred[m], len(labels)) for m in moves])
        C, L = len(conversations), len(labels)
        n = np.bincount(conv_idx, minlength=C)
        correct = np.bincount(conv_idx, weights=(p == y), minlength=C)
        tp, pc, tc = (np.zeros((C, L)) for _ in range(3))
        np.add.at(tc, (conv_idx, y), 1)
        ok = p < L
        np.add.at(pc, (conv_idx[ok], p[ok]), 1)
        hit = p == y
        np.add.at(tp, (conv_idx[hit], y[hit]), 1)
        return n, correct, tp, pc, tc

    def metrics(stats, w):
        """Accuracy and macro-F1 for weight matrix w (K, C)."""
        n, correct, tp, pc, tc = stats
        acc = (w @ correct) / (w @ n)
        TP, denom = w @ tp, w @ pc + w @ tc  # F1 = 2TP / (2TP + FP + FN) = 2TP / (pred + truth)
        f1 = np.divide(2 * TP, denom, out=np.zeros_like(TP), where=denom > 0)
        return acc, f1.mean(axis=1)

    # Load and validate the joins.
    preds, status, validation = {}, {}, {}
    for model, d in dirs.items():
        for rule in sorted({p[model] for p in PAIRS.values()}):
            path = d / f"predictions_{rule}.jsonl"
            pred, st, dup, bad_truth, n_rows = defaultdict(dict), defaultdict(Counter), 0, 0, 0
            for row in read_rows(path):
                n_rows += 1
                c, m = row["condition"], row["move"]
                if m not in truth:
                    continue
                if m in pred[c]:
                    dup += 1
                pred[c][m] = row["predicted_label"] or FAILED
                st[c][row["status"]] += 1
                if row["sample_id"].split("/")[0] != truth[m]:
                    bad_truth += 1
            problems = [f"{c}: {len(pred[c])} test rows" for c in CONDITIONS if set(pred[c]) != set(moves)]
            if problems or dup or bad_truth or set(pred) != set(CONDITIONS):
                sys.exit(f"{model}/{rule}: join failure {problems} dup={dup} truth_mismatch={bad_truth} "
                         f"conditions={sorted(pred)}")
            key = f"{model}_{rule}"
            preds[key], status[key] = pred, {c: dict(st[c]) for c in CONDITIONS}
            validation[key] = {"file": rel(path), "sha256_lf": sha256_lf(path), "rows_in_file": n_rows,
                               "test_rows_per_condition": {c: len(pred[c]) for c in CONDITIONS},
                               "duplicates": dup, "sample_id_tag_vs_split_truth_mismatches": bad_truth}

    # Cross-check: point metrics and single-model CIs against each model's saved summary.json.
    ci = lambda x: [round(float(np.percentile(x, 2.5)), 4), round(float(np.percentile(x, 97.5)), 4)]
    ones = np.ones((1, len(conversations)))
    stats = {(k, c): conv_stats(preds[k][c]) for k in preds for c in CONDITIONS}
    crosscheck_max_abs_diff = 0.0
    for model, d in dirs.items():
        for rule in sorted({p[model] for p in PAIRS.values()}):
            summ = json.loads((d / f"test_{rule}" / "summary.json").read_text())["systems"]
            for c in CONDITIONS:
                s = stats[(f"{model}_{rule}", c)]
                (a,), (f,) = metrics(s, ones)
                ba, bf = metrics(s, W)
                mine = [round(float(a), 4), round(float(f), 4), *ci(ba), *ci(bf)]
                saved = [summ[c]["accuracy"], summ[c]["macro_f1"], *summ[c]["accuracy_ci95"], *summ[c]["macro_f1_ci95"]]
                crosscheck_max_abs_diff = max(crosscheck_max_abs_diff, max(abs(x - y_) for x, y_ in zip(mine, saved)))
    if crosscheck_max_abs_diff > 1e-4:
        sys.exit(f"recomputed metrics disagree with saved summary.json (max abs diff {crosscheck_max_abs_diff})")

    report = {
        "description": "Paired 7B - 3B differences on the original test audio, scored six-tag predictions",
        "delta": "7B minus 3B; accuracy in percentage points, macro-F1 in F1 units",
        "bootstrap": {"resamples": B, "seed": SEED, "unit": "conversation", "paired": True,
                      "interval": "percentile 2.5/97.5", "draws": "np.random.default_rng(576).choice per draw, "
                      "as scripts/zero_shot/compare_to_greedy.py"},
        "failures": "status != ok scored as wrong (predicted '__failed__')",
        "macro_f1_labels": labels,
        "n_test_clips": len(moves), "n_test_conversations": len(conversations),
        "test_label_counts": dict(sorted(Counter(truth.values()).items())),
        "eval_selected_rules": chosen,
        "provenance": {"script": rel(__file__), "test_split": rel(args.test_split),
                       "test_split_sha256_lf": sha256_lf(args.test_split),
                       "sha256_note": "SHA-256 of file bytes with CRLF normalized to LF",
                       "python": platform.python_version(), "numpy": np.__version__},
        "validation": {"inputs": validation, "all_test_moves_joined_in_every_file_and_condition": True,
                       "recomputed_vs_saved_summary_max_abs_diff": round(crosscheck_max_abs_diff, 6)},
        "pairs": {},
    }
    for pair, rule in PAIRS.items():
        out = {"3b_rule": rule["3b"], "7b_rule": rule["7b"], "conditions": {}}
        for c in CONDITIONS:
            s3, s7 = stats[(f"3b_{rule['3b']}", c)], stats[(f"7b_{rule['7b']}", c)]
            (a3,), (f3,) = metrics(s3, ones)
            (a7,), (f7,) = metrics(s7, ones)
            ba3, bf3 = metrics(s3, W)
            ba7, bf7 = metrics(s7, W)
            da, df = 100 * (ba7 - ba3), bf7 - bf3
            out["conditions"][c] = {
                "3b": {"accuracy": round(float(a3), 4), "macro_f1": round(float(f3), 4),
                       "status": status[f"3b_{rule['3b']}"][c]},
                "7b": {"accuracy": round(float(a7), 4), "macro_f1": round(float(f7), 4),
                       "status": status[f"7b_{rule['7b']}"][c]},
                "accuracy_pp": round(float(100 * (a7 - a3)), 2),
                "accuracy_pp_ci95": [round(float(np.percentile(da, 2.5)), 2), round(float(np.percentile(da, 97.5)), 2)],
                "macro_f1_delta": round(float(f7 - f3), 4), "macro_f1_delta_ci95": ci(df),
                "share_of_draws_delta_gt_0": {"accuracy": round(float((da > 0).mean()), 4),
                                              "macro_f1": round(float((df > 0).mean()), 4)}}
        report["pairs"][pair] = out

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {rel(args.out)}")
    print(f"join validation ok; recomputed-vs-saved max abs diff {crosscheck_max_abs_diff:.2g}")
    for pair, out in report["pairs"].items():
        print(f"\n{pair}: 3B {out['3b_rule']} vs 7B {out['7b_rule']}")
        for c, e in out["conditions"].items():
            print(f"  {c:14s} acc {100*e['3b']['accuracy']:.1f} -> {100*e['7b']['accuracy']:.1f} "
                  f"({e['accuracy_pp']:+.1f} pp, {e['accuracy_pp_ci95'][0]:+.1f} to {e['accuracy_pp_ci95'][1]:+.1f})  "
                  f"F1 {e['3b']['macro_f1']:.3f} -> {e['7b']['macro_f1']:.3f} ({e['macro_f1_delta']:+.3f}, "
                  f"{e['macro_f1_delta_ci95'][0]:+.3f} to {e['macro_f1_delta_ci95'][1]:+.3f})  "
                  f"7B status {e['7b']['status']} 3B status {e['3b']['status']}")


if __name__ == "__main__":
    main()
