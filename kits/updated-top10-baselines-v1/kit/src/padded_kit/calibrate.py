"""CPU calibration and test report for one model's train/eval/test scored runs (numpy only).

    python -m padded_kit.calibrate --runs RUN_DIR --data-root DIR --out OUT_DIR

``RUN_DIR`` holds ``train/``, ``eval/``, ``test/`` written by ``padded_kit.run``
(same model, revision, audio mode, labels). The labels and their order come
from the runs' metadata, not from this file.

Each ok row has the log-prob of every allowed answer; a softmax gives p.
Rules (no labels used except ``meannorm_prior``'s training tag frequencies):

- raw: argmax p
- meannorm: argmax p / m, m = mean p over the condition's ok train rows
- meannorm_prior: argmax p / m * pi, pi = training tag frequency

One rule for all conditions: highest mean macro-F1 over conditions on **eval**
(ties: the earlier rule above). Test is only scored, never used for a choice.
Failed rows (missing audio etc.) count as wrong. Macro-F1 averages over the
tags that occur in that split's truth. 95% CIs: 2,000 conversation-bootstrap
resamples, seed 576.
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .common import SEED, SPLITS, check_data_root

RULES = ("raw", "meannorm", "meannorm_prior")
DIFFS = (("audio_only", "text_only"), ("audio_context", "text_context"),
         ("text_context", "text_only"), ("audio_context", "audio_only"))


def conversation_of(sample_id):
    return sample_id.split("/")[1].split(".")[0]


def load_split(run_dir):
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    labels = list(meta["config"]["content"]["label_policy"]["labels"])
    truth = {}
    with open(run_dir / "predictions.jsonl", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            truth[row["sample_id"]] = row["true_label"]
    rows = defaultdict(dict)
    with open(run_dir / "diagnostics.jsonl", encoding="utf-8") as handle:
        diagnostics = [json.loads(line) for line in handle]
    for row in diagnostics:
        p = None
        if row["reason"] == "ok":
            scores = np.array([row["label_logprobs"][t] for t in labels], dtype=np.float64)
            scores = np.exp(scores - scores.max())
            p = scores / scores.sum()
        rows[row["condition"]][row["sample_id"]] = {"p": p, "reason": row["reason"],
                                                    "experiment_id": row["experiment_id"]}
    info = {"labels": labels, "model_id": meta["backend"].get("model_id"),
            "revision": meta["backend"].get("revision"), "status": meta["status"],
            "audio_mode": meta["run_notes"].get("audio_mode"),
            "class_index": meta["prediction_contract"]["class_index"],
            "status_counts": {e["condition"]: e["reason_counts"] for e in meta["experiments"]}}
    return info, truth, rows


def decide(p, rule, mean, prior):
    if p is None:
        return None
    q = p if rule == "raw" else p / mean if rule == "meannorm" else p / mean * prior
    return int(np.argmax(q))


def scores(truth_idx, pred_idx, n_labels):
    """(accuracy, macro-F1 over tags in truth, per-tag F1). pred -1 = failed row."""
    truth_idx, pred_idx = np.asarray(truth_idx), np.asarray(pred_idx)
    acc = float(np.mean(truth_idx == pred_idx)) if len(truth_idx) else float("nan")
    per = {}
    for k in range(n_labels):
        tp = np.sum((pred_idx == k) & (truth_idx == k))
        fp = np.sum((pred_idx == k) & (truth_idx != k))
        fn = np.sum((pred_idx != k) & (truth_idx == k))
        if tp + fn == 0:
            continue
        per[k] = float(2 * tp / (2 * tp + fp + fn))
    return acc, float(np.mean(list(per.values()))) if per else float("nan"), per


def predict(rows, ids, rule, mean, prior):
    out = []
    for sample_id in ids:
        k = decide(rows[sample_id]["p"], rule, mean, prior)
        out.append(-1 if k is None else k)
    return np.array(out)


def bootstrap(conv_of_row, metric_fn, b=2000, seed=SEED):
    conversations = sorted(set(conv_of_row))
    index = defaultdict(list)
    for i, c in enumerate(conv_of_row):
        index[c].append(i)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(b):
        picked = rng.choice(len(conversations), size=len(conversations), replace=True)
        rows = np.concatenate([index[conversations[j]] for j in picked])
        values.append(metric_fn(rows))
    values = np.array(values)
    return [round(float(np.nanpercentile(values, 2.5)), 4), round(float(np.nanpercentile(values, 97.5)), 4)]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, required=True, help="folder with train/ eval/ test/ run dirs")
    parser.add_argument("--data-root", type=Path, required=True, help="folder holding exports/ (words, split check)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error(f"output exists: {args.out}")
    root = Path(check_data_root(args.data_root)["data_root"])

    loaded = {split: load_split(args.runs / split) for split in SPLITS}
    infos = {s: loaded[s][0] for s in SPLITS}
    problems = []
    for key in ("labels", "model_id", "revision", "audio_mode"):
        if len({json.dumps(infos[s][key]) for s in SPLITS}) != 1:
            problems.append(f"splits disagree on {key}")
    for split in SPLITS:
        if infos[split]["status"] != "complete":
            problems.append(f"{split} run status {infos[split]['status']}")
    if problems:
        parser.exit(2, f"runs rejected: {problems}\n")
    labels = infos["train"]["labels"]
    n = len(labels)
    lab = {t: i for i, t in enumerate(labels)}
    split_rows = {s: json.loads((root / "exports" / "splits" / f"{s}.json").read_text(encoding="utf-8"))
                  for s in SPLITS}
    word = {r["sample_id"]: r["word"].lower() for s in SPLITS for r in split_rows[s]}

    truth = {s: loaded[s][1] for s in SPLITS}
    rows = {s: loaded[s][2] for s in SPLITS}
    conditions = [c for c in ("text_only", "text_context", "audio_only", "audio_context") if c in rows["test"]]
    for split in SPLITS:
        expected = {r["sample_id"] for r in split_rows[split]}
        for c in conditions:
            if set(rows[split].get(c, {})) != expected:
                problems.append(f"{split}/{c}: rows do not cover the split exactly")
    if problems:
        parser.exit(2, f"runs rejected: {problems}\n")

    # Unsupervised mean p per condition (train ok rows), training prior from train truth.
    train_counts = Counter(truth["train"].values())
    prior = np.array([train_counts[t] for t in labels], dtype=np.float64)
    prior = (prior + 1e-9) / prior.sum()
    means = {}
    for c in conditions:
        ps = [r["p"] for r in rows["train"][c].values() if r["p"] is not None]
        means[c] = np.mean(ps, axis=0)

    def evaluate(split, c, rule):
        ids = sorted(rows[split][c])
        t = np.array([lab[truth[split][i]] for i in ids])
        p = predict(rows[split][c], ids, rule, means[c], prior)
        return ids, t, p

    eval_table = {}
    for rule in RULES:
        per_condition = {}
        for c in conditions:
            _, t, p = evaluate("eval", c, rule)
            acc, f1, _ = scores(t, p, n)
            per_condition[c] = {"accuracy": round(acc, 4), "macro_f1": round(f1, 4)}
        eval_table[rule] = {"conditions": per_condition,
                            "mean_macro_f1": round(float(np.mean([v["macro_f1"] for v in per_condition.values()])), 6)}
    chosen = max(RULES, key=lambda r: (eval_table[r]["mean_macro_f1"], -RULES.index(r)))

    # Test report for every rule; CIs for the chosen one.
    test = {}
    test_truth_tags = sorted({truth["test"][i] for i in truth["test"]}, key=lab.get)
    for rule in RULES:
        test[rule] = {}
        for c in conditions:
            ids, t, p = evaluate("test", c, rule)
            acc, f1, per = scores(t, p, n)
            entry = {"accuracy": round(acc, 4), "macro_f1": round(f1, 4),
                     "per_tag_f1": {labels[k]: round(v, 4) for k, v in per.items()},
                     "failed_rows": int(np.sum(p < 0)), "rows": len(ids),
                     "predicted_counts": {labels[k]: int(v) for k, v in zip(*np.unique(p[p >= 0], return_counts=True))}}
            if rule == chosen and args.bootstrap:
                conv = [conversation_of(i) for i in ids]
                entry["accuracy_ci95"] = bootstrap(conv, lambda r: float(np.mean(t[r] == p[r])), args.bootstrap)
                entry["macro_f1_ci95"] = bootstrap(conv, lambda r: scores(t[r], p[r], n)[1], args.bootstrap)
            test[rule][c] = entry
    diffs = {}
    for a, b_ in DIFFS:
        if a in conditions and b_ in conditions:
            ids, t, pa = evaluate("test", a, chosen)
            ids_b, _, pb = evaluate("test", b_, chosen)
            assert ids == ids_b
            conv = [conversation_of(i) for i in ids]
            point = scores(t, pa, n)[1] - scores(t, pb, n)[1]
            ci = bootstrap(conv, lambda r: scores(t[r], pa[r], n)[1] - scores(t[r], pb[r], n)[1], args.bootstrap) \
                if args.bootstrap else None
            diffs[f"{a} - {b_}"] = {"macro_f1_diff": round(point, 4), "ci95": ci}
    # Reference baselines from training labels.
    test_ids = sorted(truth["test"])
    t = np.array([lab[truth["test"][i]] for i in test_ids])
    majority = lab[train_counts.most_common(1)[0][0]]
    by_word = defaultdict(Counter)
    for i, tag in truth["train"].items():
        by_word[word[i]][tag] += 1
    word_major = np.array([lab[by_word[word[i]].most_common(1)[0][0]] if by_word[word[i]] else majority
                           for i in test_ids])
    baselines = {}
    for name, pred in (("train_majority_tag", np.full(len(t), majority)), ("word_train_majority_tag", word_major)):
        acc, f1, _ = scores(t, pred, n)
        baselines[name] = {"accuracy": round(acc, 4), "macro_f1": round(f1, 4)}

    args.out.mkdir(parents=True)
    class_index = infos["test"]["class_index"]
    for rule in RULES:
        with open(args.out / f"test_predictions_{rule}.jsonl", "w", encoding="utf-8") as handle:
            for c in conditions:
                ids, t_, p = evaluate("test", c, rule)
                for sample_id, k in zip(ids, p):
                    ok = k >= 0
                    handle.write(json.dumps({
                        "sample_id": sample_id,
                        "experiment_id": f"{rows['test'][c][sample_id]['experiment_id']}_{rule}",
                        "true_label": truth["test"][sample_id],
                        "prediction_label": class_index[labels[k]] if ok else None,
                        "status": "ok" if ok else "error"}) + "\n")
    report = {
        "runs": str(args.runs), "model_id": infos["test"]["model_id"], "revision": infos["test"]["revision"],
        "audio_mode": infos["test"]["audio_mode"], "labels": labels, "conditions": conditions,
        "status_counts": {s: infos[s]["status_counts"] for s in SPLITS},
        "test_truth_tags": test_truth_tags, "test_tag_counts": dict(Counter(truth["test"].values()).most_common()),
        "calibration": {"mean_p_train": {c: [round(float(x), 6) for x in means[c]] for c in conditions},
                        "train_prior": [round(float(x), 6) for x in prior]},
        "eval_selection": eval_table, "chosen_rule": chosen, "selection_split": "eval",
        "test": test, "test_differences_chosen_rule": diffs, "reference_baselines_test": baselines,
        "bootstrap": {"resamples": args.bootstrap, "unit": "conversation", "seed": SEED},
        "macro_f1_definition": "mean F1 over tags that occur in the scored split's truth; failed rows count as wrong",
    }
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    lines = [f"# {report['model_id']} @ {report['revision']} ({report['audio_mode']} audio), seven-tag scored",
             "", f"Rule chosen on eval: **{chosen}** (eval mean macro-F1: "
             + ", ".join(f"{r} {eval_table[r]['mean_macro_f1']:.3f}" for r in RULES) + ")", "",
             "| condition | test acc | test macro-F1 [95% CI] | failed rows | raw F1 |", "|---|---|---|---|---|"]
    for c in conditions:
        e = test[chosen][c]
        ci = e.get("macro_f1_ci95")
        lines.append(f"| {c} | {e['accuracy']:.3f} | {e['macro_f1']:.3f}"
                     + (f" [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "")
                     + f" | {e['failed_rows']} | {test['raw'][c]['macro_f1']:.3f} |")
    for name, v in baselines.items():
        lines.append(f"| {name} | {v['accuracy']:.3f} | {v['macro_f1']:.3f} | | |")
    lines += ["", "Differences (macro-F1, chosen rule):", ""]
    lines += [f"- {k}: {v['macro_f1_diff']:+.3f} {v['ci95']}" for k, v in diffs.items()]
    lines += ["", f"Status counts: {json.dumps(report['status_counts'])}"]
    (args.out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
