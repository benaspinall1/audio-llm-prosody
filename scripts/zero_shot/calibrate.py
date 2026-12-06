"""Calibrate the six-tag label scores; choose on eval, write test predictions.

    python scripts/zero_shot/calibrate.py

Needs numpy and scikit-learn; no audio or GPU. Reads
results/zero_shot_scored/logprobs/ (written by export_logprobs.py) and the
split in results/zero_shot_test/split/.

Each row has the model's log-prob for each of the six answers; a softmax over
them gives p. Three ways to turn p into an answer:

- raw: argmax p.
- meannorm: argmax p / m, where m is the mean of p over the training clips
  for that condition (no labels used). This removes the model's standing
  preference for some answers, in the spirit of contextual calibration
  (Zhao et al., 2021), with the mean over real inputs in place of a
  content-free input.
- meannorm_prior: argmax p / m * pi, where pi is the training split's tag
  frequency (six numbers estimated from training labels).

One rule is chosen for all four conditions: the highest mean macro-F1 over the
conditions on the eval split. Test is not used for any choice.

Writes results/zero_shot_scored/:

- calibration.json / .md: m and pi, eval results for every rule, the choice.
- predictions_<rule>.jsonl: test predictions in the shared row format, for
  scripts/zero_shot/score_test_split.py.
- listening/predictions_<variant>.jsonl: the chosen rule applied to the pitch
  variants (same m as the original audio), for score_listening.py.
- probability_shift.json / .md: how the probability of the twin's tag moves
  when a twin's contour is transplanted, against flattening as a control.
"""

import argparse
import gzip
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from baselines import CONDITIONS  # noqa: E402
from baselines.rows import move_of  # noqa: E402

RESULTS = REPO / "results"
SCORED = RESULTS / "zero_shot_scored"
RULES = ("raw", "meannorm", "meannorm_prior")
AUDIO = ("audio_only", "audio_context")
VARIANTS = ("pitch_flat_v1", "transplant_v1")
PREFIX = "qwen25omni3b_scored"
B, SEED = 2000, 576


def load(path):
    """{condition: {move: row}} with row["p"] the softmax over the six tags (None if failed)."""
    out = defaultdict(dict)
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            row["move"] = move_of(row["sample_id"])
            if row["logprobs"] is not None:
                scores = np.array([row["logprobs"][t] for t in TAGS])
                scores = np.exp(scores - scores.max())
                row["p"] = scores / scores.sum()
            else:
                row["p"] = None
            out[row["condition"]][row["move"]] = row
    return out


def decide(p, rule, mean, prior):
    if p is None:
        return None
    if rule == "raw":
        q = p
    elif rule == "meannorm":
        q = p / mean
    else:
        q = p / mean * prior
    return TAGS[int(np.argmax(q))]


def metrics(rows, answers, labels):
    moves = sorted(rows)
    truth = [rows[m]["true_label"] for m in moves]
    pred = [answers[m] or "__failed__" for m in moves]
    return {"accuracy": round(sum(a == b for a, b in zip(truth, pred)) / len(moves), 4),
            "macro_f1": round(float(f1_score(truth, pred, labels=labels, average="macro", zero_division=0)), 4)}


def main(argv=None):
    global TAGS
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--logprobs", type=Path, default=SCORED / "logprobs")
    parser.add_argument("--splits-dir", type=Path, default=RESULTS / "zero_shot_test" / "split")
    parser.add_argument("--counterfactuals", type=Path, default=RESULTS / "zero_shot_test" / "counterfactuals")
    parser.add_argument("--out", type=Path, default=SCORED)
    args = parser.parse_args(argv)

    config = json.loads((REPO / "baselines/configs/hcrc_native_six_v1.json").read_text(encoding="utf-8"))
    TAGS = list(config["label_policy"]["labels"])
    index = json.loads((REPO / "hcrc/label_index.json").read_text(encoding="utf-8"))["labels"]
    split = {s: {r["move"]: r for r in json.loads((args.splits_dir / f"{s}.json").read_text())}
             for s in ("train", "eval", "test")}
    runs = {s: load(args.logprobs / f"{s}.jsonl.gz") for s in ("train", "eval", "test")}
    for s, by_condition in runs.items():
        for c in CONDITIONS:
            if set(by_condition[c]) != set(split[s]):
                sys.exit(f"{s}/{c}: {len(by_condition[c])} rows for {len(split[s])} clips in the split")
            for m, row in by_condition[c].items():
                if row["true_label"] != split[s][m]["true_label"]:
                    sys.exit(f"{s}/{c}/{m}: tag differs from the split")

    counts = Counter(r["true_label"] for r in split["train"].values())
    prior = np.array([counts[t] for t in TAGS], dtype=float)
    prior /= prior.sum()
    mean = {c: np.mean([r["p"] for r in runs["train"][c].values() if r["p"] is not None], axis=0)
            for c in CONDITIONS}

    # Choose on eval.
    eval_labels = sorted({r["true_label"] for r in split["eval"].values()})
    table = {}
    for rule in RULES:
        table[rule] = {c: metrics(runs["eval"][c], {m: decide(r["p"], rule, mean[c], prior)
                                                    for m, r in runs["eval"][c].items()}, eval_labels)
                       for c in CONDITIONS}
        table[rule]["mean_macro_f1"] = round(float(np.mean([table[rule][c]["macro_f1"] for c in CONDITIONS])), 4)
    chosen = max(RULES, key=lambda r: table[r]["mean_macro_f1"])

    # Test predictions for every rule (the chosen one is the headline; the others are ablations).
    args.out.mkdir(parents=True, exist_ok=True)
    for rule in RULES:
        with open(args.out / f"predictions_{rule}.jsonl", "w", encoding="utf-8") as f:
            for c in CONDITIONS:
                for m in sorted(runs["test"][c]):
                    row = runs["test"][c][m]
                    answer = decide(row["p"], rule, mean[c], prior)
                    f.write(json.dumps({"sample_id": row["sample_id"],
                                        "experiment_id": f"{PREFIX}_{rule}_{c}_zs_prompt_v2",
                                        "true_label": index[row["true_label"]],
                                        "prediction_label": index[answer] if answer else None,
                                        "status": row["status"] if answer else "error"}) + "\n")

    # Pitch variants with the chosen rule and the original audio's m.
    variants = {v: load(args.logprobs / f"test-{v}.jsonl.gz") for v in VARIANTS}
    listening = args.out / "listening"
    listening.mkdir(exist_ok=True)
    for v in VARIANTS:
        with open(listening / f"predictions_{v}.jsonl", "w", encoding="utf-8") as f:
            for c in AUDIO:
                for m in sorted(variants[v][c]):
                    row = variants[v][c][m]
                    answer = decide(row["p"], chosen, mean[c], prior)
                    f.write(json.dumps({"sample_id": row["sample_id"],
                                        "experiment_id": f"{PREFIX}_{chosen}_{v}_{c}_zs_prompt_v2",
                                        "true_label": index[row["true_label"]],
                                        "prediction_label": index[answer] if answer else None,
                                        "status": row["status"] if answer else "error"}) + "\n")

    shift = probability_shift(runs["test"], variants, split["test"], args.counterfactuals)

    calibration = {"tags": TAGS, "train_prior": dict(zip(TAGS, np.round(prior, 4).tolist())),
                   "train_mean_p": {c: dict(zip(TAGS, np.round(mean[c], 4).tolist())) for c in CONDITIONS},
                   "eval": table, "chosen_rule": chosen,
                   "choice": "highest mean macro-F1 over the four conditions on the eval split",
                   "eval_macro_f1_labels": eval_labels}
    (args.out / "calibration.json").write_text(json.dumps(calibration, indent=2) + "\n")
    (args.out / "probability_shift.json").write_text(json.dumps(shift, indent=2) + "\n")
    lines = ["# Six-tag label scoring: calibration chosen on the eval split", "",
             "| Rule | " + " | ".join(CONDITIONS) + " | Mean macro-F1 |", "|---" * (len(CONDITIONS) + 2) + "|"]
    for rule in RULES:
        cells = [f"{100 * table[rule][c]['accuracy']:.1f}% / {table[rule][c]['macro_f1']:.3f}" for c in CONDITIONS]
        lines.append(f"| {rule}{' (chosen)' if rule == chosen else ''} | " + " | ".join(cells)
                     + f" | {table[rule]['mean_macro_f1']:.3f} |")
    lines += ["", "Cells: eval accuracy / macro-F1.", "",
              "Train mean of p (meannorm divides by this):", "",
              "| Condition | " + " | ".join(TAGS) + " |", "|---" * (len(TAGS) + 1) + "|"]
    for c in CONDITIONS:
        lines.append(f"| {c} | " + " | ".join(f"{x:.3f}" for x in mean[c]) + " |")
    lines.append("| train prior | " + " | ".join(f"{x:.3f}" for x in prior) + " |")
    (args.out / "calibration.md").write_text("\n".join(lines) + "\n")
    (args.out / "probability_shift.md").write_text(shift_markdown(shift) + "\n")
    print("\n".join(lines))
    print()
    print(shift_markdown(shift))


def probability_shift(test, variants, split, counterfactuals):
    """Change in log p(twin's tag) from the original clip to each variant.

    The transplant gives a clip the contour of a twin with another tag. If the
    model reads that contour as intent, p(twin's tag) should rise more under the
    transplant than under flattening, which also resynthesizes the clip but
    carries no contour from the twin. Both use raw p (the per-tag calibration
    factors cancel in a change of log p up to normalization).
    """
    manifest = {r["move"]: r for r in map(json.loads, (counterfactuals / "transplant_v1_test.jsonl")
                                           .read_text().splitlines())}
    flat_ok = {r["move"] for r in map(json.loads, (counterfactuals / "pitch_flat_v1_test.jsonl")
                                      .read_text().splitlines()) if r["accepted"]}
    conversations = sorted({r["conversation_id"] for r in split.values()})
    rng = np.random.default_rng(SEED)
    draws = [rng.choice(len(conversations), size=len(conversations), replace=True) for _ in range(B)]

    def boot(values):
        by_conv = defaultdict(list)
        for m, x in values.items():
            by_conv[split[m]["conversation_id"]].append(x)
        stats = [np.mean([x for i in d for x in by_conv.get(conversations[i], [])] or [np.nan]) for d in draws]
        return [round(float(np.nanpercentile(stats, 2.5)), 4), round(float(np.nanpercentile(stats, 97.5)), 4)]

    report = {"unit": "change in natural-log probability of the twin's tag (raw p over six tags)",
              "bootstrap": {"resamples": B, "seed": SEED, "unit": "conversation"}, "results": {}}
    for c in AUDIO:
        o, t, f = test[c], variants["transplant_v1"][c], variants["pitch_flat_v1"][c]
        moves = sorted(m for m, r in manifest.items()
                       if r["accepted"] and m in flat_ok and m in o and o[m]["p"] is not None
                       and t.get(m, {}).get("p") is not None and f.get(m, {}).get("p") is not None)
        twin = {m: TAGS.index(manifest[m]["twin_label"]) for m in moves}
        own = {m: TAGS.index(o[m]["true_label"]) for m in moves}
        d_t = {m: float(np.log(t[m]["p"][twin[m]]) - np.log(o[m]["p"][twin[m]])) for m in moves}
        d_f = {m: float(np.log(f[m]["p"][twin[m]]) - np.log(o[m]["p"][twin[m]])) for m in moves}
        diff = {m: d_t[m] - d_f[m] for m in moves}
        own_t = {m: float(np.log(t[m]["p"][own[m]]) - np.log(o[m]["p"][own[m]])) for m in moves}
        own_f = {m: float(np.log(f[m]["p"][own[m]]) - np.log(o[m]["p"][own[m]])) for m in moves}
        report["results"][c] = {
            "clips": len(moves),
            "twin_tag_transplant": {"mean": round(float(np.mean(list(d_t.values()))), 4), "ci95": boot(d_t)},
            "twin_tag_flattened": {"mean": round(float(np.mean(list(d_f.values()))), 4), "ci95": boot(d_f)},
            "twin_tag_transplant_minus_flattened": {"mean": round(float(np.mean(list(diff.values()))), 4),
                                                    "ci95": boot(diff),
                                                    "share_positive": round(float(np.mean([x > 0 for x in diff.values()])), 4)},
            "own_tag_transplant": {"mean": round(float(np.mean(list(own_t.values()))), 4), "ci95": boot(own_t)},
            "own_tag_flattened": {"mean": round(float(np.mean(list(own_f.values()))), 4), "ci95": boot(own_f)},
            "by_twin_tag": {TAGS[k]: {"clips": n, "transplant_minus_flattened": round(float(np.mean(
                [diff[m] for m in moves if twin[m] == k])), 4)}
                for k, n in Counter(twin.values()).most_common()}}
    return report


def shift_markdown(shift):
    lines = ["# Listening test with probabilities: change in log p(twin's tag)", "",
             "Clips with both variants accepted and ok answers on all three versions. 95% conversation-bootstrap CIs.", "",
             "| Condition | Clips | Transplant | Flattened (control) | Transplant - flattened | Own tag, transplant | Own tag, flattened |",
             "|---|---|---|---|---|---|---|"]
    fmt = lambda e: f"{e['mean']:+.3f} ({e['ci95'][0]:+.3f} to {e['ci95'][1]:+.3f})"
    for c, e in shift["results"].items():
        lines.append(f"| {c} | {e['clips']} | {fmt(e['twin_tag_transplant'])} | {fmt(e['twin_tag_flattened'])} | "
                     f"{fmt(e['twin_tag_transplant_minus_flattened'])} | {fmt(e['own_tag_transplant'])} | "
                     f"{fmt(e['own_tag_flattened'])} |")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
