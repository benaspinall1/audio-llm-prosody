"""Collect the fine-tuning runs into the report's tables and figures.

    python -m finetune.results                       # every finished run under runs/
    python -m finetune.results --out results/finetune_padded_top10

A run is ``runs/<name>-seed<k>-<job>/`` (from scripts/sol/train.sbatch) or
``runs/zeroshot-3b-<job>/`` (scripts/sol/zeroshot.sbatch). Smoke runs, summaries,
``.partial-*`` folders and runs without ``test/predictions.jsonl`` are skipped; if a
name and seed occur twice, the later job wins.

All numbers are on the test split (updated top ten, padded clips, seven tags). Macro-F1
is ``finetune.score.macro_f1`` (labels in the truth or the predictions); on these test
rows it reproduces results/zero_shot_padded_top10/3b/report.md. Failed rows count as
wrong.

- Original audio: accuracy and macro-F1 per condition, mean and sd over seeds.
- Flattening: on clips with an accepted pitch_flat_v1 copy, macro-F1 on the original
  minus macro-F1 on the flattened copy (the listening gap).
- Transplants: on accepted transplant_v1 twins, the share whose answer changed from the
  original's (flip rate) and the share that took the twin's tag (twin-follow).
- SFT vs SFT+DPO from test_sft/ and test_sft_transplant_v1/.
- A paired conversation bootstrap of macro-F1 (full model, averaged over seeds, minus the
  calibrated zero-shot baseline) per audio condition.

Writes summary.json, summary.md, fig_test_f1.png and fig_listening.png.
"""

import argparse
import json
import random
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

from . import FLAT_VARIANT, TRANSPLANT_VARIANT
from .data import REPO, read_manifest, split_records
from .score import macro_f1

RUNS = REPO / "runs"
OUT = REPO / "results" / "finetune_padded_top10"
ZERO_SHOT = REPO / "results" / "zero_shot_padded_top10" / "3b"
CONDITIONS = ("text_only", "text_context", "audio_only", "audio_context")
AUDIO = ("audio_only", "audio_context")
NICE = {"text_only": "Text only", "text_context": "Text + context", "audio_only": "Audio only",
        "audio_context": "Audio + context"}
# Display order and names: baselines first, the full method last.
MODELS = [("zeroshot_raw", "Zero-shot 3B (uncalibrated)"),
          ("zeroshot_cal", "Zero-shot 3B (calibrated)"),
          ("b3", "B3: standard LoRA"),
          ("noadapter", "Full − prosody adapter"),
          ("notwins", "Full − twins (SFT only)"),
          ("nomatch", "Full − lexical matching"),
          ("full", "Full method (SFT + DPO)")]
RUN_NAME = re.compile(r"^(?P<name>.+)-seed(?P<seed>\d+)-(?P<job>\d+)$")
ZS_NAME = re.compile(r"^zeroshot-3b-(?P<job>\d+)$")
BOOT, SEED = 2000, 576


def _predictions(path):
    """{condition: {move: tag or None}} from a predictions.jsonl in either row format."""
    from baselines.rows import read_rows
    out = defaultdict(dict)
    if not path.is_file():
        return {}
    for row in read_rows(path):
        out[row["condition"]][row["move"]] = row["predicted_label"]
    return dict(out)


def find_runs(root=RUNS):
    """{name: {seed: run_dir}} for finished runs, plus 'zeroshot_raw' from zeroshot.sbatch."""
    found = defaultdict(dict)
    for path in sorted(root.glob("*")):
        if not path.is_dir() or "smoke" in path.name or "summary" in path.name or ".partial" in path.name:
            continue
        if not (path / "test" / "predictions.jsonl").is_file():
            continue
        match = RUN_NAME.match(path.name)
        zs = ZS_NAME.match(path.name)
        if match:
            name, seed, job = match["name"], int(match["seed"]), int(match["job"])
        elif zs:
            name, seed, job = "zeroshot_raw", 0, int(zs["job"])
        else:
            continue
        previous = found[name].get(seed)
        if previous is None or job > previous[0]:
            found[name][seed] = (job, path)
    return {name: {seed: path for seed, (_job, path) in seeds.items()} for name, seeds in found.items()}


def _scores(truth, predicted, moves):
    t = [truth[m] for m in moves]
    p = [predicted.get(m) for m in moves]
    n = len(t)
    return {"n": n, "accuracy": sum(a == b for a, b in zip(t, p)) / n if n else None,
            "macro_f1": macro_f1(t, p) if n else None}


def run_metrics(run, truth, twin_truth, flat_ok):
    """Every metric for one run directory."""
    moves = sorted(truth)
    original = _predictions(run / "test" / "predictions.jsonl")
    flat = _predictions(run / f"test_{FLAT_VARIANT}" / "predictions.jsonl")
    twins = _predictions(run / f"test_{TRANSPLANT_VARIANT}" / "predictions.jsonl")
    out = {"original": {}, "flat": {}, "transplant": {}, "sft": {}}
    for condition in CONDITIONS:
        if condition in original:
            out["original"][condition] = _scores(truth, original[condition], moves)
    for condition in AUDIO:
        if condition in original and condition in flat:
            sub = [m for m in moves if m in flat_ok]
            before = _scores(truth, original[condition], sub)["macro_f1"]
            after = _scores(truth, flat[condition], sub)["macro_f1"]
            out["flat"][condition] = {"n": len(sub), "f1_original": before, "f1_flat": after,
                                      "drop": before - after}
        if condition in original and condition in twins:
            out["transplant"][condition] = _flips(original[condition], twins[condition], twin_truth)
    sft = _predictions(run / "test_sft" / "predictions.jsonl")
    sft_twins = _predictions(run / "test_sft_transplant_v1" / "predictions.jsonl")
    if "audio_context" in sft:
        entry = _scores(truth, sft["audio_context"], moves)
        if "audio_context" in sft_twins:
            entry.update(_flips(sft["audio_context"], sft_twins["audio_context"], twin_truth))
        out["sft"]["audio_context"] = entry
    return out


def _flips(original, twin, twin_truth):
    keys = [m for m in twin_truth if m in original and m in twin and twin[m] is not None]
    n = len(keys)
    return {"pairs": n,
            "flip_rate": sum(twin[m] != original[m] for m in keys) / n if n else None,
            "twin_follow": sum(twin[m] == twin_truth[m] for m in keys) / n if n else None}


def _mean_sd(values):
    values = [v for v in values if v is not None]
    if not values:
        return None
    return {"mean": statistics.fmean(values), "sd": statistics.stdev(values) if len(values) > 1 else 0.0,
            "n": len(values)}


def aggregate(per_seed):
    """Mean/sd over seeds of every leaf number in the run_metrics dicts."""
    def leaves(d, prefix=()):
        for k, v in d.items():
            if isinstance(v, dict):
                yield from leaves(v, prefix + (k,))
            elif isinstance(v, (int, float)) and not isinstance(v, bool):
                yield prefix + (k,), v
    collected = defaultdict(list)
    for metrics in per_seed.values():
        for key, value in leaves(metrics):
            collected[key].append(value)
    out = {}
    for key, values in collected.items():
        node = out
        for part in key[:-1]:
            node = node.setdefault(part, {})
        node[key[-1]] = _mean_sd(values)
    return out


def _conversation(move):
    return move.split(".", 1)[0]


def bootstrap_vs_zero_shot(truth, full_runs, zero, condition, boots=BOOT, seed=SEED):
    """Paired conversation bootstrap of macro-F1(full, seed-averaged) − macro-F1(zero-shot)."""
    moves = sorted(m for m in truth if m in zero.get(condition, {}))
    preds = [_predictions(run / "test" / "predictions.jsonl").get(condition, {}) for run in full_runs]
    preds = [p for p in preds if p]
    if not preds or not moves:
        return None
    by_conv = defaultdict(list)
    for m in moves:
        by_conv[_conversation(m)].append(m)
    convs = sorted(by_conv)

    def diff(sample):
        ms = [m for c in sample for m in by_conv[c]]
        t = [truth[m] for m in ms]
        tuned = statistics.fmean(macro_f1(t, [p.get(m) for m in ms]) for p in preds)
        return tuned - macro_f1(t, [zero[condition].get(m) for m in ms])

    rng = random.Random(seed)
    point = diff(convs)
    draws = sorted(diff([rng.choice(convs) for _ in convs]) for _ in range(boots))
    lo, hi = draws[int(0.025 * boots)], draws[int(0.975 * boots) - 1]
    return {"diff": point, "ci95": [lo, hi], "p_le_0": sum(d <= 0 for d in draws) / boots,
            "conversations": len(convs), "seeds": len(preds)}


def zero_shot_reference(truth):
    """Calibrated predictions (rows) and uncalibrated numbers (report.json) from PR #7."""
    rows = _predictions(ZERO_SHOT / "test_predictions_meannorm.jsonl")
    calibrated = {c: _scores(truth, rows[c], sorted(truth)) for c in CONDITIONS if c in rows}
    raw = {}
    report = ZERO_SHOT / "report.json"
    if report.is_file():
        test = json.loads(report.read_text()).get("test", {}).get("raw", {})
        raw = {c: {"accuracy": v.get("accuracy"), "macro_f1": v.get("macro_f1"), "n": v.get("rows")}
               for c, v in test.items() if c in CONDITIONS}
    return rows, calibrated, raw


def _fmt(cell, digits=3):
    if cell is None:
        return "–"
    if isinstance(cell, dict) and "mean" in cell:
        if cell["n"] > 1:
            return f"{cell['mean']:.{digits}f} ± {cell['sd']:.{digits}f}"
        return f"{cell['mean']:.{digits}f}"
    return f"{cell:.{digits}f}"


def _get(d, *keys):
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def write_markdown(summary, path):
    models = summary["models"]
    names = [(key, label) for key, label in MODELS if key in models]
    lines = ["# Fine-tuning results: updated top ten, padded clips, seven tags (test split)", "",
             "Mean ± sd over seeds where a model has more than one. Macro-F1 as in "
             "`finetune.score.macro_f1`; failed rows count as wrong. Zero-shot numbers are "
             "Qwen2.5-Omni-3B from PR #7 (calibrated: meannorm chosen on eval) and, for the "
             "listening table, `scripts/sol/zeroshot.sbatch` (uncalibrated).", ""]
    lines += ["## 1. Original audio: macro-F1 (accuracy)", "",
              "| Model | seeds | " + " | ".join(NICE[c] for c in CONDITIONS) + " |",
              "|---|---|" + "---|" * len(CONDITIONS)]
    for key, label in names:
        m = models[key]
        cells = []
        for c in CONDITIONS:
            f1, acc = _get(m, "original", c, "macro_f1"), _get(m, "original", c, "accuracy")
            cells.append(f"{_fmt(f1)} ({_fmt(acc)})" if f1 is not None else "–")
        lines.append(f"| {label} | {m.get('seeds', '–')} | " + " | ".join(cells) + " |")
    lines += ["", "## 2. Listening (audio conditions)", "",
              "Drop = macro-F1 on the original minus on the pitch-flattened copy (clips with an accepted "
              "copy). Flip = share of transplanted twins whose answer changed; follow = share that "
              "took the twin's tag.", "",
              "| Model | condition | flattening drop | flip rate | twin-follow |", "|---|---|---|---|---|"]
    for key, label in names:
        for c in AUDIO:
            m = models[key]
            drop = _get(m, "flat", c, "drop")
            flip, follow = _get(m, "transplant", c, "flip_rate"), _get(m, "transplant", c, "twin_follow")
            if drop is None and flip is None:
                continue
            lines.append(f"| {label} | {NICE[c]} | {_fmt(drop)} | {_fmt(flip)} | {_fmt(follow)} |")
    sft_rows = [(key, label) for key, label in names if _get(models[key], "sft", "audio_context")]
    if sft_rows:
        lines += ["", "## 3. SFT vs SFT + DPO (audio + context)", "",
                  "| Model | stage | macro-F1 | flip rate | twin-follow |", "|---|---|---|---|---|"]
        for key, label in sft_rows:
            m = models[key]
            lines.append(f"| {label} | SFT | {_fmt(_get(m, 'sft', 'audio_context', 'macro_f1'))} | "
                         f"{_fmt(_get(m, 'sft', 'audio_context', 'flip_rate'))} | "
                         f"{_fmt(_get(m, 'sft', 'audio_context', 'twin_follow'))} |")
            lines.append(f"| {label} | SFT + DPO | {_fmt(_get(m, 'original', 'audio_context', 'macro_f1'))} | "
                         f"{_fmt(_get(m, 'transplant', 'audio_context', 'flip_rate'))} | "
                         f"{_fmt(_get(m, 'transplant', 'audio_context', 'twin_follow'))} |")
    if summary.get("bootstrap"):
        lines += ["", "## 4. Full method vs calibrated zero-shot (paired conversation bootstrap)", "",
                  "| Condition | Δ macro-F1 | 95% CI | share of draws ≤ 0 |", "|---|---|---|---|"]
        for c, b in summary["bootstrap"].items():
            if b:
                lines.append(f"| {NICE[c]} | {b['diff']:+.3f} | [{b['ci95'][0]:+.3f}, {b['ci95'][1]:+.3f}] | "
                             f"{b['p_le_0']:.3f} |")
    lines += ["", "## Runs", ""] + [f"- {key}: " + ", ".join(sorted(paths)) for key, paths in
                                    summary["run_dirs"].items()]
    path.write_text("\n".join(lines) + "\n")


def figures(summary, out):
    from .plots import SERIES, _style

    plt = _style()
    models = summary["models"]
    names = [(k, l) for k, l in MODELS if k in models]
    base, accent = "#a8a6a0", SERIES[0]  # baselines and ablations in neutral grey, the full method in blue

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4), sharey=True)
    for ax, condition in zip(axes, AUDIO):
        rows = [(l, _get(models[k], "original", condition, "macro_f1"), k) for k, l in names]
        rows = [r for r in rows if r[1] is not None]
        ys = range(len(rows))
        for y, (label, cell, key) in zip(ys, rows):
            mean = cell["mean"] if isinstance(cell, dict) else cell
            sd = cell["sd"] if isinstance(cell, dict) and cell["n"] > 1 else 0
            ax.barh(y, mean, height=0.62, color=accent if key == "full" else base,
                    xerr=sd or None, error_kw={"elinewidth": 1, "capsize": 2})
            ax.text(mean + 0.01 + sd, y, f"{mean:.3f}", va="center", fontsize=7.5)
        ax.set_yticks(list(ys), [r[0] for r in rows])
        ax.set_xlim(0, 1)
        ax.set_title(f"{NICE[condition]}: test macro-F1", loc="left")
    axes[0].invert_yaxis()  # shared y-axis: flip once so the list reads top to bottom
    fig.tight_layout()
    fig.savefig(out / "fig_test_f1.png", dpi=200)
    plt.close(fig)

    rows = [(l, k) for k, l in names if _get(models[k], "transplant", "audio_context")]
    if rows:
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4), sharey=True)
        for ax, (metric, title) in zip(axes, (("flip_rate", "Answer changed"),
                                              ("twin_follow", "Answer = twin's tag"))):
            for y, (label, key) in enumerate(rows):
                cell = _get(models[key], "transplant", "audio_context", metric)
                mean = cell["mean"] if isinstance(cell, dict) else cell
                sd = cell["sd"] if isinstance(cell, dict) and cell["n"] > 1 else 0
                ax.barh(y, mean, height=0.62, color=accent if key == "full" else base,
                        xerr=sd or None, error_kw={"elinewidth": 1, "capsize": 2})
                ax.text(mean + 0.01 + sd, y, f"{mean:.2f}", va="center", fontsize=7.5)
            ax.set_yticks(range(len(rows)), [r[0] for r in rows])
            ax.set_xlim(0, 1)
            ax.set_title(title, loc="left", fontsize=10)
        axes[0].invert_yaxis()
        fig.suptitle("Transplanted twins, audio + context", x=0.01, ha="left", fontsize=11, fontweight="bold")
        fig.tight_layout()
        fig.savefig(out / "fig_listening.png", dpi=200)
        plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, default=RUNS)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--boots", type=int, default=BOOT)
    args = parser.parse_args(argv)

    truth = {r["move"]: r["true_label"] for r in split_records("test")}
    twin_truth = {r["move"]: r["twin_label"] for r in read_manifest(TRANSPLANT_VARIANT)
                  if r.get("split") == "test" and r["move"] in truth}
    flat_ok = {r["move"] for r in read_manifest(FLAT_VARIANT)}

    runs = find_runs(args.runs)
    models, run_dirs = {}, {}
    for name, seeds in runs.items():
        per_seed = {seed: run_metrics(path, truth, twin_truth, flat_ok) for seed, path in seeds.items()}
        models[name] = {**aggregate(per_seed), "seeds": len(per_seed)}
        run_dirs[name] = [str(p.relative_to(REPO)) if p.is_relative_to(REPO) else str(p) for p in seeds.values()]

    zero_rows, calibrated, raw = zero_shot_reference(truth)
    if calibrated:
        models["zeroshot_cal"] = {"original": calibrated, "seeds": 1}
        run_dirs["zeroshot_cal"] = [str(ZERO_SHOT.relative_to(REPO))]
    if raw:
        # Conditions the zeroshot.sbatch run did not cover (it scores the audio conditions only)
        # come from PR #7's uncalibrated test numbers, which used the same clips, config and scoring.
        entry = models.setdefault("zeroshot_raw", {"seeds": 1})
        original = entry.setdefault("original", {})
        for condition, scores in raw.items():
            original.setdefault(condition, scores)
        entry["pr7_raw_original"] = raw

    bootstrap = {}
    if "full" in runs and zero_rows:
        for condition in AUDIO:
            bootstrap[condition] = bootstrap_vs_zero_shot(truth, list(runs["full"].values()), zero_rows,
                                                          condition, boots=args.boots)

    summary = {"split": "test", "test_clips": len(truth), "twins": len(twin_truth),
               "flattened": len(flat_ok & set(truth)), "models": models, "bootstrap": bootstrap,
               "run_dirs": run_dirs}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    write_markdown(summary, args.out / "summary.md")
    figures(summary, args.out)
    print((args.out / "summary.md").read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
