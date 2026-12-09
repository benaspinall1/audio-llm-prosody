"""Charts of training progress and test results: python -m finetune.plots RUN [RUN ...]

RUN is a run folder from scripts/sol/train.sbatch (``runs/<name>-seed<k>-<job>``).
Figures go to ``RUN/plots/``. Figures whose inputs do not exist yet are
skipped, so this can be run while training is still going.

1. training_loss.png   SFT loss, DPO loss and DPO reward accuracy per optimizer step
2. validation.png      validation macro-F1 / accuracy, and twin flip rate, at each evaluation
3. test_vs_zero_shot.png  test macro-F1 per condition: zero-shot Qwen-3B vs this checkpoint
4. listening.png       audio conditions on original vs pitch-flattened audio; flip rate on twins
5. confusion_<condition>.png  true vs predicted labels on the test split

With several runs (e.g. the three seeds), ``--out`` also gets seeds_summary.png:
mean and standard deviation of test macro-F1 per condition.
"""

import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

from .score import macro_f1

REPO = Path(__file__).resolve().parents[1]
# The matching zero-shot baseline: Qwen2.5-Omni-3B on the same updated split, padded clips and
# seven tags, label-scored with meannorm calibration chosen on eval (Tyler, PR #7). Its macro-F1
# recomputed with finetune.score.macro_f1 equals results/zero_shot_padded_top10/3b/report.md.
ZERO_SHOT = REPO / "results" / "zero_shot_padded_top10" / "3b" / "test_predictions_meannorm.jsonl"
ZERO_SHOT_NAME = "Zero-shot Qwen2.5-Omni-3B (calibrated)"
CONDITIONS = ("text_only", "text_context", "audio_only", "audio_context")
AUDIO_CONDITIONS = ("audio_only", "audio_context")
NICE = {"text_only": "Text only", "text_context": "Text + context",
        "audio_only": "Audio only", "audio_context": "Audio + context"}

SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#6250d6")  # blue, orange, aqua, violet (fixed order)
SEQUENTIAL = "Blues"


def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": INK_2, "axes.titlecolor": INK,
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.labelsize": 9,
        "xtick.color": INK_2, "ytick.color": INK_2, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "legend.fontsize": 8.5, "lines.linewidth": 2,
        "font.family": "DejaVu Sans"})
    return plt


def _read_log(path):
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _read_predictions(path):
    """{condition: {move: label}} from a predictions.jsonl in either row format."""
    from baselines.rows import read_rows
    out = {}
    if not path.is_file():
        return out
    for row in read_rows(path):
        out.setdefault(row["condition"], {})[row["move"]] = row["predicted_label"]
    return out


def _f1(predictions, truth):
    moves = [m for m in predictions if m in truth]
    if not moves:
        return None
    return macro_f1([truth[m] for m in moves], [predictions[m] for m in moves])


def _save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    print(f"wrote {path.relative_to(REPO) if path.is_relative_to(REPO) else path}")


def _bar_labels(ax, bars, values):
    for bar, value in zip(bars, values):
        if value is not None:
            ax.annotate(f"{value:.2f}", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                        fontsize=7.5, color=INK_2)


def training_loss(plt, run, out):
    sft = [r for r in _read_log(run / "sft" / "log.jsonl") if r["event"] == "train"]
    dpo = [r for r in _read_log(run / "dpo" / "log.jsonl") if r["event"] == "train"]
    panels = [p for p in (("SFT loss (token cross-entropy)", sft, "loss"),
                          ("DPO loss", dpo, "loss"),
                          ("DPO reward accuracy", dpo, "reward_accuracy")) if p[1]]
    if not panels:
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 3.2), squeeze=False)
    for ax, (title, rows, key) in zip(axes[0], panels):
        ax.plot([r["step"] for r in rows], [r[key] for r in rows], color=SERIES[0])
        ax.set_title(title, loc="left")
        ax.set_xlabel("optimizer step")
        if key == "reward_accuracy":
            ax.set_ylim(0, 1)
    fig.suptitle(run.name, x=0.01, ha="left", fontsize=9, color=INK_2)
    fig.tight_layout()
    _save(fig, out / "training_loss.png")
    plt.close(fig)


def validation(plt, run, out):
    points = []
    for stage in ("sft", "dpo"):
        for r in _read_log(run / stage / "log.jsonl"):
            if r["event"] == "eval":
                tag = "start" if r["epoch"] < 0 else f"ep{r['epoch'] + 1} (step {r['step']})"
                points.append((f"{stage.upper()} {tag}", r))
    if not points:
        return
    labels = [p[0] for p in points]
    x = range(len(points))
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.4))
    for ax, series, title in (
            (left, (("val_macro_f1", "Macro-F1"), ("val_accuracy", "Accuracy")),
             "Validation, original clips"),
            (right, (("val_twin_follows", "Answer = twin's label"), ("val_flip_rate", "Answer changed")),
             "Validation, pitch-transplanted twins")):
        for color, (key, name) in zip(SERIES, series):
            values = [p[1].get(key) for p in points]
            ax.plot(x, values, color=color, marker="o", markersize=5, label=name)
            ax.annotate(f"{values[-1]:.2f}", (len(values) - 1, values[-1]), xytext=(6, 0),
                        textcoords="offset points", va="center", fontsize=7.5, color=INK_2)
        ax.set_title(title, loc="left")
        ax.set_ylim(0, 1)
        ax.set_xticks(list(x), labels, rotation=30, ha="right")
        ax.legend(loc="upper left")
    fig.suptitle(run.name, x=0.01, ha="left", fontsize=9, color=INK_2)
    fig.tight_layout()
    _save(fig, out / "validation.png")
    plt.close(fig)


def test_vs_zero_shot(plt, run, out, truth):
    tuned = _read_predictions(run / "test" / "predictions.jsonl")
    if not tuned:
        return
    zero = _read_predictions(ZERO_SHOT)
    conditions = [c for c in CONDITIONS if c in tuned]
    series = [(ZERO_SHOT_NAME, [(_f1(zero.get(c, {}), truth)) for c in conditions])]
    series.append(("Fine-tuned (this run)", [_f1(tuned[c], truth) for c in conditions]))
    labels = [l for l in truth.values()]
    majority = Counter(labels).most_common(1)[0][0]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    width = 0.38
    for i, ((name, values), color) in enumerate(zip(series, (SERIES[1], SERIES[0]))):
        xs = [k + (i - 0.5) * width for k in range(len(conditions))]
        bars = ax.bar(xs, [v or 0 for v in values], width - 0.03, color=color, label=name)
        _bar_labels(ax, bars, values)
    baseline = macro_f1(labels, [majority] * len(labels))
    ax.axhline(baseline, color=INK_2, linewidth=1, linestyle=(0, (4, 3)))
    ax.annotate(f"always '{majority}' = {baseline:.2f}", (len(conditions) - 0.5, baseline), xytext=(0, 4),
                textcoords="offset points", ha="right", fontsize=7.5, color=INK_2)
    ax.set_xticks(range(len(conditions)), [NICE[c] for c in conditions])
    ax.set_ylabel("macro-F1 (test split)")
    ax.set_ylim(0, 1)
    ax.set_title("Test macro-F1 by condition", loc="left")
    ax.legend(loc="upper left")
    fig.tight_layout()
    _save(fig, out / "test_vs_zero_shot.png")
    plt.close(fig)


def listening(plt, run, out, truth):
    original = _read_predictions(run / "test" / "predictions.jsonl")
    flat = _read_predictions(run / "test_pitch_flat_v1" / "predictions.jsonl")
    twins = _read_predictions(run / "test_transplant_v1" / "predictions.jsonl")
    if not original or not (flat or twins):
        return
    from .data import read_manifest
    from . import TRANSPLANT_VARIANT
    try:
        twin_truth = {r["move"]: r["twin_label"] for r in read_manifest(TRANSPLANT_VARIANT) if r["split"] == "test"}
    except FileNotFoundError:
        twin_truth = {}
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.6))
    width = 0.38
    for i, (name, preds, color) in enumerate((("Original audio", original, SERIES[0]),
                                               ("Pitch flattened", flat, SERIES[1]))):
        values = [_f1(preds.get(c, {}), truth) if preds else None for c in AUDIO_CONDITIONS]
        xs = [k + (i - 0.5) * width for k in range(len(AUDIO_CONDITIONS))]
        bars = left.bar(xs, [v or 0 for v in values], width - 0.03, color=color, label=name)
        _bar_labels(left, bars, values)
    left.set_xticks(range(len(AUDIO_CONDITIONS)), [NICE[c] for c in AUDIO_CONDITIONS])
    left.set_ylim(0, 1)
    left.set_ylabel("macro-F1 (test split)")
    left.set_title("Does removing intonation hurt?", loc="left")
    left.legend(loc="upper left")
    for i, (name, color) in enumerate((("Answer changed", SERIES[2]), ("Answer = twin's label", SERIES[3]))):
        values = []
        for c in AUDIO_CONDITIONS:
            keys = [m for m in twin_truth if m in twins.get(c, {}) and m in original.get(c, {})]
            if not keys:
                values.append(None)
            elif i == 0:
                values.append(sum(twins[c][m] != original[c][m] for m in keys) / len(keys))
            else:
                values.append(sum(twins[c][m] == twin_truth[m] for m in keys) / len(keys))
        xs = [k + (i - 0.5) * width for k in range(len(AUDIO_CONDITIONS))]
        bars = right.bar(xs, [v or 0 for v in values], width - 0.03, color=color, label=name)
        _bar_labels(right, bars, values)
    if not twin_truth or not twins:
        right.text(0.5, 0.5, "no transplant_v1 results yet", transform=right.transAxes,
                   ha="center", va="center", color=INK_2, fontsize=9)
    right.set_xticks(range(len(AUDIO_CONDITIONS)), [NICE[c] for c in AUDIO_CONDITIONS])
    right.set_ylim(0, 1)
    right.set_ylabel("share of twins (test split)")
    right.set_title("Same words, swapped intonation", loc="left")
    right.legend(loc="upper left")
    fig.suptitle(run.name, x=0.01, ha="left", fontsize=9, color=INK_2)
    fig.tight_layout()
    _save(fig, out / "listening.png")
    plt.close(fig)


def confusion(plt, run, out, truth):
    tuned = _read_predictions(run / "test" / "predictions.jsonl")
    for condition in ("audio_context", "audio_only"):
        preds = tuned.get(condition)
        if not preds:
            continue
        moves = [m for m in preds if m in truth]
        rows = sorted({truth[m] for m in moves})
        cols = sorted({p for m in moves for p in [preds[m]] if p is not None}) + ["(failed)"]
        counts = Counter((truth[m], preds[m] if preds[m] is not None else "(failed)") for m in moves)
        matrix = [[counts[(r, c)] for c in cols] for r in rows]
        shares = [[v / max(1, sum(row)) for v in row] for row in matrix]
        fig, ax = plt.subplots(figsize=(0.75 * len(cols) + 2.5, 0.5 * len(rows) + 1.8))
        ax.imshow(shares, cmap=SEQUENTIAL, vmin=0, vmax=1, aspect="auto")
        ax.grid(False)
        for i, row in enumerate(matrix):
            for j, value in enumerate(row):
                if value:
                    ax.text(j, i, str(value), ha="center", va="center", fontsize=7.5,
                            color="white" if shares[i][j] > 0.55 else INK)
        ax.set_xticks(range(len(cols)), cols, rotation=35, ha="right")
        ax.set_yticks(range(len(rows)), rows)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title(f"Test confusion, {NICE[condition]} (shade = share of the true row)", loc="left")
        fig.tight_layout()
        _save(fig, out / f"confusion_{condition}.png")
        plt.close(fig)


def seeds_summary(plt, runs, out, truth):
    per_condition = {c: [] for c in CONDITIONS}
    for run in runs:
        preds = _read_predictions(run / "test" / "predictions.jsonl")
        for c in CONDITIONS:
            if c in preds:
                per_condition[c].append(_f1(preds[c], truth))
    conditions = [c for c in CONDITIONS if per_condition[c]]
    if not conditions:
        return
    zero = _read_predictions(ZERO_SHOT)
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    width = 0.38
    zs = [_f1(zero.get(c, {}), truth) for c in conditions]
    bars = ax.bar([k - width / 2 for k in range(len(conditions))], [v or 0 for v in zs], width - 0.03,
                  color=SERIES[1], label=ZERO_SHOT_NAME)
    _bar_labels(ax, bars, zs)
    means = [statistics.mean(per_condition[c]) for c in conditions]
    sds = [statistics.stdev(per_condition[c]) if len(per_condition[c]) > 1 else 0 for c in conditions]
    bars = ax.bar([k + width / 2 for k in range(len(conditions))], means, width - 0.03, color=SERIES[0],
                  yerr=sds, error_kw={"ecolor": INK_2, "elinewidth": 1, "capsize": 3},
                  label=f"Fine-tuned, mean ± sd over {len(runs)} runs")
    _bar_labels(ax, bars, means)
    ax.set_xticks(range(len(conditions)), [NICE[c] for c in conditions])
    ax.set_ylim(0, 1)
    ax.set_ylabel("macro-F1 (test split)")
    ax.set_title("Test macro-F1 across seeds", loc="left")
    ax.legend(loc="upper left")
    fig.tight_layout()
    _save(fig, out / "seeds_summary.png")
    (out / "seeds_summary.json").write_text(json.dumps(
        {"runs": [str(r) for r in runs],
         "macro_f1": {c: {"values": per_condition[c], "mean": m, "sd": s}
                      for c, m, s in zip(conditions, means, sds)}}, indent=2) + "\n")
    plt.close(fig)


def main(argv=None):
    from .data import split_records

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, default=REPO / "runs" / "summary",
                        help="where seeds_summary.png goes when several runs are given")
    parser.add_argument("--splits-dir", type=Path)
    args = parser.parse_args(argv)
    plt = _style()
    truth = {r["move"]: r["true_label"] for r in split_records("test", args.splits_dir)}
    for run in args.runs:
        out = run / "plots"
        training_loss(plt, run, out)
        validation(plt, run, out)
        test_vs_zero_shot(plt, run, out, truth)
        listening(plt, run, out, truth)
        confusion(plt, run, out, truth)
    if len(args.runs) > 1:
        seeds_summary(plt, args.runs, args.out, truth)
    return 0


if __name__ == "__main__":
    sys.exit(main())
