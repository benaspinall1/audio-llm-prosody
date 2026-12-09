"""Paper figures for the zero-shot results (single ACL column, PDF + PNG).

    python scripts/zero_shot/plot_figures.py

Reads results/zero_shot_test/summary.json and listening_summary.json (run
score_test_split.py and score_listening.py first) and writes
results/zero_shot_test/figures/:

- zero_shot_test.{pdf,png}: accuracy and macro-F1 per condition with
  conversation-bootstrap 95% CIs, against two train-only references.
- listening_test.{pdf,png}: share of answers that changed when only the
  pitch changed, split by where the answer went.
- results/zero_shot_scored/figures/zero_shot_scored.{pdf,png} (if
  results/zero_shot_scored/calibration.json exists; run
  calibrate.py and score_test_split.py for each rule first): the original
  greedy answers against six-tag label scoring, raw and calibrated.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / "results" / "zero_shot_test"
SCORED = REPO / "results" / "zero_shot_scored"
OUT = RESULTS / "figures"

SURFACE, TEXT, TEXT_2, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
SERIES_1, SERIES_2, SERIES_3 = "#257de0", "#f47230", "#00b894"  # reference palette slots 1-3 (validated, light)
WIDTH = 3.15                                # one ACL column, inches
DASHES = ((0, (3, 2)), (0, (1, 1.5)))
NAMES = {"text_only": "Text only", "text_context": "Text + context",
         "audio_only": "Audio only", "audio_context": "Audio + context"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7.5, "axes.titlesize": 8, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2,
    "xtick.color": TEXT_2, "ytick.color": TEXT, "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE, "pdf.fonttype": 42})


def _save(fig, name, out=None):
    out = out or OUT
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out / name}.pdf/.png")


def zero_shot(summary):
    systems = summary["systems"]
    conditions = list(NAMES)
    fig, axes = plt.subplots(2, 1, figsize=(WIDTH, 2.9), sharey=True)
    panels = (("accuracy", "Accuracy (%)", 100, "{:.1f}"), ("macro_f1", "Macro-F1", 1, "{:.2f}"))
    refs = (("majority_label (train)", "always most common tag"), ("word_majority (train)", "word's most common tag"))
    for ax, (key, title, scale, fmt) in zip(axes, panels):
        ys = list(range(len(conditions)))[::-1]
        for y, c in zip(ys, conditions):
            e = systems[c]
            lo, hi = (v * scale for v in e[f"{key}_ci95"])
            ax.plot([lo, hi], [y, y], color=SERIES_1, linewidth=2, solid_capstyle="round")
            ax.plot(e[key] * scale, y, "o", markersize=5.5, color=SERIES_1,
                    markeredgecolor=SURFACE, markeredgewidth=1.2, zorder=3)
            ax.annotate(fmt.format(e[key] * scale), (hi, y), xytext=(4, 0), textcoords="offset points",
                        va="center", fontsize=7, color=TEXT, zorder=4,
                        bbox=dict(boxstyle="square,pad=0.1", fc=SURFACE, ec="none"))
        top = max(systems[r][key] for r, _ in refs) * scale
        for (r, label), dash in zip(refs, DASHES):
            ax.axvline(systems[r][key] * scale, color=TEXT_2, linewidth=1, linestyle=dash, zorder=1, label=label)
        ax.set_yticks(ys, [NAMES[c] for c in conditions])
        ax.tick_params(axis="y", length=0)
        ax.set_xlim(0, top * 1.12)
        ax.set_ylim(-0.6, len(conditions) - 0.1)
        ax.grid(axis="x", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.set_title(title, color=TEXT)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.tight_layout(h_pad=1.2, rect=(0, 0.07, 1, 1))
    fig.legend(handles, [f"{l} (train split)" for l in labels], loc="lower center", ncol=1, frameon=False,
               fontsize=6.5, handlelength=2.2, bbox_to_anchor=(0.5, 0))
    _save(fig, "zero_shot_test")


def listening(report):
    rows = []
    for variant, vname in (("pitch_flat_v1", "Flattened"), ("transplant_v1", "Transplanted")):
        for c in ("audio_only", "audio_context"):
            e = report["results"][f"{variant}/{c}"]
            if variant == "transplant_v1":
                other = e["changed_to_another_tag"]
                twin = e["flip_rate"] - other
            else:
                other, twin = e["flip_rate"], 0.0
            rows.append((f"{vname}, {NAMES[c].lower()}", twin * 100, other * 100, e["flip_rate_ci95"]))
    fig, ax = plt.subplots(figsize=(WIDTH, 1.75))
    ys = list(range(len(rows)))[::-1]
    gap = 0.12  # a thin surface gap between segments, in data units (%)
    for y, (label, twin, other, ci) in zip(ys, rows):
        if twin:
            ax.barh(y, twin, height=0.56, color=SERIES_1, linewidth=0)
        ax.barh(y, other - gap if twin else other, left=twin + (gap if twin else 0), height=0.56,
                color=SERIES_2, linewidth=0)
        # The twin segments are too narrow to hold a number, so it goes beside the total.
        text = f"{twin + other:.1f}%" + (f"  ({twin:.1f} to twin)" if twin else "")
        ax.annotate(text, (twin + other, y), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=6.8, color=TEXT)
    ax.set_yticks(ys, [r[0] for r in rows])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 30)
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.set_xlabel("Answers that changed (% of matched clips)")
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    handles = [plt.Rectangle((0, 0), 1, 1, color=SERIES_1), plt.Rectangle((0, 0), 1, 1, color=SERIES_2)]
    ax.legend(handles, ["to the twin's tag", "to another tag"], loc="lower left", bbox_to_anchor=(0, 1.0),
              ncol=2, frameon=False, fontsize=6.5, handlelength=1, handleheight=0.8, borderaxespad=0.2)
    fig.tight_layout()
    _save(fig, "listening_test")


def scored(original, raw, calibrated, rule):
    """Original greedy answers vs six-tag scoring (raw and calibrated), per condition."""
    series = (("Generated, 12 labels", original, SERIES_1, "o"),
              ("Scored, 6 tags", raw, SERIES_2, "s"),
              (f"Scored, 6 tags, calibrated ({rule})", calibrated, SERIES_3, "D"))
    conditions = list(NAMES)
    fig, axes = plt.subplots(2, 1, figsize=(WIDTH, 4.6), sharey=True)
    panels = (("accuracy", "Accuracy (%)", 100, "{:.0f}"), ("macro_f1", "Macro-F1", 1, "{:.2f}"))
    refs = (("majority_label (train)", "always most common tag"), ("word_majority (train)", "word's most common tag"))
    for ax, (key, title, scale, fmt) in zip(axes, panels):
        base = list(range(len(conditions)))[::-1]
        top = 0
        for k, (name, summary, color, marker) in enumerate(series):
            for y0, c in zip(base, conditions):
                y = y0 + 0.28 * (1 - k)
                e = summary["systems"][c]
                lo, hi = (v * scale for v in e[f"{key}_ci95"])
                top = max(top, hi)
                ax.plot([lo, hi], [y, y], color=color, linewidth=1.6, solid_capstyle="round")
                ax.plot(e[key] * scale, y, marker, markersize=4.5, color=color, markeredgecolor=SURFACE,
                        markeredgewidth=1, zorder=3, label=name if y0 == base[0] else None)
                ax.annotate(fmt.format(e[key] * scale), (hi, y), xytext=(3, 0), textcoords="offset points",
                            va="center", fontsize=6, color=TEXT, zorder=4,
                            bbox=dict(boxstyle="square,pad=0.05", fc=SURFACE, ec="none"))
        for (r, label), dash in zip(refs, DASHES):
            value = original["systems"][r][key] * scale
            top = max(top, value)
            ax.axvline(value, color=TEXT_2, linewidth=1, linestyle=dash, zorder=1, label=f"{label} (train split)")
        ax.set_yticks(base, [NAMES[c] for c in conditions])
        ax.tick_params(axis="y", length=0)
        ax.set_xlim(0, top * 1.15)
        ax.set_ylim(-0.6, len(conditions) - 0.4)
        ax.grid(axis="x", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.set_title(title, color=TEXT)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.tight_layout(h_pad=1.4, rect=(0, 0.19, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncol=1, frameon=False, fontsize=6.5, handlelength=2.2,
               bbox_to_anchor=(0.5, 0))
    _save(fig, "zero_shot_scored", SCORED / "figures")


def main():
    zero_shot(json.loads((RESULTS / "summary.json").read_text()))
    listening(json.loads((RESULTS / "listening_summary.json").read_text()))
    if (SCORED / "calibration.json").exists():
        rule = json.loads((SCORED / "calibration.json").read_text())["chosen_rule"]
        read = lambda name: json.loads((SCORED / name / "summary.json").read_text())
        scored(json.loads((RESULTS / "summary.json").read_text()), read("test_raw"), read(f"test_{rule}"), rule)


if __name__ == "__main__":
    main()
