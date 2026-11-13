"""Find a word's conversations and dialogue-act labels without needing audio.

Examples:
    python -m scripts.analyze_word right
    python -m scripts.analyze_word right --json
    python -m scripts.analyze_word right --output reports/right.json --plot plots/right.png
    python -m scripts.analyze_word okay -c 'q1*' --exclude-label uncodable
"""

import argparse
import fnmatch
import json
import sys
import textwrap
from pathlib import Path

from dialogue_data.adapters.hcrc import DATA_DIR, HCRCAdapter
from dialogue_data.labels import LabelMapping
from dialogue_data.word_stats import analyze_word


def print_summary(report):
    print(f"Word: {report['normalized_word']!r}")
    print(f"{report['occurrence_count']} occurrences in {report['utterance_count']} utterances, "
          f"{report['conversation_count']} conversations, {report['label_count']} dialogue-act labels "
          f"({report['scope']['conversations_scanned']} conversations searched).")
    if report["labels"]:
        print(f"\n{'Label':<20} {'Occurrences':>12} {'Utterances':>12} {'Conversations':>14}")
        for row in report["labels"]:
            print(f"{row['label']:<20} {row['occurrence_count']:>12} "
                  f"{row['utterance_count']:>12} {row['conversation_count']:>14}")
        ids = ", ".join(row["conversation_id"] for row in report["conversations"])
        print("\n" + textwrap.fill("Conversations: " + ids, width=100))
    print("\n" + textwrap.fill(report["interpretation"], width=100))


def plot_report(report, path):
    """Save a standalone two-panel figure; import matplotlib only when requested."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.gridspec import GridSpec
    from matplotlib.ticker import MaxNLocator

    word = report["normalized_word"]
    rows = report["labels"]
    fig = Figure(figsize=(12, max(5.5, len(rows) * 0.42 + 3.8)))
    FigureCanvasAgg(fig)
    grid = GridSpec(
        3, 2, figure=fig, height_ratios=[0.7, 5.0, 0.55],
        left=0.15, right=0.97, top=0.97, bottom=0.04, hspace=0.35, wspace=0.22,
    )
    title_axis = fig.add_subplot(grid[0, :])
    title_axis.axis("off")
    title_axis.text(
        0.5, 0.5,
        f"{word!r}: {report['occurrence_count']} occurrences in "
        f"{report['utterance_count']} utterances\n"
        f"across {report['conversation_count']} conversations "
        f"({report['label_count']} labels)",
        ha="center", va="center", fontsize=13,
    )
    left = fig.add_subplot(grid[1, 0])
    right = fig.add_subplot(grid[1, 1], sharey=left)
    panels = [
        (left, "occurrence_count", "Frequency",
         f"Times {word!r} appears\nin utterances with this label", "#3568a8"),
        (right, "conversation_count", "Spread",
         f"Distinct conversations with\n≥1 {word!r} under this label", "#34846e"),
    ]
    for axis, field, title, xlabel, color in panels:
        values = [row[field] for row in rows]
        bars = axis.barh(range(len(rows)), values, color=color)
        axis.set_yticks(range(len(rows)), labels=[row["label"] for row in rows])
        axis.bar_label(bars, padding=3)
        axis.set_title(title, fontsize=12, pad=8)
        axis.set_xlabel(xlabel)
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        axis.set_axisbelow(True)
        axis.grid(axis="x", alpha=0.2)
        axis.set_xlim(0, max(values, default=1) * 1.18)
        if not rows:
            axis.text(0.5, 0.5, "No matching occurrences", ha="center", transform=axis.transAxes)
    left.invert_yaxis()
    left.set_ylabel("Dialogue act of the utterance containing the word")
    foot = fig.add_subplot(grid[2, :])
    foot.axis("off")
    foot.text(
        0.5, 0.5,
        "Left counts every hit; right counts each conversation at most once per label. "
        "The same conversation can appear under multiple labels.",
        ha="center", va="center", fontsize=9, style="italic", color="#444444",
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("word", help="single word to look up; case-insensitive by default")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("-c", "--conversation", action="append", help="conversation ID or quoted glob; repeatable")
    parser.add_argument("--case-sensitive", action="store_true")
    parser.add_argument("--exclude-label", action="append", default=[], help="label to exclude; repeatable")
    parser.add_argument("--mapping", type=Path, help="JSON LabelMapping configuration")
    parser.add_argument("--label-space", choices=["native", "mapped"], default="native")
    parser.add_argument("--examples", type=int, default=3, help="example utterances per label in JSON; 0 disables")
    parser.add_argument("--json", action="store_true", help="print JSON instead of a human-readable summary")
    parser.add_argument("--output", type=Path, help="also save the complete JSON report")
    parser.add_argument("--plot", type=Path, help="save a PNG, SVG, or PDF plot (requires matplotlib)")
    args = parser.parse_args(argv)
    if args.examples < 0:
        parser.error("--examples must be nonnegative")
    if args.label_space == "mapped" and args.mapping is None:
        parser.error("--label-space mapped requires --mapping")
    if args.plot and args.output and args.plot.resolve() == args.output.resolve():
        parser.error("--plot and --output must use different paths")
    try:
        adapter = HCRCAdapter(args.data_dir)
        available = adapter.list_conversations()
        if not available:
            parser.error(f"no annotated conversations found under {args.data_dir}")
        selected = None
        if args.conversation:
            selected = []
            for pattern in args.conversation:
                matches = fnmatch.filter(available, pattern)
                if not matches:
                    parser.error(f"no conversations match {pattern!r}")
                selected.extend(matches)
        mapping = LabelMapping(**json.loads(args.mapping.read_text())) if args.mapping else None
        report = analyze_word(adapter, args.word, selected, case_sensitive=args.case_sensitive,
                              label_space=args.label_space, mapping=mapping,
                              exclude_labels=args.exclude_label, examples_per_label=args.examples)
        serialized = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(serialized, encoding="utf-8")
            print(f"Saved JSON to {args.output}", file=sys.stderr)
        if args.json:
            print(serialized, end="")
        else:
            print_summary(report)
        if args.plot:
            plot_report(report, args.plot)
            print(f"Saved plot to {args.plot}", file=sys.stderr)
    except ModuleNotFoundError as error:
        parser.exit(1, f"Plotting requires matplotlib in this Python environment: {error}\n")
    except (OSError, ValueError, TypeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
