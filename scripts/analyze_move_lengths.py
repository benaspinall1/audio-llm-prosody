#!/usr/bin/env python3
"""Plot move sentence lengths for each move label folder under clips/.

Reads every clips/<dialogue>/<label>/manifest.jsonl, pools moves by label, and
plots the distribution of sentence length (words) and duration (seconds).

Examples:
    python -m scripts.analyze_move_lengths                      # all dialogues -> plots/move_lengths.png
    python -m scripts.analyze_move_lengths -d q1ec1             # one dialogue -> clips/q1ec1/move_lengths.png
    python -m scripts.analyze_move_lengths -d q1ec1 q1ec2       # only these dialogues -> plots/move_lengths.png
    python -m scripts.analyze_move_lengths -o plots/lengths.png --show
"""

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLIPS_DIR = ROOT / "clips"
DEFAULT_OUT = ROOT / "plots" / "move_lengths.png"


def iter_moves(clips_dir, dialogues=None):
    """Read both legacy and corpus-namespaced manifests using row metadata."""
    for manifest in sorted(Path(clips_dir).rglob("manifest.jsonl")):
        fallback_dialogue, fallback_label = manifest.parent.parent.name, manifest.parent.name
        with manifest.open() as file:
            for line in file:
                if line.strip():
                    move = json.loads(line)
                    dialogue = move.get("conversation_id", move.get("dialogue", fallback_dialogue))
                    label = move.get("label", fallback_label)
                    if not dialogues or dialogue in dialogues:
                        yield dialogue, label, move


def load_moves(clips_dir, dialogues=None):
    words = defaultdict(list)
    seconds = defaultdict(list)
    for dialogue, label, move in iter_moves(clips_dir, dialogues):
        if dialogues and dialogue not in dialogues:
            continue
        words[label].append(len(move["text"].split()))
        if move.get("start") is not None and move.get("end") is not None:
            seconds[label].append(move["end"] - move["start"])
    return words, seconds


def print_summary(words, seconds, labels):
    print(f"{'label':<12} {'n':>5} {'mean_w':>7} {'med_w':>6} {'max_w':>6} {'mean_s':>7} {'timed':>6}")
    for label in labels:
        w, s = words[label], seconds[label]
        mean_seconds = f"{statistics.mean(s):.2f}" if s else "n/a"
        print(f"{label:<12} {len(w):>5} {statistics.mean(w):>7.2f} "
              f"{statistics.median(w):>6.1f} {max(w):>6} {mean_seconds:>7} {len(s):>6}")


def boxplot(ax, data, labels, ylabel):
    ax.boxplot([data[l] for l in labels], tick_labels=labels, showmeans=True,
               meanprops={"marker": "D", "markerfacecolor": "white", "markeredgecolor": "black"})
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.3)
    ax.tick_params(axis="x", rotation=45)


def plot(words, seconds, labels, out, title):
    import matplotlib.pyplot as plt

    fig, (ax_w, ax_s) = plt.subplots(2, 1, figsize=(12, 9), sharex=True)
    boxplot(ax_w, words, labels, "Sentence length (words)")
    boxplot(ax_s, seconds, labels, "Duration (seconds)")

    for i, label in enumerate(labels, start=1):
        ax_w.annotate(f"n={len(words[label])}", (i, 1.0), xycoords=("data", "axes fraction"),
                      xytext=(0, 4), textcoords="offset points", ha="center", fontsize=8)

    ax_s.set_xlabel("Move label")
    fig.suptitle(title)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-c", "--clips-dir", type=Path, default=CLIPS_DIR)
    parser.add_argument("-d", "--dialogues", nargs="+", help="restrict to these dialogue IDs")
    parser.add_argument("-o", "--out", type=Path,
                        help=f"output image (default: clips/<dialogue>/move_lengths.png for a single "
                             f"dialogue, otherwise {DEFAULT_OUT.name})")
    parser.add_argument("--show", action="store_true", help="open the plot window")
    parser.add_argument("--title", help="custom plot title")
    parser.add_argument("--summary-only", action="store_true", help="print statistics without matplotlib")
    args = parser.parse_args()
    if args.out is None:
        if args.dialogues and len(args.dialogues) == 1:
            args.out = args.clips_dir / args.dialogues[0] / "move_lengths.png"
        else:
            args.out = DEFAULT_OUT

    words, seconds = load_moves(args.clips_dir, set(args.dialogues or []))
    if not words:
        raise SystemExit(f"no manifests found under {args.clips_dir}")

    labels = sorted(words, key=lambda l: statistics.mean(words[l]), reverse=True)
    n_dialogues = len({(move.get("corpus", "hcrc"), dialogue)
                       for dialogue, _, move in iter_moves(args.clips_dir, set(args.dialogues or []))})
    title = args.title or f"Dialogue-act lengths by label ({sum(map(len, words.values()))} moves, {n_dialogues} dialogues)"

    print_summary(words, seconds, labels)
    if args.summary_only:
        return
    plot(words, seconds, labels, args.out, title)
    print(f"\nsaved plot to {args.out}")
    if args.show:
        import matplotlib.pyplot as plt
        plt.show()


if __name__ == "__main__":
    main()
