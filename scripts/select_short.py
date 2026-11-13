"""List short utterances of one dialogue-act tag and split their conversations.

An utterance is short when it has one to three lexical tokens. The report keeps
only the native tag passed with --label, matched exactly, and only phrases that
appear in at least --min-conversations conversations (default 10). Conversations
that contain one of those utterances are split 80/10/10 by conversation with seed 576.

Examples:
    python -m scripts.select_short --label acknowledge
    python -m scripts.select_short --label acknowledge --json
    python -m scripts.select_short --label acknowledge --output reports/short.json
    python -m scripts.select_short --label acknowledge -c 'q1*' --exclude-label uncodable
"""

import argparse
import fnmatch
import json
import sys
import textwrap
from pathlib import Path

from dialogue_data.adapters.hcrc import DATA_DIR, HCRCAdapter
from dialogue_data.short_utterances import SPLIT_NAMES, summarize_short


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def print_summary(report):
    definition = report["definition"]
    print(f"Dialogue-act tag: {report['scope']['label']}")
    print(f"Short utterances: {report['utterance_count']} "
          f"(1–{definition['max_tokens']} tokens, phrase in at least "
          f"{definition['min_conversations']} conversations) "
          f"in {report['conversation_count']} conversations, "
          f"{report['form_count']} lexical forms "
          f"({report['multi_label_form_count']} under more than one native label).")
    print(f"{report['scope']['conversations_scanned']} conversations searched, "
          f"{report['scope']['utterances_scanned']} utterances scanned.")
    forms = report["forms"]
    if forms:
        print(f"\n{'Form':<24} {'Tokens':>6} {'Utterances':>11} {'Conversations':>14}  Labels")
        for row in forms:
            labels = ", ".join(f"{item['label']} ({item['utterance_count']})" for item in row["labels"])
            print(f"{row['form']:<24} {row['token_count']:>6} {row['utterance_count']:>11} "
                  f"{row['conversation_count']:>14}  {labels}")
    else:
        print("\nNo short utterances.")
    splits = report["splits"]
    print(f"\nConversation splits, seed {splits['seed']} ({splits['population']}):")
    for name in SPLIT_NAMES:
        ids = splits[name]
        print(f"{name}: {len(ids)}")
        if ids:
            print(textwrap.fill(", ".join(ids), width=100, initial_indent="  ", subsequent_indent="  "))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--label", required=True,
                        help="native dialogue-act tag to include, matched exactly")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("-c", "--conversation", action="append", help="conversation ID or quoted glob; repeatable")
    parser.add_argument("--exclude-label", action="append", default=[], help="native label to exclude; repeatable")
    parser.add_argument("--max-tokens", type=positive, default=3, help="maximum lexical tokens in a short utterance")
    parser.add_argument("--min-conversations", type=positive, default=10,
                        help="keep a phrase only when it appears in at least this many conversations")
    parser.add_argument("--examples", type=int, default=3, help="example utterances per label within each form; 0 disables")
    parser.add_argument("--json", action="store_true", help="print JSON instead of a human-readable summary")
    parser.add_argument("--output", type=Path, help="also save the complete JSON report")
    args = parser.parse_args(argv)
    if args.examples < 0:
        parser.error("--examples must be nonnegative")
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
        report = summarize_short(adapter, selected, label=args.label, max_tokens=args.max_tokens,
                                 exclude_labels=args.exclude_label, examples_per_label=args.examples,
                                 min_conversations=args.min_conversations)
        serialized = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(serialized, encoding="utf-8")
            print(f"Saved JSON to {args.output}", file=sys.stderr)
        if args.json:
            print(serialized, end="")
        else:
            print_summary(report)
    except (OSError, ValueError, TypeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
