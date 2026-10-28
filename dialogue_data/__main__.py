"""Export corpus-neutral examples: python -m dialogue_data --help."""

import argparse
import fnmatch
import json
from pathlib import Path

from .adapters.hcrc import DATA_DIR, HCRCAdapter
from .export import export_conversation
from .labels import LabelMapping


def nonnegative(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be nonnegative")
    return number


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("conversations", nargs="+", help="conversation IDs or quoted glob patterns")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="HCRC Data directory")
    parser.add_argument("--output", type=Path, required=True, help="output root for this experiment")
    parser.add_argument("--label", action="append", help="target label; repeat for multiple labels")
    parser.add_argument("--mapping", type=Path, help="JSON LabelMapping configuration")
    parser.add_argument("--label-space", choices=["native", "mapped"], default="native")
    parser.add_argument("--before", type=nonnegative, default=0, help="preceding annotated units")
    parser.add_argument("--after", type=nonnegative, default=0, help="following annotated units")
    parser.add_argument("--audio-scope", choices=["target", "context"], default="context")
    parser.add_argument("--save-audio", action="store_true")
    parser.add_argument("--no-text", action="store_true")
    parser.add_argument("--padding", type=float, default=0.0)
    parser.add_argument("--mono", action="store_true")
    parser.add_argument("--rate", type=int)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if args.label_space == "mapped" and args.mapping is None:
        parser.error("--label-space mapped requires --mapping")
    adapter = HCRCAdapter(args.data_dir)
    available = adapter.list_conversations()
    selected = list(dict.fromkeys(cid for pattern in args.conversations
                                  for cid in fnmatch.filter(available, pattern)))
    if not selected:
        parser.error("no conversations matched")
    try:
        mapping = LabelMapping(**json.loads(args.mapping.read_text())) if args.mapping else None
        for cid in selected:
            conversation = adapter.load_conversation(cid)
            if mapping:
                conversation = mapping.apply(conversation)
            count = export_conversation(
                conversation, args.output, args.label, args.before, args.after,
                args.label_space, args.audio_scope, save_audio=args.save_audio,
                save_text=not args.no_text, padding=args.padding, mono=args.mono,
                rate=args.rate, overwrite=args.overwrite,
            )
            print(f"{conversation.corpus}/{cid}: {count} examples")
    except (OSError, ValueError, TypeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
