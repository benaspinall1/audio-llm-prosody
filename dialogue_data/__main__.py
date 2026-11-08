"""Export corpus-neutral examples: python -m dialogue_data --help."""

import argparse
import fnmatch
import json
from pathlib import Path

from data_loader import export_conversation_clips

from .adapters.hcrc import DATA_DIR, HCRCAdapter
from .export import conversation_directory, export_conversation, load_report, sample_id
from .labels import LabelMapping


def nonnegative(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be nonnegative")
    return number


def export_is_complete(output_dir, corpus, conversation_id, utterance_ids):
    """True when this conversation's manifest already points at every clip."""
    root = conversation_directory(output_dir, conversation_id)
    if not root.is_dir():
        return False
    expected = {sample_id(corpus, conversation_id, utterance) for utterance in utterance_ids}
    found = set()
    manifests = list(root.rglob("manifest.jsonl"))
    if not manifests:
        return False
    for manifest in manifests:
        for line in manifest.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            audio = row.get("audio")
            if row.get("sample_id") not in expected or not audio or not (manifest.parent / audio).is_file():
                return False
            found.add(row["sample_id"])
    return found == expected


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("conversations", nargs="*", help="conversation IDs or quoted glob patterns")
    parser.add_argument("--from-report", type=Path,
                        help="select_short JSON report; export its utterances and save their audio")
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
    if args.from_report and args.label:
        parser.error("--from-report already chooses the utterances; omit --label")
    if not args.conversations and args.from_report is None:
        parser.error("give conversation IDs or --from-report")
    adapter = HCRCAdapter(args.data_dir)
    available = adapter.list_conversations()
    try:
        report_groups = None
        if args.from_report:
            corpus, report_groups = load_report(args.from_report)
            report_ids = list(dict.fromkeys(cid for _, cid in report_groups))
            if args.conversations:
                selected = []
                for pattern in args.conversations:
                    matches = fnmatch.filter(report_ids, pattern)
                    if not matches:
                        parser.error(f"no conversations in the report match {pattern!r}")
                    selected.extend(cid for cid in matches if cid not in selected)
            else:
                selected = report_ids
        else:
            corpus = None
            selected = list(dict.fromkeys(cid for pattern in args.conversations
                                          for cid in fnmatch.filter(available, pattern)))
            if not selected:
                parser.error("no conversations matched")
        missing = [cid for cid in selected if cid not in set(available)]
        if missing:
            raise ValueError(f"unknown conversation IDs: {', '.join(missing)}")
        mapping = LabelMapping(**json.loads(args.mapping.read_text())) if args.mapping else None
        for cid in selected:
            conversation = adapter.load_conversation(cid)
            if corpus is not None and conversation.corpus != corpus:
                raise ValueError(f"{cid} belongs to {conversation.corpus}, report says {corpus}")
            if mapping:
                conversation = mapping.apply(conversation)
            ids = report_groups[(corpus, cid)] if report_groups is not None else None
            source = next(iter(conversation.audio_sources.values()), None)
            save_audio = bool(args.from_report or args.save_audio)
            already = ids is not None and export_is_complete(args.output, conversation.corpus, cid, ids)
            export_options = dict(
                labels=None if args.from_report else args.label, before=args.before, after=args.after,
                label_space=args.label_space, audio_scope=args.audio_scope, utterance_ids=ids,
                save_audio=save_audio, save_text=not args.no_text, padding=args.padding,
                mono=args.mono, rate=args.rate, overwrite=args.overwrite,
            )
            if save_audio and source and not source.available and not already and not args.from_report:
                if not adapter.ensure_audio(cid, download=True):
                    raise FileNotFoundError(f"audio unavailable for {cid!r}: {source.path}")
            if already:
                count = len(ids)
                print(f"{conversation.corpus}/{cid}: {count} examples already exported")
            elif args.from_report:
                count = export_conversation_clips(conversation, args.output, **export_options)
                print(f"{conversation.corpus}/{cid}: {count} examples")
            else:
                count = export_conversation(conversation, args.output, **export_options)
                print(f"{conversation.corpus}/{cid}: {count} examples")
            if args.from_report and save_audio and source and source.path and source.path.is_file():
                source.path.unlink()
                print(f"removed full recording {source.path.name}")
    except (OSError, ValueError, TypeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
