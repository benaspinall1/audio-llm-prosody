#!/usr/bin/env python3
"""Align HCRC Map Task audio with its transcript and dialogue-move labels.

Each dialogue (e.g. q1ec1) has one stereo audio file (signals/q1ec1.mix.wav) and,
per speaker (g = giver, f = follower), word-level timings (timed-units) and
dialogue-move annotations (moves) that point at ranges of those words. This module
joins them into time-stamped segments and cuts matching audio clips.

Library use:
    from hcrc.maptask_align import load_dialogue, select, extract_clip, clip_to_base64

    moves = load_dialogue("q1ec1")                      # every move, both speakers, time-ordered
    subset = select(moves, start=20, end=60)            # moves inside 20s..60s
    wav_bytes = extract_clip("q1ec1", subset[0].start, subset[-1].end)
    audio_b64 = clip_to_base64(wav_bytes)               # ready for an input_audio message

CLI examples:
    python -m hcrc.maptask_align q1ec1 --limit 10                     # first 10 moves
                                    # -> also saved as clips/q1ec1/q1ec1.n10.wav and .txt
    python -m hcrc.maptask_align q1ec1 --start 20 --end 60            # moves in a time window
    python -m hcrc.maptask_align q1ec1 --moves 5-12 --out clip.wav    # moves 5..12, audio to clip.wav
    python -m hcrc.maptask_align q1ec1 --label instruct --json        # filter by label, JSON output
    python -m hcrc.maptask_align q1ec1 --limit 10 --no-save           # print only, write nothing
    python -m hcrc.maptask_align --move q1ec1.g.move.24 --context 3   # one move plus the 3 moves before it
    python -m hcrc.maptask_align --move q1ec1.g.move.24 --context 3 --out ctx.wav   # ...and the audio covering them
    python -m hcrc.maptask_align --move q1ec1.g.move.24 --context 3 --save-audio --save-text
                                    # -> clips/q1ec1/instruct/context/q1ec1.g.move.24.ctx3.wav and .txt

Word-level windows (extra words can come from other moves and either speaker):
    python -m hcrc.maptask_align --move q1ec1.g.move.24 --word 1                  # just the 2nd word ("straight")
    python -m hcrc.maptask_align --move q1ec1.g.move.24 --word 1 --before 5 --after 2
    python -m hcrc.maptask_align --move q1ec1.g.move.24 --before 8                # whole move plus 8 words before it
    python -m hcrc.maptask_align --move q1ec1.g.move.24 --word 0 --before 5 --save-audio --save-text
                                    # -> clips/q1ec1/instruct/context/q1ec1.g.move.24.w0.b5.wav and .txt

Exporting every segment of a label to clips/<dialogue>/<label>/manifest.jsonl:
    python -m hcrc.maptask_align --make-dirs                          # create clips/<dialogue>/<label>/ for all dialogues
    python -m hcrc.maptask_align --export instruct                    # all dialogues whose audio is already downloaded
    python -m hcrc.maptask_align --export instruct -c q1ec1           # only one conversation
    python -m hcrc.maptask_align --export instruct -c q1ec1 -c "q2*"  # several (glob patterns allowed)
    python -m hcrc.maptask_align --export instruct --download         # fetch missing audio first
    python -m hcrc.maptask_align --export instruct -c q1ec1 --context 3   # add the 3 preceding moves to each line
    python -m hcrc.maptask_align --export all --save-audio --save-text --mono --rate 16000
                                                                 # also write per-move .wav / .txt files
"""

import argparse
import fnmatch
import json
import sys
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from dialogue_data.adapters.hcrc import DATA_DIR, HCRCAdapter, LABELS_FILE, SPEAKERS
from dialogue_data.audio import _resample, clip_to_base64, extract_audio
from dialogue_data.labels import load_label_descriptions
from dialogue_data.models import Word
from dialogue_data.selection import (format_transcript, format_word_window, select,
                                     with_context, word_window)

ROOT = Path(__file__).resolve().parents[1]
CLIPS_DIR = ROOT / "clips"
LABELS = list(load_label_descriptions(LABELS_FILE, excluded={"uncodable"}))


@dataclass
class Move:
    dialogue: str
    speaker: str  # "g" or "f"
    id: str
    label: str
    start: float
    end: float
    text: str
    words: list

    @property
    def role(self):
        return SPEAKERS[self.speaker]


def load_dialogue(dialogue, data_dir=DATA_DIR):
    """Legacy Move records, preserving the original public and JSON field layout."""
    conversation = HCRCAdapter(data_dir).load_conversation(dialogue)
    names = [field.name for field in fields(Move)]
    return [Move(**{name: getattr(utterance, name) for name in names})
            for utterance in conversation.utterances]


def audio_path(dialogue, data_dir=DATA_DIR):
    return HCRCAdapter(data_dir).audio_source(dialogue).path


def extract_clip(dialogue, start, end, data_dir=DATA_DIR, padding=0.0, mono=False, rate=None):
    """Compatibility wrapper returning WAV bytes for an HCRC dialogue."""
    return extract_audio(HCRCAdapter(data_dir).audio_source(dialogue), start, end,
                         padding=padding, mono=mono, rate=rate).data


def list_dialogues(data_dir=DATA_DIR):
    return HCRCAdapter(data_dir).list_conversations()


def resolve_dialogues(patterns, data_dir=DATA_DIR):
    """Expand dialogue IDs / glob patterns (e.g. 'q2*') against the known dialogues."""
    available = list_dialogues(data_dir)
    selected = []
    for pattern in patterns:
        matches = fnmatch.filter(available, pattern)
        if not matches:
            print(f"warning: no dialogue matches '{pattern}'", file=sys.stderr)
        selected.extend(m for m in matches if m not in selected)
    return selected


def make_clip_dirs(dialogues=None, clips_dir=CLIPS_DIR, labels=LABELS):
    """Create clips/<dialogue>/<label>/ for each dialogue and label."""
    for dialogue in dialogues or list_dialogues():
        for label in labels:
            (clips_dir / dialogue / label).mkdir(parents=True, exist_ok=True)


def ensure_audio(dialogue, download=False, data_dir=DATA_DIR):
    return HCRCAdapter(data_dir).ensure_audio(dialogue, download=download)


def export_label(label, dialogues=None, clips_dir=CLIPS_DIR, speaker=None, download=False, context=0,
                 save_audio=False, save_text=False, padding=0.0, mono=False, rate=None, overwrite=False):
    """Write clips/<dialogue>/<label>/manifest.jsonl listing every move with `label`.

    Each manifest line has the move's speaker, times, text, and the source wav it comes from, so the
    audio can be cut later with extract_clip(). With context > 0, each line also lists up to that many
    preceding moves under "context" and their earliest start as "context_start". With save_audio /
    save_text, each move is also written as <move_id>.wav / <move_id>.txt. Returns the number of moves.
    """
    total = 0
    for dialogue in dialogues or list_dialogues():
        has_audio = ensure_audio(dialogue, download)
        if save_audio and not has_audio:
            print(f"skip {dialogue}: no audio (use --download)", file=sys.stderr)
            continue
        all_moves = load_dialogue(dialogue)
        moves = select(all_moves, labels=[label], speaker=speaker)
        out_dir = clips_dir / dialogue / label
        out_dir.mkdir(parents=True, exist_ok=True)
        manifest = []
        for m in moves:
            row = {
                "id": m.id, "dialogue": dialogue, "label": m.label, "speaker": m.speaker, "role": m.role,
                "start": m.start, "end": m.end, "text": m.text,
                "source_audio": str(audio_path(dialogue).relative_to(ROOT)),
            }
            if context:
                before = with_context(all_moves, m.id, context)[:-1]
                row["context_start"] = min([c.start for c in before] + [m.start])
                row["context"] = [
                    {"id": c.id, "label": c.label, "speaker": c.speaker, "role": c.role,
                     "start": c.start, "end": c.end, "text": c.text}
                    for c in before
                ]
            if save_audio:
                wav_path = out_dir / f"{m.id}.wav"
                if overwrite or not wav_path.exists():
                    wav_path.write_bytes(extract_clip(dialogue, m.start, m.end, padding=padding, mono=mono, rate=rate))
                row["audio"] = wav_path.name
            if save_text:
                txt_path = out_dir / f"{m.id}.txt"
                txt_path.write_text(m.text + "\n")
                row["transcript"] = txt_path.name
            manifest.append(row)
        (out_dir / "manifest.jsonl").write_text("".join(json.dumps(row) + "\n" for row in manifest))
        print(f"{dialogue}/{label}: {len(moves)} moves")
        total += len(moves)
    return total


def _positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be > 0")
    return value


def _nonneg_int(text):
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError("must be >= 0")
    return value


def _parse_range(text):
    lo, _, hi = text.partition("-")
    return int(lo), int(hi or lo)


def range_suffix(args):
    """File-name suffix describing a range selection, e.g. '.t20-60.g.m5-12.n10'."""
    parts = []
    if args.start is not None or args.end is not None:
        lo = f"{args.start:g}" if args.start is not None else ""
        hi = f"{args.end:g}" if args.end is not None else ""
        parts.append(f"t{lo}-{hi}")
    if args.label and len(args.label) > 1:
        parts.append("+".join(args.label))
    if args.speaker:
        parts.append(args.speaker)
    if args.moves:
        parts.append(f"m{args.moves[0]}-{args.moves[1]}")
    if args.limit:
        parts.append(f"n{args.limit}")
    return "".join("." + p for p in parts) or ".all"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dialogues", nargs="*",
                        help="dialogue ID (e.g. q1ec1); with --export/--make-dirs, any number of IDs or glob patterns")
    parser.add_argument("-c", "--conversation", action="append", default=[], metavar="ID",
                        help="conversation ID or glob pattern, e.g. q1ec1 or 'q2*' (repeatable; same as a positional ID)")
    parser.add_argument("--make-dirs", action="store_true", help="create clips/<dialogue>/<label>/ folders and exit")
    parser.add_argument("--export", metavar="LABEL", choices=LABELS + ["all"],
                        help="save every segment with this label (or 'all') to clips/<dialogue>/<label>/")
    parser.add_argument("--download", action="store_true", help="with --export, download missing dialogue audio")
    parser.add_argument("--save-audio", action="store_true",
                        help="with --export, write a <move_id>.wav per move; with --move, write the move (plus context) "
                             "to clips/<dialogue>/<label>/<move_id>.wav (or <label>/context/ with --context/--word/"
                             "--before/--after); range selections are always saved (see --no-save)")
    parser.add_argument("--save-text", action="store_true",
                        help="like --save-audio, but writes the transcript as .txt")
    parser.add_argument("--no-save", action="store_true",
                        help="don't auto-save range selections (--limit/--moves/--start/--end/...) to "
                             "clips/<dialogue>/ (or clips/<dialogue>/<label>/ with a single --label)")
    parser.add_argument("--overwrite", action="store_true", help="with --export --save-audio, rewrite existing wav files")
    parser.add_argument("--move", metavar="MOVE_ID",
                        help="show one move, e.g. q1ec1.g.move.24 (or g.move.24 with a conversation given)")
    parser.add_argument("--context", type=_positive_int, default=0, metavar="N",
                        help="with --move or --export, include the N moves before each move")
    parser.add_argument("--word", type=int, metavar="I",
                        help="with --move, anchor on word I of the move (0 = first, -1 = last) instead of the whole move")
    parser.add_argument("--before", type=_nonneg_int, default=0, metavar="N",
                        help="with --move, add the N words before the anchor (any speaker)")
    parser.add_argument("--after", type=_nonneg_int, default=0, metavar="N",
                        help="with --move, add the N words after the anchor (any speaker)")
    parser.add_argument("--start", type=float, help="window start in seconds")
    parser.add_argument("--end", type=float, help="window end in seconds")
    parser.add_argument("--moves", type=_parse_range, help="move index range after filtering, e.g. 5-12 (inclusive)")
    parser.add_argument("--limit", type=int, help="only keep the first N moves after filtering")
    parser.add_argument("--label", action="append", help="only keep moves with this label (repeatable)")
    parser.add_argument("--speaker", choices=list(SPEAKERS), help="only keep moves by g (giver) or f (follower)")
    parser.add_argument("--json", action="store_true", help="print moves as JSON instead of a transcript")
    parser.add_argument("--out", type=Path, help="write the audio covering the selected moves to this wav file")
    parser.add_argument("--padding", type=float, default=0.0, help="seconds of audio to add on each side of the clip")
    parser.add_argument("--mono", action="store_true", help="downmix the clip to mono")
    parser.add_argument("--rate", type=int, help="resample the clip, e.g. 16000")
    args = parser.parse_args()
    args.dialogues += args.conversation

    if args.make_dirs or args.export:
        dialogues = resolve_dialogues(args.dialogues) if args.dialogues else list_dialogues()
        if not dialogues:
            sys.exit("no conversations matched")
        if args.make_dirs:
            make_clip_dirs(dialogues)
            print(f"created {len(dialogues)} x {len(LABELS)} folders under {CLIPS_DIR}")
        if args.export:
            labels = LABELS if args.export == "all" else [args.export]
            if not args.dialogues and not args.download:
                dialogues = [d for d in dialogues if audio_path(d).exists()]
            total = 0
            for label in labels:
                total += export_label(label, dialogues, speaker=args.speaker, download=args.download,
                                      context=args.context, save_audio=args.save_audio, save_text=args.save_text, padding=args.padding,
                                      mono=args.mono, rate=args.rate, overwrite=args.overwrite)
            print(f"done: {total} moves in {CLIPS_DIR}")
        return

    word_mode = args.word is not None or args.before or args.after
    if word_mode and not args.move:
        parser.error("--word/--before/--after need --move")
    if word_mode and args.context:
        parser.error("use either --context (whole moves) or --word/--before/--after (words), not both")
    if args.move and not args.dialogues:
        args.dialogues = [args.move.split(".")[0]]
    if len(args.dialogues) != 1:
        parser.error("give exactly one dialogue ID (or use --export / --make-dirs)")
    args.dialogue = args.dialogues[0]

    base = None
    auto_audio = False
    if args.move:
        move_id = args.move if args.move.startswith(args.dialogue + ".") else f"{args.dialogue}.{args.move}"
        all_moves = load_dialogue(args.dialogue)
        try:
            if word_mode:
                window, anchor_ids = word_window(all_moves, move_id, args.word, args.before, args.after)
            else:
                moves = with_context(all_moves, move_id, args.context)
        except (KeyError, IndexError, ValueError) as e:
            sys.exit(e.args[0])
        target = next(m for m in all_moves if m.id == move_id)
        if word_mode:
            suffix = (f".w{args.word}" if args.word is not None else "") \
                + (f".b{args.before}" if args.before else "") + (f".a{args.after}" if args.after else "")
        else:
            suffix = f".ctx{args.context}" if args.context else ""
        base = CLIPS_DIR / args.dialogue / target.label
        if suffix:
            base = base / "context"
        base = base / f"{move_id}{suffix}"
    else:
        move_id = None
        moves = select(load_dialogue(args.dialogue), args.start, args.end, args.label, args.speaker)
        if args.moves:
            lo, hi = args.moves
            moves = moves[lo:hi + 1]
        if args.limit:
            moves = moves[:args.limit]
        if not moves:
            sys.exit("no moves matched")
        base = CLIPS_DIR / args.dialogue
        if args.label and len(args.label) == 1:
            base = base / args.label[0]
        base = base / (args.dialogue + range_suffix(args))
        if not args.no_save:
            auto_audio = not (args.save_audio or args.out)
            args.save_audio = args.save_text = True

    if word_mode:
        transcript = format_word_window(window, anchor_ids)
        start, end = window[0][0].start, max(w.end for w, _ in window)
        records = [
            {**asdict(w), "speaker": m.speaker, "role": m.role, "move": m.id, "label": m.label, "anchor": w.id in anchor_ids}
            for w, m in window
        ]
    else:
        transcript = format_transcript(moves, target=move_id)
        start, end = min(m.start for m in moves), max(m.end for m in moves)
        records = [asdict(m) for m in moves]

    print(json.dumps(records, indent=2) if args.json else transcript)

    if args.save_text and base:
        txt_out = base.with_name(base.name + ".txt")
        txt_out.parent.mkdir(parents=True, exist_ok=True)
        txt_out.write_text(transcript + "\n")
        print(f"\nwrote {txt_out}", file=sys.stderr)

    wav_out = args.out or (base.with_name(base.name + ".wav") if args.save_audio and base else None)
    if wav_out:
        if not ensure_audio(args.dialogue, args.download):
            msg = f"missing audio: {audio_path(args.dialogue)} (use --download)"
            if auto_audio:
                print(f"skipped audio, {msg}", file=sys.stderr)
                return
            sys.exit(msg)
        wav_out.parent.mkdir(parents=True, exist_ok=True)
        wav_out.write_bytes(extract_clip(args.dialogue, start, end, padding=args.padding, mono=args.mono, rate=args.rate))
        print(f"wrote {wav_out} ({start:.2f}s-{end:.2f}s)", file=sys.stderr)


if __name__ == "__main__":
    main()
