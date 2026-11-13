#!/usr/bin/env python3
"""Pick how many words of context a target word needs for its dialogue move to be identifiable, using TypeSafe Jev.

For a target word in a move, build word windows with maptask_align.word_window at every length 0..N, extending
either before the word (B00..BNN, B00 = the word alone) or after it (A01..ANN). All windows go to Jev in one
request together with the move's correct label, and Jev is asked:

  best_window     Choice  which is the shortest window from which the correct label can be identified?
  enough_<id>     Noul    (one per window) given only this window, would a listener pick the correct label?

Jev's Choice is the selected window. The Nouls are kept alongside it, and `shortest_sufficient()` gives the
code-side alternative: the shortest window per direction whose Noul reaches SUFFICIENT_MIN.

Library use:
    from hcrc.maptask_align import load_dialogue
    from scripts.context_select import select_window

    moves = load_dialogue("q1ec1")
    sel = select_window(moves, "q1ec1.g.move.24", word=1, max_len=8)
    print(sel.report())
    sel.best.before, sel.best.after     # the window Jev chose, as word_window arguments

CLI examples:
    python -m scripts.context_select --move q1ec1.g.move.24 --word 1
    python -m scripts.context_select --move q1ec1.g.move.24 --word 1 --max-len 12 --json
    python -m scripts.context_select --move q1ec1.g.move.24 --word 1 --mono --rate 16000
        # -> clips/q1ec1/instruct/context/q1ec1.g.move.24.w1.jev.b<N>.a<M>.{wav,txt,json}
        #    (the .wav/.txt pair can be passed straight to python -m scripts.test_audio; the .json holds the best window
        #    and the top 3 windows before and after the word)

Needs TYPESAFE_API_KEY (read from the environment or qwen2-eval/.env).
"""

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv
from typesafe_sdk import Choice, Noul, NoulCriteria, TypeSafeClient, TypeSafeError

from dialogue_data.adapters.hcrc import DATA_DIR, DESCRIPTION, HCRCAdapter, LABELS_FILE
from data_writer import write_example
from dialogue_data.export import safe_name
from dialogue_data.labels import load_label_descriptions
from dialogue_data.models import Conversation
from dialogue_data.selection import format_word_window, word_example, word_window

ROOT = Path(__file__).resolve().parents[1]
CLIPS_DIR = ROOT / "clips"
LABELS = load_label_descriptions(LABELS_FILE, excluded={"uncodable"})
SUFFICIENT_MIN = 0.5  # shortest_sufficient(): a window counts as enough once its Noul reaches this


@dataclass
class Window:
    wid: str
    before: int
    after: int
    text: str
    words: list  # (Word, Move) pairs from word_window
    anchor_ids: set
    sufficient: float = 0.0
    choice: float = 0.0

    @property
    def length(self):
        return self.before + self.after

    @property
    def direction(self):
        return "after" if self.after else "before"


@dataclass
class WindowSelection:
    all_moves: list
    target: object
    word: int
    label: str
    windows: list
    best: Window
    model: str = ""
    confidence: float | None = None
    usage: dict = field(default_factory=dict)
    provenance: dict = field(default_factory=dict)
    label_descriptions: dict = field(default_factory=dict)
    description: str = ""

    @property
    def target_word(self):
        return self.target.words[self.word].text

    def shortest_sufficient(self, threshold=SUFFICIENT_MIN):
        """Shortest window per direction whose sufficiency Noul reaches `threshold` (None if none do)."""
        out = {}
        for direction in ("before", "after"):
            hits = [w for w in self.windows if w.sufficient >= threshold and (w.length == 0 or w.direction == direction)]
            out[direction] = min(hits, key=lambda w: w.length, default=None)
        return out

    def report(self):
        conf = f", confidence {self.confidence:.2f}" if self.confidence is not None else ""
        lines = [f"target {self.target.id} word {self.word} ({self.target_word!r}), correct label {self.label!r}",
                 f"Jev picks {self.best.wid} (before={self.best.before}, after={self.best.after}{conf})", "",
                 f"{'':<3}{'id':<5}{'pick':>6}{'enough':>8}  window"]
        for w in self.windows:
            mark = ">>" if w is self.best else ""
            lines.append(f"{mark:<3}{w.wid:<5}{w.choice:>6.2f}{w.sufficient:>8.2f}  {w.text.replace(chr(10), ' / ')}")
        short = self.shortest_sufficient()
        lines.append("")
        lines.append("shortest window with enough >= %.2f: " % SUFFICIENT_MIN
                     + ", ".join(f"{d} -> {w.wid if w else 'none'}" for d, w in short.items()))
        return "\n".join(lines)

    def to_json(self):
        short = self.shortest_sufficient()
        return {
            "target": self.target.id, "word": self.word, "target_word": self.target_word, "label": self.label,
            "model": self.model, "usage": self.usage,
            "provenance": self.provenance,
            "label_descriptions": self.label_descriptions,
            "corpus_description": self.description,
            "best": {"id": self.best.wid, "before": self.best.before, "after": self.best.after,
                     "confidence": self.confidence},
            "shortest_sufficient": {d: w.wid if w else None for d, w in short.items()},
            "windows": [{"id": w.wid, "before": w.before, "after": w.after, "text": w.text,
                         "choice": w.choice, "sufficient": w.sufficient} for w in self.windows],
        }

    def summary_json(self, top=3):
        """Jev's best window plus the `top` highest-ranked windows in each direction (by Choice probability)."""
        def entry(w):
            return {"id": w.wid, "before": w.before, "after": w.after, "text": w.text,
                    "choice": w.choice, "sufficient": w.sufficient}

        def ranked(direction):
            hits = [w for w in self.windows if w.direction == direction]
            return [entry(w) for w in sorted(hits, key=lambda w: (-w.choice, -w.sufficient))[:top]]

        return {"best": entry(self.best), "top_before": ranked("before"), "top_after": ranked("after")}


def build_windows(moves, move_id, word, max_len):
    """Windows of 0..max_len words before the target word, then 1..max_len after it. Lengths that would run past
    the start/end of the conversation are skipped, since they repeat the previous window."""
    if max_len < 0:
        raise ValueError("max_len must be nonnegative")
    windows = []
    for direction in ("before", "after"):
        seen = None
        for n in range(0 if direction == "before" else 1, max_len + 1):
            before, after = (n, 0) if direction == "before" else (0, n)
            win, anchor_ids = word_window(moves, move_id, word, before, after)
            if len(win) == seen:
                break
            seen = len(win)
            windows.append(Window(f"{direction[0].upper()}{n:02d}", before, after,
                                  format_word_window(win, anchor_ids, with_labels=False, with_times=False),
                                  win, anchor_ids))
    return windows


def build_state(target, word, label, windows, label_descriptions=None, description=None):
    labels = LABELS if label_descriptions is None else label_descriptions
    return {
        "setting": DESCRIPTION if description is None else description,
        "move_types": labels,
        "target": {
            "word": target.words[word].text,
            "speaker": target.role,
            "correct_label": label,
            "correct_label_meaning": labels.get(label, ""),
        },
        "windows_note": ("Each window is a stretch of the conversation around the target word, which is marked "
                         "with *asterisks* and sits on the line starting with '>>'. B<n> windows add n words "
                         "before the target word, A<n> windows add n words after it; B00 is the word alone."),
        "windows": {w.wid: w.text for w in windows},
    }


def build_questions(label, windows):
    move = f"a '{label}' move"
    questions = {
        "best_window": Choice(
            instructions=(f"Which is the shortest window from which a listener could correctly tell that the "
                          f"utterance containing the marked word is {move}?"),
            criteria={w.wid: f"{w.before} words before, {w.after} words after" for w in windows},
        ),
    }
    for w in windows:
        questions[f"enough_{w.wid}"] = Noul(
            instructions=(f"Given only window {w.wid}, would a listener correctly identify the utterance "
                          f"containing the marked word as {move}?"),
            criteria=NoulCriteria(
                true=f"Window {w.wid} contains enough of the conversation to point to '{label}' over other move types",
                false=f"From window {w.wid} alone the move type is ambiguous or points to a different type",
            ),
        )
    return questions


def select_window(moves, move_id, word, max_len=8, client=None, model=None, *,
                  label_descriptions=None, description=None, label_space="native"):
    """Select context from a Conversation, or a legacy HCRC move list.

    This strategy uses the gold label and text, not audio. Record that distinction
    when comparing it with fixed context policies in an evaluation.
    """
    if label_space not in {"native", "mapped"}:
        raise ValueError("label_space must be native or mapped")
    if isinstance(moves, Conversation):
        conversation = moves
        if label_space == "mapped" and "label_mapping" not in conversation.metadata:
            raise ValueError("mapped selection requires an explicit label mapping")
        if label_descriptions is None:
            label_descriptions = (conversation.metadata.get("mapped_label_descriptions", {})
                                  if label_space == "mapped" else conversation.label_descriptions)
        if description is None:
            description = conversation.description
        moves = conversation.utterances
    target = next((m for m in moves if m.id == move_id), None)
    if target is None:
        raise KeyError(f"no move with id {move_id!r}")
    if not -len(target.words) <= word < len(target.words):
        raise IndexError(f"move {move_id} has {len(target.words)} words (indexes 0-{len(target.words) - 1})")
    word %= len(target.words)
    windows = build_windows(moves, move_id, word, max_len)
    label = target.label if label_space == "native" else target.mapped_label
    labels = LABELS if label_descriptions is None else label_descriptions
    if label not in labels:
        raise ValueError(f"target label {label!r} has no active label description")

    if client is None:
        load_dotenv(ROOT / ".env")
        client = TypeSafeClient(timeout=120.0)
    resp = client.system_one(
        state=build_state(target, word, label, windows, labels, description),
        questions=build_questions(label, windows),
        model=model,
    )
    choice = resp.answers["best_window"]
    for w in windows:
        w.choice = choice.probabilities.get(w.wid, 0.0)
        w.sufficient = resp.answers[f"enough_{w.wid}"].noul
    best = next(w for w in windows if w.wid == choice.choice)

    return WindowSelection(
        moves, target, word, label, windows, best,
        model=resp.model, confidence=getattr(choice, "confidence", None),
        usage={"input_tokens": resp.usage.input_tokens, "output_tokens": resp.usage.output_tokens},
        provenance={"strategy": "jev-text-gold-label", "uses_gold_label": True,
                    "label_space": label_space, "max_len": max_len,
                    "sufficient_min": SUFFICIENT_MIN},
        label_descriptions=dict(labels), description=DESCRIPTION if description is None else description,
    )


def save_selection(conversation, selection, base, **write_options):
    best = selection.best
    example = word_example(conversation, selection.target.id, selection.word, best.before, best.after)
    example.selection["label_space"] = selection.provenance.get("label_space", "native")
    example.provenance.update(selection.provenance)
    example.provenance.update({"model": selection.model, "usage": selection.usage})
    record = write_example(conversation, example, base, **write_options)
    if selection.label_descriptions:
        record["label_descriptions"] = selection.label_descriptions
        record["corpus_description"] = selection.description
    record.update(selection.summary_json())
    record["context_selection"] = selection.to_json()
    base = Path(base)
    base.with_name(base.name + ".json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--move", required=True, metavar="MOVE_ID", help="target move, e.g. q1ec1.g.move.24")
    parser.add_argument("--word", type=int, required=True, metavar="I",
                        help="target word index within the move (0 = first, -1 = last)")
    parser.add_argument("--max-len", type=int, default=8, metavar="N",
                        help="try windows of 0..N words before and 1..N words after the word")
    parser.add_argument("--model", help="TypeSafe model (default: TYPESAFE_DEFAULT_MODEL or jev-latest)")
    parser.add_argument("--conversation", help="explicit conversation ID (legacy HCRC IDs can infer it)")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--json", action="store_true", help="print the scores as JSON")
    parser.add_argument("--no-save", dest="save", action="store_false",
                        help="don't write Jev's chosen window to clips/<dialogue>/<label>/context/"
                             "<move>.w<I>.jev.b<N>.a<M>.{wav,txt,json}")
    parser.add_argument("--download", action="store_true", help="download missing dialogue audio for the .wav")
    parser.add_argument("--padding", type=float, default=0.0)
    parser.add_argument("--mono", action="store_true")
    parser.add_argument("--rate", type=int)
    args = parser.parse_args()

    dialogue = args.conversation or args.move.split(".")[0]
    adapter = HCRCAdapter(args.data_dir)
    conversation = adapter.load_conversation(dialogue)
    try:
        sel = select_window(conversation, args.move, args.word, args.max_len,
                            model=args.model, label_descriptions=LABELS)
    except (KeyError, IndexError, ValueError, TypeSafeError) as e:
        sys.exit(e.args[0])

    print(json.dumps(sel.to_json(), indent=2) if args.json else sel.report())

    if args.save:
        best = sel.best
        base = (CLIPS_DIR / safe_name(dialogue) / safe_name(sel.label) / "context"
                / f"{safe_name(sel.target.id)}.w{sel.word}.jev.b{best.before}.a{best.after}")
        exts = ["txt", "json"]
        has_audio = adapter.ensure_audio(dialogue, args.download)
        if has_audio:
            exts.insert(0, "wav")
        else:
            print(f"missing audio: {adapter.audio_source(dialogue).path} (use --download); skipping .wav", file=sys.stderr)
        save_selection(conversation, sel, base, save_audio=has_audio, padding=args.padding,
                       mono=args.mono, rate=args.rate, overwrite=True)
        print(f"\nwrote {base}.{{{','.join(exts)}}}", file=sys.stderr)


if __name__ == "__main__":
    main()
