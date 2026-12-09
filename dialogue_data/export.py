"""Examples with explicit targets, context, and audio provenance."""

import json
import re
from pathlib import Path
from urllib.parse import quote

from .selection import format_transcript, format_word_window, word_window

CONTEXT_DIRECTIONS = ("before", "after", "surrounding")
CONTEXT_WIDTHS = (1, 2, 3, 4, 5, 6, 7, 8)
ORIGINAL_VARIANT = "original"
# q4nc4.g.move.78: conversation, giver or follower, then the move number.
_HCRC_MOVE = re.compile(r"^(?P<conversation>q[1-8][en]c[1-8])\.(?P<speaker>[fg])\.move\.\d+$")


def shared_fields(move, tag, *, conversation_id=None, speaker_id=None,
                  true_label=None, variant_id=None):
    """Facts a teammate reads from the row.

    ``conversation_id`` and ``speaker_id`` are taken from the utterance when
    the caller has it. A Map Task move id such as ``q4nc4.g.move.78`` fills
    them in when a stored row does not. ``true_label`` is the dialogue-act
    tag. ``prediction_label`` stays null until a model writes one.
    ``variant_id`` is ``original`` for an unaltered clip.
    """
    parsed = _HCRC_MOVE.fullmatch(str(move)) if move else None
    if not conversation_id and parsed:
        conversation_id = parsed.group("conversation")
    if not speaker_id and parsed:
        speaker_id = parsed.group("speaker")
    if not true_label:
        true_label = tag or None
    if not variant_id:
        variant_id = ORIGINAL_VARIANT
    return {
        "conversation_id": conversation_id,
        "speaker_id": speaker_id,
        "true_label": true_label,
        "prediction_label": None,
        "variant_id": variant_id,
    }


def clip_facts(conversation, utterance, variant_id=ORIGINAL_VARIANT):
    """Shared fields for one utterance, taken from the conversation itself."""
    if not utterance.label:
        raise ValueError(f"{utterance.id} has no dialogue-act tag")
    return shared_fields(
        utterance.id,
        utterance.label,
        conversation_id=conversation.id,
        speaker_id=utterance.speaker,
        true_label=utterance.label,
        variant_id=variant_id,
    )

def signals_dir():
    """Directory of HCRC mix recordings, next to the corpus data in this repo."""
    from data_loader import SIGNALS_DIR
    return SIGNALS_DIR


def _repo_root():
    return Path(__file__).resolve().parents[1]


def source_audio_reference(path):
    """Portable source path for an example record.

    HCRC mix files are stored under ``hcrcmaptask.nxtformatv2-1/maptaskv2-1/Data/signals``.
    """
    if path is None:
        return None
    path = Path(path)
    if path.name.endswith(".mix.wav"):
        return (signals_dir() / path.name).relative_to(_repo_root()).as_posix()
    return str(path.resolve())


def resolve_source_audio(stored):
    """Turn a stored source path into a filesystem path.

    A mix path stored relative to the repository root is resolved from that root.
    """
    if not stored:
        return None
    path = Path(stored)
    if path.is_absolute():
        return path
    return _repo_root() / path

def sample_id(corpus, conversation_id, utterance_id):
    """Stable utterance key, ``corpus:conversation:utterance``.

    Split on the first two colons. Corpus and conversation IDs cannot contain
    a colon; the utterance ID is the remainder and may. This names the move.
    A clip uses ``clip_sample_id``, which adds the tag, direction, and width.
    """
    if any(part is None or str(part) == "" for part in (corpus, conversation_id, utterance_id)):
        raise ValueError("sample_id requires corpus, conversation, and utterance")
    if ":" in str(corpus) or ":" in str(conversation_id):
        raise ValueError("corpus and conversation IDs cannot contain ':'")
    return f"{corpus}:{conversation_id}:{utterance_id}"


def clip_sample_id(tag, move, direction, width):
    """Unique clip id, ``tag/move/direction/width``.

    ``move`` is the full move path, such as ``q1ec3.f.move.10``. ``direction``
    is ``target``, ``before``, ``after``, or ``surrounding``. ``width`` is 0
    for the target and 1 through 8 for a context window. The move is quoted so
    a slash inside it cannot collide with the separators. The raw move is also
    stored on the record as ``move``.
    """
    if direction not in {"target", *CONTEXT_DIRECTIONS}:
        raise ValueError("direction must be target, before, after, or surrounding")
    if isinstance(width, bool) or not isinstance(width, int):
        raise ValueError("width must be an integer")
    if direction == "target" and width != 0:
        raise ValueError("the target clip has width 0")
    if direction != "target" and width not in CONTEXT_WIDTHS:
        raise ValueError("a context clip has width 1 through 8")
    if tag is None or move is None or str(tag) == "" or str(move) == "":
        raise ValueError("clip id requires a tag and a move")
    return f"{quote(str(tag), safe='._-')}/{quote(str(move), safe='._-')}/{direction}/{width}"


def migrate_clip_ids(export_root):
    """Rewrite exported records to ``tag/move/direction/width`` and store ``move``.

    ``tag`` is the dialogue-act directory under ``export_root``. Direction comes
    from a ``before``, ``after``, or ``surrounding`` folder; otherwise the
    record is the target. Records that already use the new id are left in place.
    """
    export_root = Path(export_root)
    changed = 0
    for path in sorted(export_root.rglob("*")):
        if path.suffix == ".jsonl":
            changed += _migrate_jsonl(path, export_root)
        elif path.suffix == ".json":
            changed += _migrate_json(path, export_root)
    return changed


def _migrate_json(path, export_root):
    data = json.loads(path.read_text())
    direction = path.parent.name if path.parent.name in CONTEXT_DIRECTIONS else "target"
    if isinstance(data, list):
        rows = [_migrate_row(row, path, export_root, direction) for row in data]
        updated = rows != data
        payload = rows
    elif isinstance(data, dict) and "sample_id" in data:
        payload = _migrate_row(data, path, export_root, direction)
        updated = payload != data
    else:
        return 0
    if not updated:
        return 0
    path.write_text(json.dumps(payload, indent=2) + "\n")
    return 1


def _migrate_jsonl(path, export_root):
    lines = []
    updated = False
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        migrated = _migrate_row(row, path, export_root, "target")
        updated = updated or migrated != row
        lines.append(json.dumps(migrated))
    if not updated:
        return 0
    path.write_text("".join(line + "\n" for line in lines))
    return 1


def _migrate_row(row, path, export_root, direction):
    if not isinstance(row, dict) or "sample_id" not in row:
        return row
    tag = Path(path).resolve().relative_to(Path(export_root).resolve()).parts[0]
    width = row.get("context_words", 0)
    if row.get("move") and row["sample_id"] == clip_sample_id(tag, row["move"], direction, width):
        return row
    legacy = str(row["sample_id"]).split(":", 2)
    if len(legacy) < 3:
        raise ValueError(f"{path} has no corpus:conversation:utterance sample_id")
    move = legacy[2]
    migrated = dict(row)
    migrated["move"] = move
    migrated["sample_id"] = clip_sample_id(tag, move, direction, width)
    return migrated


def conversation_directory(output_dir, conversation_id):
    """Directory for one conversation's samples.

    HCRC dialogues go in
    ``conversations/<eye_contact|no_eye_contact>/<familiar|unfamiliar>/<id>``.
    The ``e``/``n`` letter is eye contact. Familiarity comes from the corpus
    index: in quads 1–4, conversations 3, 4, 7, and 8 are familiar, and quads
    5–8 flip that. Any other id stays at ``conversations/<id>``.
    """
    directory = Path(output_dir) / "conversations"
    group = _conversation_group(conversation_id)
    if group:
        directory = directory.joinpath(*group)
    return directory / safe_name(conversation_id)


def _conversation_group(conversation_id):
    from data_loader import load_conversation_index
    info = load_conversation_index().get(str(conversation_id))
    if info is None:
        return ()
    eye = "eye_contact" if info["eye_contact"] == "yes" else "no_eye_contact"
    familiar = "familiar" if info["familiar"] == "yes" else "unfamiliar"
    return (eye, familiar)


def safe_name(identifier):
    name = quote(str(identifier), safe="._-")
    if name in {"", ".", ".."}:
        return name.replace(".", "%2E") or "_"
    return name


def partner_overlap(conversation, target):
    """Return whether another speaker has a word inside the target interval.

    A word overlaps when it starts before the target end and ends after the
    target start. A word that only meets the boundary does not overlap.
    The check uses annotation times. It does not read the other audio channel.
    Return ``None`` when the target has no interval.
    """
    if target.start is None or target.end is None:
        return None
    for utterance in conversation.utterances:
        if utterance.speaker == target.speaker:
            continue
        for word in utterance.words:
            if word.start is None or word.end is None:
                continue
            if word.start < target.end and word.end > target.start:
                return True
    return False


def example_record(conversation, example):
    """The only sample record written to disk.

    ``audio`` is the cut clip, filled in when audio is saved. ``start`` and
    ``end`` are that clip's bounds. ``text`` is the target utterance.
    ``context_words`` is 0 for the target and 1..8 for a context window.
    ``sample_id`` is ``tag/move/direction/width``. ``move`` is the full move path.
    ``conversation_id``, ``speaker_id``, and ``true_label`` are copied from
    the utterance. ``prediction_label`` is null. ``variant_id`` is ``original``.
    ``partner_overlap`` is true when a partner word falls inside the target
    interval. It records conversational overlap, not bleed on the other channel.
    """
    if (example.corpus, example.conversation_id) != (conversation.corpus, conversation.id):
        raise ValueError("example belongs to a different conversation")
    target = next(utterance for utterance in conversation.utterances if utterance.id == example.target_id)
    facts = clip_facts(conversation, target)
    return {
        "sample_id": clip_sample_id(target.label, target.id, "target", 0),
        "move": target.id,
        **facts,
        "audio": None,
        "start": example.clip_start,
        "end": example.clip_end,
        "text": target.text,
        "context_words": 0,
        "partner_overlap": partner_overlap(conversation, target),
    }


def window_speakers(window):
    """Words each speaker says inside the window, in time order.

    Keys are the annotation speaker ids. HCRC uses ``g`` and ``f``.
    """
    spoken = {}
    for word, move in window:
        spoken.setdefault(move.speaker, []).append(word.text)
    return {speaker: " ".join(words) for speaker, words in spoken.items()}


def window_bounds(window):
    """Start of the earliest word and end of the latest word in ``window``."""
    words = [word for word, _move in window]
    if not words or any(word.start is None or word.end is None for word in words):
        return None, None
    return min(word.start for word in words), max(word.end for word in words)


def context_records(conversation, target_id):
    """Eight windows per side. ``text`` is the words in that window.

    ``start`` and ``end`` cover every word in that window. ``context_words`` is
    the requested width. ``speakers`` splits that same text by speaker. A
    conversation edge stops the text from growing further.
    """
    target = next(utterance for utterance in conversation.utterances if utterance.id == target_id)
    facts = clip_facts(conversation, target)
    variants = {}
    for direction in CONTEXT_DIRECTIONS:
        rows = []
        for width in CONTEXT_WIDTHS:
            before, after = {
                "before": (width, 0),
                "after": (0, width),
                "surrounding": (width, width),
            }[direction]
            window, _anchors = word_window(conversation.utterances, target_id, None, before, after)
            start, end = window_bounds(window)
            rows.append({
                "sample_id": clip_sample_id(target.label, target.id, direction, width),
                "move": target.id,
                **facts,
                "audio": None,
                "start": start,
                "end": end,
                "text": " ".join(word.text for word, _utterance in window),
                "context_words": width,
                "speakers": window_speakers(window),
            })
        variants[direction] = rows
    return variants


def example_transcript(conversation, example):
    by_id = {u.id: u for u in conversation.utterances}
    if example.selection["unit"] == "word":
        words = {w.id: (w, u) for u in conversation.utterances for w in u.words}
        return format_word_window([words[wid] for wid in example.word_ids], set(example.anchor_word_ids))
    selected = [by_id[uid] for uid in example.selection["selected_ids"]]
    if example.selection["audio_scope"] == "target":
        selected = [by_id[example.target_id]]
    return format_transcript(selected, target=example.target_id)


def load_report(path):
    """Read a select_short report and group its utterances by conversation.

    Uses the top-level ``utterances`` list. Each row must carry ``sample_id``,
    ``corpus``, ``conversation_id``, and ``utterance_id``, and the sample ID
    must be ``corpus:conversation:utterance``. Returns ``(corpus, grouped)``
    where ``grouped`` maps ``(corpus, conversation_id)`` to utterance IDs in
    report order.
    """
    report = json.loads(Path(path).read_text())
    rows = report.get("utterances") if isinstance(report, dict) else None
    if not isinstance(rows, list) or not rows:
        raise ValueError("report must contain a non-empty utterances list")
    grouped = {}
    seen = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("each report utterance needs sample_id, corpus, conversation_id, and utterance_id")
        try:
            corpus, conversation_id, utterance_id = (
                row["corpus"], row["conversation_id"], row["utterance_id"])
            reported = row["sample_id"]
        except KeyError:
            raise ValueError("each report utterance needs sample_id, corpus, conversation_id, and utterance_id") from None
        expected = sample_id(corpus, conversation_id, utterance_id)
        if reported != expected:
            raise ValueError(f"sample_id {reported!r} does not match {expected}")
        key = (corpus, conversation_id, utterance_id)
        if key in seen:
            continue
        seen.add(key)
        grouped.setdefault((corpus, conversation_id), []).append(utterance_id)
    corpora = {corpus for corpus, _ in grouped}
    if len(corpora) != 1:
        raise ValueError("report utterances must belong to one corpus")
    return next(iter(corpora)), grouped

