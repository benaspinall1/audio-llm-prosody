"""Deterministic selection and formatting, independent of corpus parsing."""

from .models import Example


def select(moves, start=None, end=None, labels=None, speaker=None, label_space="native"):
    """Filter moves fully contained in [start, end], optionally by label(s) and speaker."""
    if label_space not in {"native", "mapped"}:
        raise ValueError("label_space must be native or mapped")
    out = []
    for m in moves:
        label = m.label if label_space == "native" else m.mapped_label
        if label_space == "mapped" and label is None:
            continue
        if (start is not None or end is not None) and (m.start is None or m.end is None):
            raise ValueError("time filtering requires utterance alignment")
        if start is not None and m.start < start:
            continue
        if end is not None and m.end > end:
            continue
        if labels and label not in labels:
            continue
        if speaker and m.speaker != speaker:
            continue
        out.append(m)
    return out


def with_context(moves, move_id, context):
    """The move `move_id` preceded by up to `context` earlier moves (both speakers, time order)."""
    if context < 0:
        raise ValueError("context must be nonnegative")
    for i, m in enumerate(moves):
        if m.id == move_id:
            return moves[max(0, i - context):i + 1]
    raise KeyError(f"no move with id {move_id!r}")


def word_window(moves, move_id, word=None, before=0, after=0):
    """Words around a move, taken from the whole conversation (both speakers, time order).

    The anchor is word index `word` of the move (negative counts from the end), or the whole move if
    None; `before` / `after` words are added around it and may cross into other moves and speakers.
    Returns (window, anchor_ids) where window is a list of (Word, Move) pairs.
    """
    if before < 0 or after < 0:
        raise ValueError("word counts must be nonnegative")
    target = next((m for m in moves if m.id == move_id), None)
    if target is None:
        raise KeyError(f"no move with id {move_id!r}")
    if not target.words:
        raise ValueError(f"move {move_id} has no words")
    if word is None:
        anchor = target.words
    elif -len(target.words) <= word < len(target.words):
        anchor = [target.words[word]]
    else:
        raise IndexError(f"move {move_id} has {len(target.words)} words (indexes 0-{len(target.words) - 1})")

    stream = [(w, m) for m in moves for w in m.words]
    timed = [w.start is not None and w.end is not None for w, _ in stream]
    if all(timed):
        stream.sort(key=lambda p: (p[0].start, p[0].end))
    elif any(timed):
        raise ValueError("word windows require complete timing or fully untimed words")
    ids = [w.id for w, _ in stream]
    lo, hi = ids.index(anchor[0].id), ids.index(anchor[-1].id)
    return stream[max(0, lo - before):hi + after + 1], {w.id for w in anchor}


def format_word_window(window, anchor_ids, with_labels=True, with_times=True):
    """One line per run of words from the same move; lines holding anchor words are marked '>>',
    and a single anchor word is wrapped in *asterisks*."""
    groups = []
    for w, m in window:
        if groups and groups[-1][0] is m:
            groups[-1][1].append(w)
        else:
            groups.append((m, [w]))
    star = len(anchor_ids) == 1
    lines = []
    for m, words in groups:
        marker = ">> " if any(w.id in anchor_ids for w in words) else "   "
        timed = with_times and words[0].start is not None and words[-1].end is not None
        prefix = f"[{words[0].start:7.2f}-{words[-1].end:7.2f}] " if timed else ""
        label = f" ({m.label})" if with_labels else ""
        text = " ".join(f"*{w.text}*" if star and w.id in anchor_ids else w.text for w in words)
        lines.append(f"{marker}{prefix}{m.role}{label}: {text}")
    return "\n".join(lines)


def format_transcript(moves, with_labels=True, with_times=True, target=None):
    """One line per move; if `target` is a move id, that line is marked with '>>'."""
    lines = []
    for m in moves:
        marker = (">> " if m.id == target else "   ") if target else ""
        timed = with_times and m.start is not None and m.end is not None
        prefix = f"[{m.start:7.2f}-{m.end:7.2f}] " if timed else ""
        label = f" ({m.label})" if with_labels else ""
        lines.append(f"{marker}{prefix}{m.role}{label}: {m.text}")
    return "\n".join(lines)


def _bounds(items):
    if not items or any(item.start is None or item.end is None for item in items):
        return None, None
    return min(item.start for item in items), max(item.end for item in items)


def _source(utterances):
    sources = {utterance.audio_source for utterance in utterances}
    return next(iter(sources)) if len(sources) == 1 else None


def select_examples(conversation, labels=None, before=0, after=0,
                    label_space="native", audio_scope="context", speaker=None):
    """Yield targets with surrounding annotated units, retaining all context labels.

    Context follows the adapter's declared sequence. Earlier units may overlap the
    target in time. Audio is a continuous interval and can include additional speech.
    """
    if before < 0 or after < 0:
        raise ValueError("context counts must be nonnegative")
    if audio_scope not in {"target", "context"}:
        raise ValueError("audio_scope must be target or context")
    if label_space == "mapped" and "label_mapping" not in conversation.metadata:
        raise ValueError("apply an explicit label mapping before selecting mapped labels")
    targets = {u.id for u in select(conversation.utterances, labels=labels,
                                   speaker=speaker, label_space=label_space)}
    for index, target in enumerate(conversation.utterances):
        if target.id not in targets:
            continue
        selected = conversation.utterances[max(0, index - before):index + after + 1]
        audible = selected if audio_scope == "context" else [target]
        start, end = _bounds(audible)
        yield Example(
            conversation.corpus, conversation.id, target.id,
            [u.id for u in selected if u.id != target.id],
            {"unit": "utterance", "before": before, "after": after,
             "label_space": label_space, "audio_scope": audio_scope,
             "selected_ids": [u.id for u in selected]},
            target.start, target.end, start, end, _source(audible),
            provenance={"label_mapping": conversation.metadata.get("label_mapping")},
        )


def word_example(conversation, move_id, word=None, before=0, after=0):
    """Describe a word window without requiring audio or making model calls."""
    window, anchors = word_window(conversation.utterances, move_id, word, before, after)
    target = next(u for u in conversation.utterances if u.id == move_id)
    utterances = list({u.id: u for _, u in window}.values())
    start, end = _bounds([w for w, _ in window])
    anchor_positions = [i for i, (w, _) in enumerate(window) if w.id in anchors]
    return Example(
        conversation.corpus, conversation.id, target.id,
        [u.id for u in utterances if u.id != target.id],
        {"unit": "word", "before": before, "after": after, "audio_scope": "context",
         "label_space": "native", "word_index": word % len(target.words) if word is not None else None,
         "anchor_positions": anchor_positions, "selected_ids": [u.id for u in utterances]},
        target.start, target.end, start, end, _source(utterances),
        word_ids=[w.id for w, _ in window],
        anchor_word_ids=[w.id for w, _ in window if w.id in anchors],
        target_word=target.words[word].text if word is not None else None,
        provenance={"label_mapping": conversation.metadata.get("label_mapping")},
    )
