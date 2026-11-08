"""Short utterances and deterministic conversation-level splits.

A short utterance has one to three lexical tokens. Its form is that whole
token sequence. The report keeps only the native dialogue-act tag passed in
``label``. The same functions serve any adapter that implements the corpus protocol.
"""

import random
from fractions import Fraction

from .adapters.base import CorpusAdapter
from .word_stats import tokens

DEFAULT_SEED = 576
DEFAULT_RATIOS = (0.8, 0.1, 0.1)
SPLIT_NAMES = ("train", "validation", "test")
TOKENIZATION = ("Unicode words with internal apostrophes/hyphens; "
                "no stemming or substring matches")


def lexical_tokens(utterance):
    """Return ``(tokens, source)`` for the whole utterance.

    Tokenize annotated words when they exist, otherwise the transcript. Use
    ``tokens`` from word_stats. Punctuation-only text yields an empty list.
    Do not invent timestamps. ``source`` is ``"annotated_words"`` or
    ``"transcript"``.
    """
    if utterance.words:
        found = [token for word in utterance.words for token in tokens(word.text)]
        return found, "annotated_words"
    return tokens(utterance.text), "transcript"


def assign_splits(conversation_ids, *, ratios=DEFAULT_RATIOS, seed=DEFAULT_SEED):
    """Assign each conversation to train, validation, or test.

    Deduplicate the IDs, sort them, and shuffle with ``random.Random(seed)``.
    Turn ``ratios`` into counts with ``_largest_remainder`` so the three counts
    sum to the population. Sort the IDs inside each split. Return a dict with
    keys ``train``, ``validation``, and ``test``.
    """
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    parts = _ratio_parts(ratios)
    ordered = sorted(set(conversation_ids))
    random.Random(seed).shuffle(ordered)
    counts = _largest_remainder(len(ordered), parts)
    splits = {}
    start = 0
    for name, count in zip(SPLIT_NAMES, counts):
        splits[name] = sorted(ordered[start:start + count])
        start += count
    return splits


def summarize_short(adapter: CorpusAdapter, conversation_ids=None, *, label,
                    max_tokens=3, exclude_labels=(), examples_per_label=3,
                    seed=DEFAULT_SEED):
    """Scan annotations and return a JSON-serializable inventory for one tag.

    ``label`` is the native dialogue-act tag to keep. Compare it to
    ``utterance.label`` with exact string equality. Do not choose a tag, and
    do not fall back to the most common one. Also drop labels listed in
    ``exclude_labels``. Keep remaining utterances that have 1 to ``max_tokens``
    lexical tokens, using ``lexical_tokens``. Group those rows with
    ``_form_rows``. Split only conversations that contain a kept utterance,
    using ``assign_splits`` and ``seed``.

    Record the requested tag on ``scope["label"]`` and
    ``definition["label"]``. Every returned utterance and form label is that
    same tag.
    """
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
        raise ValueError("max_tokens must be a positive integer")
    if isinstance(examples_per_label, bool) or not isinstance(examples_per_label, int) or examples_per_label < 0:
        raise ValueError("examples_per_label must be a nonnegative integer")
    available = list(dict.fromkeys(adapter.list_conversations()))
    selected = available if conversation_ids is None else list(dict.fromkeys(conversation_ids))
    unknown = set(selected) - set(available)
    if unknown:
        raise ValueError(f"unknown conversation IDs: {', '.join(sorted(unknown))}")

    excluded = set(exclude_labels)
    short_rows = []
    namespaces = set()
    descriptions = {}
    scanned_utterances = 0
    for conversation_id in selected:
        conversation = adapter.load_conversation(conversation_id)
        namespaces.add((conversation.corpus, conversation.label_set))
        if len(namespaces) > 1:
            raise ValueError("cannot pool different native label sets")
        for name, text in conversation.label_descriptions.items():
            descriptions.setdefault(name, text)
        for utterance in conversation.utterances:
            scanned_utterances += 1
            if utterance.label != label or utterance.label in excluded:
                continue
            lexical, source = lexical_tokens(utterance)
            if not 1 <= len(lexical) <= max_tokens:
                continue
            short_rows.append({
                "corpus": conversation.corpus,
                "conversation_id": conversation.id,
                "utterance_id": utterance.id,
                "speaker": utterance.speaker,
                "native_label": utterance.label,
                "text": utterance.text,
                "start": utterance.start,
                "end": utterance.end,
                "token_source": source,
                "tokens": lexical,
                "token_count": len(lexical),
                "form": " ".join(lexical),
            })

    forms = _form_rows(short_rows, descriptions, examples_per_label)
    kept_ids = list(dict.fromkeys(row["conversation_id"] for row in short_rows))
    split_groups = assign_splits(kept_ids, seed=seed)
    return {
        "schema_version": 1,
        "definition": {
            "label": label,
            "max_tokens": max_tokens,
            "min_tokens": 1,
            "tokenization": TOKENIZATION,
        },
        "scope": {
            "label": label,
            "conversations_scanned": len(selected),
            "utterances_scanned": scanned_utterances,
            "excluded_labels": sorted(excluded),
            "corpora_and_label_sets": [
                {"corpus": corpus, "label_set": label_set}
                for corpus, label_set in sorted(namespaces)
            ],
        },
        "utterance_count": len(short_rows),
        "conversation_count": len(kept_ids),
        "form_count": len(forms),
        "multi_label_form_count": sum(form["multi_label"] for form in forms),
        "forms": forms,
        "utterances": short_rows,
        "splits": {
            "seed": seed,
            "ratios": dict(zip(SPLIT_NAMES, DEFAULT_RATIOS)),
            "population": "conversations with at least one short utterance",
            **split_groups,
        },
    }


def _ratio_parts(ratios):
    """Return three ``Fraction`` shares that sum to 1, or raise ``ValueError``."""
    try:
        sequence = tuple(ratios)
    except TypeError:
        raise ValueError("ratios must be three shares that sum to 1") from None
    if len(sequence) != 3:
        raise ValueError("ratios must be three shares that sum to 1")
    parts = []
    for ratio in sequence:
        if isinstance(ratio, bool) or not isinstance(ratio, (int, float, Fraction)):
            raise ValueError("ratios must be three shares that sum to 1")
        part = Fraction(ratio).limit_denominator()
        if part < 0:
            raise ValueError("ratios must be three shares that sum to 1")
        parts.append(part)
    if sum(parts) != 1:
        raise ValueError("ratios must be three shares that sum to 1")
    return tuple(parts)


def _largest_remainder(n, parts):
    """Split ``n`` items by ``parts`` using the largest-remainder method.

    Floor each share, then give leftover items to the largest fractional
    parts. Ties prefer the earlier split: train, then validation, then test.
    """
    quotas = [n * part for part in parts]
    counts = [int(quota) for quota in quotas]
    leftover = n - sum(counts)
    fractional = [quota - count for quota, count in zip(quotas, counts)]
    order = sorted(range(len(parts)), key=lambda index: (-fractional[index], index))
    for index in order[:leftover]:
        counts[index] += 1
    return counts


def _form_rows(short_rows, descriptions, examples_per_label):
    """Group short utterances that share a full lexical form.

    The group key is ``row["form"]``, the space-joined token sequence of the
    whole utterance. Utterances with the same key belong to one form. Under
    that form, collect each distinct ``native_label``. Set ``multi_label``
    when more than one native label is present. Keep up to
    ``examples_per_label`` examples per label, in scan order. Sort forms with
    multi-label forms first, then by utterance count, then by the form string.
    """
    grouped = {}
    for row in short_rows:
        form = grouped.setdefault(row["form"], {
            "form": row["form"],
            "token_count": row["token_count"],
            "utterance_count": 0,
            "conversation_ids": set(),
            "labels": {},
        })
        form["utterance_count"] += 1
        form["conversation_ids"].add(row["conversation_id"])
        bucket = form["labels"].setdefault(row["native_label"], {
            "label": row["native_label"],
            "description": descriptions.get(row["native_label"], ""),
            "utterance_count": 0,
            "examples": [],
        })
        bucket["utterance_count"] += 1
        if len(bucket["examples"]) < examples_per_label:
            bucket["examples"].append(row)
    forms = []
    for form in grouped.values():
        form["conversation_ids"] = sorted(form["conversation_ids"])
        form["conversation_count"] = len(form["conversation_ids"])
        form["labels"] = list(form["labels"].values())
        form["multi_label"] = len(form["labels"]) > 1
        forms.append(form)
    forms.sort(key=lambda row: (not row["multi_label"], -row["utterance_count"], row["form"]))
    return forms
