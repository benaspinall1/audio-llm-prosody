"""Word occurrences grouped by the dialogue-act label of the containing utterance."""

import re
import unicodedata
from collections import Counter

from .adapters.base import CorpusAdapter

TOKEN_RE = re.compile(r"[^\W_]+(?:['-][^\W_]+)*", re.UNICODE)


def tokens(text, case_sensitive=False):
    """Unicode words, preserving internal apostrophes and hyphens; no stemming."""
    text = unicodedata.normalize("NFKC", text).replace("’", "'")
    if not case_sensitive:
        text = text.casefold()
    return TOKEN_RE.findall(text)


def analyze_word(adapter: CorpusAdapter, word, conversation_ids=None, *, case_sensitive=False,
                 label_space="native", mapping=None, exclude_labels=(), examples_per_label=3):
    """Scan annotations once, without audio or models. Return a JSON-serializable report.

    Each lexical token is an occurrence. An utterance and conversation each count
    once per label even when they contain repeated matches. Adapter words take
    precedence over transcript tokenization; untimed text is a supported fallback.
    """
    query = tokens(word, case_sensitive)
    if len(query) != 1:
        raise ValueError("enter exactly one word (internal apostrophes and hyphens are supported)")
    if label_space not in {"native", "mapped"}:
        raise ValueError("label_space must be native or mapped")
    if label_space == "mapped" and mapping is None:
        raise ValueError("mapped labels require an explicit label mapping")
    if examples_per_label < 0:
        raise ValueError("examples_per_label must be nonnegative")
    normalized = query[0]
    available = list(dict.fromkeys(adapter.list_conversations()))
    selected = available if conversation_ids is None else list(dict.fromkeys(conversation_ids))
    unknown = set(selected) - set(available)
    if unknown:
        raise ValueError(f"unknown conversation IDs: {', '.join(sorted(unknown))}")

    excluded = set(exclude_labels)
    label_stats = {}
    conversations = []
    namespaces = set()
    scanned_utterances = 0
    token_sources = Counter()
    for conversation_id in selected:
        conversation = adapter.load_conversation(conversation_id)
        namespaces.add((conversation.corpus, conversation.label_set))
        if len(namespaces) > 1 and label_space == "native":
            raise ValueError("cannot pool different native label sets; use an explicit shared mapping")
        if mapping is not None:
            conversation = mapping.apply(conversation)
        descriptions = (conversation.metadata.get("mapped_label_descriptions", {})
                        if label_space == "mapped" else conversation.label_descriptions)
        counts = Counter()
        utterance_counts = Counter()
        for utterance in conversation.utterances:
            scanned_utterances += 1
            label = utterance.label if label_space == "native" else utterance.mapped_label
            if label is None or label in excluded:
                continue
            source = "annotated_words" if utterance.words else "transcript"
            token_sources[source] += 1
            matches = []
            if utterance.words:
                for annotation in utterance.words:
                    for token in tokens(annotation.text, case_sensitive):
                        if token == normalized:
                            matches.append({"word_id": annotation.id, "text": annotation.text,
                                            "start": annotation.start, "end": annotation.end})
            else:
                matches = [{"word_id": None, "text": token, "start": None, "end": None}
                           for token in tokens(utterance.text, case_sensitive) if token == normalized]
            if not matches:
                continue
            counts[label] += len(matches)
            utterance_counts[label] += 1
            stats = label_stats.setdefault(label, {
                "label": label, "description": descriptions.get(label, ""),
                "occurrence_count": 0, "utterance_count": 0,
                "conversation_ids": [], "examples": [],
            })
            stats["occurrence_count"] += len(matches)
            stats["utterance_count"] += 1
            if len(stats["examples"]) < examples_per_label:
                stats["examples"].append({
                    "corpus": conversation.corpus, "conversation_id": conversation.id,
                    "utterance_id": utterance.id, "speaker": utterance.speaker,
                    "native_label": utterance.label, "label": label, "text": utterance.text,
                    "start": utterance.start, "end": utterance.end,
                    "token_source": source, "matches": matches,
                })
        if counts:
            conversations.append({
                "corpus": conversation.corpus, "conversation_id": conversation.id,
                "occurrence_count": sum(counts.values()), "utterance_count": sum(utterance_counts.values()),
                "label_count": len(counts), "labels": dict(sorted(counts.items())),
                "utterances_by_label": dict(sorted(utterance_counts.items())),
            })
            for label in counts:
                label_stats[label]["conversation_ids"].append(conversation.id)

    labels = sorted(label_stats.values(), key=lambda row: (-row["occurrence_count"], row["label"]))
    occurrences = sum(row["occurrence_count"] for row in labels)
    for row in labels:
        row["conversation_ids"].sort()
        row["conversation_count"] = len(row["conversation_ids"])
        row["occurrence_fraction"] = row["occurrence_count"] / occurrences
    return {
        "schema_version": 1, "query": word, "normalized_word": normalized,
        "matching": {"case_sensitive": case_sensitive, "normalization": "NFKC; curly apostrophe to ASCII",
                     "tokenization": "Unicode words with internal apostrophes/hyphens; no stemming or substring matches"},
        "scope": {"conversations_scanned": len(selected), "utterances_scanned": scanned_utterances,
                  "corpora_and_label_sets": [{"corpus": corpus, "label_set": label_set}
                                            for corpus, label_set in sorted(namespaces)],
                  "label_space": label_space, "excluded_labels": sorted(excluded),
                  "token_source_utterance_counts": dict(token_sources),
                  "label_mapping": ({"name": mapping.name, "version": mapping.version,
                                     "labels": mapping.labels, "unknown": mapping.unknown}
                                    if mapping is not None else None)},
        "occurrence_count": occurrences,
        "utterance_count": sum(row["utterance_count"] for row in labels),
        "conversation_count": len(conversations), "label_count": len(labels),
        "multi_label_candidate": len(labels) > 1,
        "labels": labels,
        "conversations": sorted(conversations, key=lambda row: (row["corpus"], row["conversation_id"])),
        "interpretation": ("Labels belong to containing utterances, not individual words. Multiple labels "
                           "identify candidates for contextual review, not proof of pragmatic ambiguity. "
                           "Common words can occur under many labels. Conversation counts across labels overlap."),
    }
