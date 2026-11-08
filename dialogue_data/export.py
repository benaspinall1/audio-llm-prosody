"""Examples with explicit targets, context, and audio provenance."""

import json
from dataclasses import asdict
from pathlib import Path
from urllib.parse import quote

from .audio import extract_audio
from .selection import format_transcript, format_word_window, select_examples

def sample_id(corpus, conversation_id, utterance_id):
    """Stable utterance key, ``corpus:conversation:utterance``.

    Split on the first two colons. Corpus and conversation IDs cannot contain
    a colon; the utterance ID is the remainder and may.
    """
    if any(part is None or str(part) == "" for part in (corpus, conversation_id, utterance_id)):
        raise ValueError("sample_id requires corpus, conversation, and utterance")
    if ":" in str(corpus) or ":" in str(conversation_id):
        raise ValueError("corpus and conversation IDs cannot contain ':'")
    return f"{corpus}:{conversation_id}:{utterance_id}"


def safe_name(identifier):
    name = quote(str(identifier), safe="._-")
    if name in {"", ".", ".."}:
        return name.replace(".", "%2E") or "_"
    return name


def example_record(conversation, example):
    if (example.corpus, example.conversation_id) != (conversation.corpus, conversation.id):
        raise ValueError("example belongs to a different conversation")
    by_id = {u.id: u for u in conversation.utterances}
    target = by_id[example.target_id]
    source = conversation.audio_sources.get(example.audio_source)
    label = target.mapped_label if example.selection["label_space"] == "mapped" else target.label
    return {
        "sample_id": sample_id(conversation.corpus, conversation.id, target.id),
        **asdict(example),
        # Retain familiar fields for existing manifest consumers.
        "id": target.id, "dialogue": conversation.id, "speaker": target.speaker, "role": target.role,
        "start": target.start, "end": target.end, "text": target.text,
        "label": label, "native_label": target.label, "label_set": conversation.label_set,
        "label_space": example.selection["label_space"],
        "label_descriptions": (conversation.metadata.get("mapped_label_descriptions", {})
                               if example.selection["label_space"] == "mapped"
                               else conversation.label_descriptions),
        "corpus_description": conversation.description, "speakers": conversation.speakers,
        "target": asdict(target), "context": [asdict(by_id[uid]) for uid in example.context_ids],
        "source_audio": str(source.path.resolve()) if source and source.path else None,
        "audio_available": bool(source and source.available),
        "source_timeline_offset": source.timeline_offset if source else None,
        "source_speaker_channels": dict(source.speaker_channels) if source else {},
    }


def example_transcript(conversation, example):
    by_id = {u.id: u for u in conversation.utterances}
    if example.selection["unit"] == "word":
        words = {w.id: (w, u) for u in conversation.utterances for w in u.words}
        return format_word_window([words[wid] for wid in example.word_ids], set(example.anchor_word_ids))
    selected = [by_id[uid] for uid in example.selection["selected_ids"]]
    if example.selection["audio_scope"] == "target":
        selected = [by_id[example.target_id]]
    return format_transcript(selected, target=example.target_id)


def write_example(conversation, example, base, save_audio=False, save_text=True,
                  padding=0.0, mono=False, rate=None, channel=None, overwrite=False):
    """Write a .json sidecar, optional transcript and WAV; return the manifest row.

    `base` is an output prefix, including any desired experiment/window identifier.
    Requesting unavailable or unaligned audio fails explicitly; metadata-only exports
    work without recordings. Existing files require explicit overwrite.
    """
    base = Path(base)
    paths = {ext: base.with_name(base.name + "." + ext)
             for ext in ["json"] + (["txt"] if save_text else []) + (["wav"] if save_audio else [])}
    for ext in {"wav", "txt"} - paths.keys():
        existing = base.with_name(base.name + "." + ext)
        if existing.exists():
            raise FileExistsError(f"{existing} would become stale; use a new output prefix or regenerate it")
    if not overwrite:
        for path in paths.values():
            if path.exists():
                raise FileExistsError(path)
    record = example_record(conversation, example)
    clip = None
    if save_audio:
        source = conversation.audio_sources.get(example.audio_source)
        if source is None:
            raise ValueError("audio requires one known source for the selected interval")
        clip = extract_audio(source, example.clip_start, example.clip_end,
                             padding=padding, mono=mono, rate=rate, channel=channel)
        record["audio"] = paths["wav"].name
        record["audio_extraction"] = {
            **clip.metadata(), "padding": padding, "mono": mono,
            "requested_rate": rate,
            "resampler": "linear" if rate and rate != clip.source_sample_rate else None,
        }
    transcript = example_transcript(conversation, example) if save_text else None
    if save_text:
        record["transcript"] = paths["txt"].name
    serialized = json.dumps(record, indent=2) + "\n"
    base.parent.mkdir(parents=True, exist_ok=True)
    if clip:
        paths["wav"].write_bytes(clip.data)
    if save_text:
        paths["txt"].write_text(transcript + "\n")
    paths["json"].write_text(serialized)
    return record


def export_conversation(conversation, output_dir, labels=None, before=0, after=0,
                        label_space="native", audio_scope="context", **write_options):
    """Export one conversation to <root>/<corpus>/<conversation>/<label>/.

    Use a distinct output root per experiment. No acquisition or model calls occur.
    """
    groups = {}
    examples = list(select_examples(conversation, labels, before, after, label_space, audio_scope))
    # Preflight all outputs before writing any of this conversation.
    planned = []
    for example in examples:
        label = example_record(conversation, example)["label"]
        directory = Path(output_dir) / safe_name(conversation.corpus) / safe_name(conversation.id) / safe_name(label)
        base = directory / safe_name(example.target_id)
        planned.append((example, directory, base))
        if not write_options.get("overwrite", False):
            for suffix in (".json", ".txt", ".wav"):
                path = base.with_name(base.name + suffix)
                if path.exists():
                    raise FileExistsError(path)
            if (directory / "manifest.jsonl").exists():
                raise FileExistsError(directory / "manifest.jsonl")
    for example, directory, base in planned:
        row = write_example(conversation, example, base, **write_options)
        groups.setdefault(directory, []).append(row)
    for directory, rows in groups.items():
        (directory / "manifest.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    return sum(map(len, groups.values()))
