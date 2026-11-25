"""Write clips, variants, and split lists. Reading stays in ``data_loader``."""

import json
from pathlib import Path

from dialogue_data.audio import extract_audio
from dialogue_data.export import (
    CONTEXT_DIRECTIONS, CONTEXT_WIDTHS, ORIGINAL_VARIANT, context_records, conversation_directory,
    example_record, example_transcript, shared_fields,
)
from dialogue_data.selection import select_examples
from dialogue_data.word_stats import tokens
from data_loader import (
    EXPORT_ROOT, _SPLIT_FILES, _clip_record, _is_sample_id,
    _locate_sample, _sample_dir, _variant_name,
)


def write_variant(sample, audio, variant_id, overwrite=False):
    """Save altered audio beside the original clip and register the variant.

    ``sample`` is a target sample id or the instance folder ``load_sample``
    accepts. ``audio`` is the wav the teammate produced. ``variant_id`` names
    the alteration, such as ``pitch_flat_v1``. ``original`` stays the unaltered
    clip and is rejected here. The wav and its clip record go in
    ``variants/`` under the instance. ``variants.json`` in that instance lists
    each variant next to the original. The returned record is the clip row
    with ``variant_id`` set and ``audio`` pointing at the new wav.
    """
    name = _variant_name(variant_id)
    source = Path(audio)
    if not source.is_file():
        raise FileNotFoundError(source)
    directory, row = _locate_sample(sample)
    if _is_sample_id(sample) and row.get("sample_id") != str(sample):
        raise ValueError("write_variant saves a new clip for the target sample")
    sample_dir = _sample_dir(directory, row)
    record = _clip_record(directory, row)
    folder = sample_dir / "variants"
    folder.mkdir(parents=True, exist_ok=True)
    wav_path = folder / f"{name}.wav"
    json_path = folder / f"{name}.json"
    if not overwrite and (wav_path.exists() or json_path.exists()):
        raise FileExistsError(wav_path)
    stored = dict(record)
    stored["variant_id"] = name
    stored["prediction_label"] = None
    stored["audio"] = wav_path.name
    wav_path.write_bytes(source.read_bytes())
    json_path.write_text(json.dumps(stored, indent=2) + "\n")
    _register_variant(sample_dir, stored["sample_id"], name, f"variants/{name}.wav")
    return _clip_record(folder, stored)


def _register_variant(sample_dir, sample_id, variant_id, audio):
    """List ``variant_id`` in the instance's ``variants.json``, next to the original."""
    path = sample_dir / "variants.json"
    rows = []
    if path.is_file():
        rows = json.loads(path.read_text())
        if not isinstance(rows, list):
            raise ValueError(f"{path} must be a list of variants")
    entry = {"sample_id": sample_id, "variant_id": variant_id, "audio": audio}
    rows = [row for row in rows if not isinstance(row, dict) or row.get("variant_id") != variant_id]
    rows.append(entry)
    rows.sort(key=lambda row: row.get("variant_id") or "")
    path.write_text(json.dumps(rows, indent=2) + "\n")


def write_context_variants(conversation, target_id, sample_dir, source=None,
                           padding=0.0, mono=False, rate=None, channel=None):
    """Write ``before``, ``after``, and ``surrounding`` lists under ``sample_dir``.

    Each file is a JSON list of eight objects, widths 1 through 8, with 2-space
    indentation. When ``source`` is set, each window also gets ``<width>.wav``
    cut to that window's word span, and the stored times are the cut bounds.
    """
    sample_dir = Path(sample_dir)
    filename = sample_dir.name + ".json"
    for direction, rows in context_records(conversation, target_id).items():
        directory = sample_dir / direction
        directory.mkdir(parents=True, exist_ok=True)
        if source is not None:
            for row in rows:
                clip = extract_audio(source, row["start"], row["end"],
                                     padding=padding, mono=mono, rate=rate, channel=channel)
                wav_name = f"{row['context_words']}.wav"
                (directory / wav_name).write_bytes(clip.data)
                row["audio"] = wav_name
                row["start"] = clip.start
                row["end"] = clip.end
        (directory / filename).write_text(json.dumps(rows, indent=2) + "\n")
    return sample_dir


def write_example(conversation, example, base, save_audio=False, save_text=True,
                  padding=0.0, mono=False, rate=None, channel=None, overwrite=False):
    """Write a .json sidecar, optional transcript and WAV; return the clip row.

    `base` is an output prefix, including any desired experiment/window identifier.
    Requesting unavailable or unaligned audio fails explicitly; metadata-only exports
    work without recordings. Existing files require explicit overwrite.
    ``padding`` is seconds added on each side of the clip. Zero leaves ``start``
    and ``end`` as the cut bounds. A positive value keeps those fields as the
    original target times and records the clamped cut in ``audio_start`` and
    ``audio_end``.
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
        if padding:
            record["start"] = example.target_start
            record["end"] = example.target_end
            record["audio_start"] = clip.start
            record["audio_end"] = clip.end
            record["padding"] = padding
        else:
            record["start"] = clip.start
            record["end"] = clip.end
    transcript = example_transcript(conversation, example) if save_text else None
    serialized = json.dumps(record, indent=2) + "\n"
    base.parent.mkdir(parents=True, exist_ok=True)
    if clip:
        paths["wav"].write_bytes(clip.data)
    if save_text:
        paths["txt"].write_text(transcript + "\n")
    paths["json"].write_text(serialized)
    return record


def export_conversation(conversation, output_dir, labels=None, before=0, after=0,
                        label_space="native", audio_scope="context", utterance_ids=None,
                        **write_options):
    """Export one conversation under ``conversations/<eye>/<familiar>/<conversation>/``.

    ``output`` is the dialogue-act directory, such as ``exports/acknowledge``.
    Each move's JSON, transcript, and WAV go in ``instance_N/``, numbered in
    export order. That folder also gets ``before``, ``after``, and
    ``surrounding`` word-window files. The move ID stays in the record.
    ``utterance_ids`` limits the export to those targets. Use a distinct output
    root per experiment. The target wav uses the source speaker map when the
    caller does not pass ``channel``. Context windows keep the caller's channel,
    which is every channel when the caller does not pass one. ``padding`` is
    applied to the target clip only. Context windows stay on their word bounds.
    No acquisition or model calls occur. ``append`` continues numbering after
    instance folders already in the conversation.
    """
    append = bool(write_options.pop("append", False))
    examples = list(select_examples(conversation, labels, before, after, label_space, audio_scope))
    if utterance_ids is not None:
        wanted = set(utterance_ids)
        examples = [example for example in examples if example.target_id in wanted]
        missing = [uid for uid in dict.fromkeys(utterance_ids) if uid not in {e.target_id for e in examples}]
        if missing:
            raise ValueError(f"utterances not in {conversation.id}: {', '.join(missing)}")
    planned = []
    sample_numbers = {}
    for example in examples:
        directory = conversation_directory(output_dir, conversation.id)
        if directory not in sample_numbers:
            sample_numbers[directory] = _highest_instance_number(directory) if append else 0
        sample_numbers[directory] += 1
        move_name = f"instance_{sample_numbers[directory]}"
        base = directory / move_name / move_name
        planned.append((example, directory, base))
        if not write_options.get("overwrite", False):
            for suffix in (".json", ".txt", ".wav"):
                path = base.with_name(base.name + suffix)
                if path.exists():
                    raise FileExistsError(path)
            for direction in CONTEXT_DIRECTIONS:
                path = base.parent / direction / (base.name + ".json")
                if path.exists():
                    raise FileExistsError(path)
                if write_options.get("save_audio"):
                    for width in CONTEXT_WIDTHS:
                        wav = base.parent / direction / f"{width}.wav"
                        if wav.exists():
                            raise FileExistsError(wav)
    written = 0
    for example, _directory, base in planned:
        write_example(
            conversation, example, base,
            **{**write_options, "channel": _speaker_channel(
                conversation, example, write_options.get("channel"))},
        )
        source = None
        if write_options.get("save_audio"):
            source = conversation.audio_sources.get(example.audio_source)
            if source is None:
                raise ValueError("audio requires one known source for the selected interval")
        write_context_variants(
            conversation, example.target_id, base.parent, source=source,
            padding=0.0,
            mono=write_options.get("mono", False),
            rate=write_options.get("rate"),
            channel=write_options.get("channel"))
        written += 1
    return written


def _speaker_channel(conversation, example, requested):
    """Return the channel to cut for this target.

    An explicit ``requested`` channel wins. Otherwise use the source map for
    the target speaker. A missing map keeps every channel.
    """
    if requested is not None:
        return requested
    source = conversation.audio_sources.get(example.audio_source)
    if source is None:
        return None
    target = next(utterance for utterance in conversation.utterances
                  if utterance.id == example.target_id)
    return source.speaker_channels.get(target.speaker)


def _highest_instance_number(directory):
    highest = 0
    if not directory.is_dir():
        return highest
    for path in directory.iterdir():
        if not path.is_dir() or not path.name.startswith("instance_"):
            continue
        suffix = path.name.removeprefix("instance_")
        if suffix.isdigit():
            highest = max(highest, int(suffix))
    return highest


def export_conversation_clips(conversation, output_dir, **options):
    """Cut one conversation's clips and delete a full mix downloaded for that cut.

    A missing ``*.mix.wav`` is downloaded, the clips are extracted, and the mix
    is removed before this returns, including when extraction fails. A recording
    that was already on disk is left in place.
    """
    options = {**options, "save_audio": True}
    source = next(iter(conversation.audio_sources.values()), None)
    downloaded = None
    try:
        if source is not None and source.path is not None and not source.available and source.path.name.endswith(".mix.wav"):
            downloaded = source.path
            source.path.parent.mkdir(parents=True, exist_ok=True)
            from hcrc.download_maptask import download
            download(source.path.name, source.path.parent, overwrite=False)
            if not source.available:
                raise FileNotFoundError(f"audio unavailable for {conversation.id!r}: {source.path}")
        return export_conversation(conversation, output_dir, **options)
    finally:
        if downloaded is not None:
            _release_mix(downloaded)


def _repo_root():
    """Directory that contains this project, found by walking up to ``.git``."""
    start = Path(__file__).resolve().parent
    for candidate in (start, *start.parents):
        if (candidate / ".git").exists():
            return candidate
    return start


def write_instance_splits(output_dir=None):
    """Write a train/eval/test split of every instance already under ``exports``.

    The split is whatever is on disk. It does not choose words or tags, and
    it does not drop clips. Download the clips first. Each dialogue-act tag
    is spread as evenly as possible across train, eval, and test. Every
    instance from a conversation stays in that conversation's file.

    Each record keeps ``directory`` for the target clip and adds
    ``before_directory``, ``after_directory``, and ``surrounding_directory``.
    Those folders hold the context wavs and the JSON that lists the words in
    each window. A longer export adds wavs in the same folders.

    The row also carries ``conversation_id``, ``speaker_id``,
    ``true_label``, ``prediction_label`` (null), and ``variant_id`` (``original``).
    A Map Task move id supplies the conversation and speaker when the clip
    file does not already store them.
    """
    repo_root = _repo_root()
    export_root = EXPORT_ROOT.parent
    if not export_root.is_dir():
        raise FileNotFoundError(f"export directory does not exist: {export_root}")
    rows = []
    for path in sorted(export_root.rglob("*.json")):
        # variants/ holds altered copies of a clip (write_variant), not new instances.
        if path.parent.name in {*CONTEXT_DIRECTIONS, "variants"} or "splits" in path.parts:
            continue
        row = json.loads(path.read_text())
        if not isinstance(row, dict) or row.get("context_words", 0) != 0:
            continue
        if row.get("variant_id", ORIGINAL_VARIANT) != ORIGINAL_VARIANT:
            continue
        sample_id = row.get("sample_id")
        move = row.get("move")
        if not sample_id or sample_id.count("/") < 3 or not move:
            continue
        directory = path.parent.resolve().relative_to(repo_root).as_posix()
        facts = shared_fields(
            move,
            sample_id.split("/", 1)[0],
            conversation_id=row.get("conversation_id"),
            speaker_id=row.get("speaker_id"),
            true_label=row.get("true_label"),
            variant_id=row.get("variant_id"),
        )
        if "prediction_label" in row:
            facts["prediction_label"] = row["prediction_label"]
        rows.append({
            "word": " ".join(tokens(row.get("text") or "")),
            "sample_id": sample_id,
            "move": move,
            **facts,
            "directory": directory,
            "before_directory": f"{directory}/before",
            "after_directory": f"{directory}/after",
            "surrounding_directory": f"{directory}/surrounding",
        })
    if not rows:
        raise ValueError("no exported instances; download them first")
    splits = _balance_tag_splits(rows)
    directory = Path(output_dir) if output_dir is not None else EXPORT_ROOT.parent / "splits"
    directory.mkdir(parents=True, exist_ok=True)
    written = {}
    for name, filename in _SPLIT_FILES.items():
        chosen = [row for row in rows if row["move"].split(".", 1)[0] in set(splits[name])]
        chosen.sort(key=lambda row: row["sample_id"])
        path = directory / filename
        path.write_text(json.dumps(chosen, indent=2) + "\n")
        written[name] = {"path": path, "count": len(chosen)}
    return written


def _balance_tag_splits(rows):
    """Place each conversation so every dialogue-act tag is spread across the splits.

    A conversation's clips stay together. Clips are never dropped. The next
    conversation goes to the split where its tags are currently least
    represented.
    """
    names = tuple(_SPLIT_FILES)
    by_conversation = {}
    for row in rows:
        conversation = row["move"].split(".", 1)[0]
        tag = row["sample_id"].split("/", 1)[0]
        counts = by_conversation.setdefault(conversation, {})
        counts[tag] = counts.get(tag, 0) + 1
    held = {name: {} for name in names}
    size = {name: 0 for name in names}
    assigned = {}
    ordered = sorted(
        by_conversation,
        key=lambda conversation: (-sum(by_conversation[conversation].values()), conversation),
    )
    for conversation in ordered:
        tags = by_conversation[conversation]

        def score(name, tags=tags):
            load = sum((held[name].get(tag, 0) + added) ** 2 for tag, added in tags.items())
            return (load, size[name], names.index(name))

        chosen = min(names, key=score)
        assigned[conversation] = chosen
        size[chosen] += sum(tags.values())
        for tag, added in tags.items():
            held[chosen][tag] = held[chosen].get(tag, 0) + added
    return {name: {conversation for conversation, split in assigned.items() if split == name} for name in names}


def _release_mix(path):
    for candidate in (path, Path(str(path) + ".part")):
        if candidate.is_file():
            candidate.unlink()


def append_prediction(path, sample_id, true_label, prediction_label, experiment_id, status="ok"):
    """Append one prediction row to a JSONL file.

    Same fields ``check_predictions`` reads. ``prediction_label`` on an ok
    row is the class index, not the tag string.
    """
    row = {
        "sample_id": sample_id,
        "experiment_id": experiment_id,
        "true_label": true_label,
        "prediction_label": prediction_label,
        "status": status,
    }
    path = Path(path)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")
    return row


class DataWriter:
    """The data-writer API. Each method keeps the behavior of the function it calls."""

    def write_variant(self, sample, audio, variant_id, overwrite=False):
        return write_variant(sample, audio, variant_id, overwrite=overwrite)

    def write_instance_splits(self, output_dir=None):
        return write_instance_splits(output_dir)

    def export_conversation(self, conversation, output_dir, **options):
        return export_conversation(conversation, output_dir, **options)

    def write_example(self, conversation, example, base, **options):
        return write_example(conversation, example, base, **options)

    def append_prediction(self, path, sample_id, true_label, prediction_label, experiment_id, status="ok"):
        return append_prediction(
            path, sample_id, true_label, prediction_label, experiment_id, status=status,
        )
