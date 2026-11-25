"""Read the data loader's exported instances for the baselines.

An exported instance is a folder ``conversations/.../<conversation>/instance_N/``.
It holds ``instance_N.json``, the target clip, and the ``before``, ``after``
and ``surrounding`` word windows.

A ``BaselineExample`` is keyed by the shared clip id the split files list,
``tag/move/target/0``, such as ``acknowledge/q2nc1.f.move.76/target/0``. It
also carries ``true_label``. Both go into the prediction row and nowhere
else: the id starts with the true tag, so prompts and backends get
``move_key`` (``corpus:conversation:move``) instead. The folder is kept only
as ``audio.clip_path`` so the clip can be opened.

Context is rebuilt from the corpus annotations with the exporter's
``word_window``, keeping only the words before the target. The exported
window text also contains the target words, which the audio conditions should
not see. When the instance has a ``before`` file, the rebuilt window has to
equal the exported one.
"""

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import unquote

from dialogue_data.export import clip_sample_id
from dialogue_data.export import sample_id as move_key
from dialogue_data.selection import word_window

RECORD_FORMAT = "instance_v1"
ID_SOURCE = "export_sample_id"
SPLIT_NAMES = {"train": "train", "eval": "validation", "validation": "validation", "test": "test"}


class ManifestError(ValueError):
    """Input contract violation detected before inference."""


@dataclass(frozen=True)
class ContextUtterance:
    """A run of consecutive preceding words from one speaker."""

    utterance_id: str
    speaker: str
    text: str
    start: float | None
    end: float | None
    position: str  # always "before" in this protocol


@dataclass(frozen=True)
class AudioReference:
    clip_path: Path | None  # exported target clip; the path can encode the true label
    clip_start: float | None  # cut bounds recorded in the instance record
    clip_end: float | None
    clip_scope: str | None
    source_path: Path | None  # full recording, only if it exists locally
    source_timeline_offset: float
    audio_source_id: str | None


@dataclass(frozen=True)
class BaselineExample:
    sample_id: str  # shared clip id, tag/move/target/0; starts with the true tag
    sample_id_source: str
    corpus: str
    conversation_id: str
    target_id: str
    target_speaker: str
    target_text: str
    target_start: float | None
    target_end: float | None
    context: tuple[ContextUtterance, ...]
    audio: AudioReference
    provenance: dict = field(default_factory=dict, compare=False)
    true_label: str | None = None  # for the prediction row only; never in a request

    @property
    def key(self):
        return (self.corpus, self.conversation_id, self.target_id)

    @property
    def move_key(self):
        """Label-free id, ``corpus:conversation:move``. This is what a backend sees."""
        return move_key(self.corpus, self.conversation_id, self.target_id)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _hcrc_conversation(conversation_id):
    from dialogue_data.adapters.hcrc import HCRCAdapter
    return HCRCAdapter().load_conversation(conversation_id)


def instance_directories(export_root):
    """Return every instance folder under ``export_root``, in a stable order."""
    root = Path(export_root)
    if not root.is_dir():
        raise ManifestError("export directory does not exist")
    found = sorted(path.parent for path in root.rglob("instance_*/instance_*.json")
                   if path.stem == path.parent.name)
    if not found:
        raise ManifestError("no exported instances found; download them first")
    return found


def split_records(split, splits_dir=None, repo_root=None):
    """Return the rows of one of the data loader's split files.

    ``split`` is ``train``, ``eval`` (or ``validation``), or ``test``. Each row
    is the split record from ``DataLoader.load_splits`` with ``directory``
    resolved against the repository root. ``load_examples`` checks the row's
    ``sample_id``, ``move`` and ``true_label`` against the instance it names.
    """
    if split not in SPLIT_NAMES:
        raise ManifestError(f"unknown split {split!r}; choose train, eval, or test")
    import data_loader
    try:
        records = data_loader.DataLoader().load_splits(splits_dir)[SPLIT_NAMES[split]]
    except (FileNotFoundError, ValueError):
        raise ManifestError("split files are missing or unreadable; run "
                            "DataWriter.write_instance_splits() first") from None
    # data_loader.py sits at the repository root, which split paths are relative to.
    root = Path(repo_root) if repo_root is not None else Path(data_loader.__file__).resolve().parent
    rows = []
    for number, record in enumerate(records, 1):
        if not isinstance(record, dict) or not record.get("directory"):
            raise ManifestError(f"split record {number}: missing 'directory'")
        if not record.get("sample_id"):
            raise ManifestError(f"split record {number}: missing 'sample_id'")
        rows.append({**record, "directory": root / record["directory"]})
    if not rows:
        raise ManifestError(f"split {split!r} is empty")
    return rows


def _read_json(path, what, number):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ManifestError(f"instance {number}: {what} is missing") from None
    except (OSError, ValueError):
        raise ManifestError(f"instance {number}: {what} is not readable JSON") from None


def _preceding_runs(conversation, target, context_words, number):
    """(runs, window_text): preceding words grouped by speaker, and the full window text."""
    try:
        window, anchors = word_window(conversation.utterances, target.id, None, context_words, 0)
    except (KeyError, ValueError, IndexError):
        raise ManifestError(f"instance {number}: target has no usable word alignment") from None
    preceding = []
    for word, move in window:
        if word.id in anchors:
            break
        if move.id == target.id:
            raise ManifestError(f"instance {number}: target words precede their own anchor")
        preceding.append((word, move))
    runs = []
    for word, move in preceding:
        if runs and runs[-1][0] == move.speaker:
            runs[-1][1].append(word)
        else:
            runs.append((move.speaker, [word]))
    context = tuple(
        ContextUtterance(f"run{index}", str(speaker), " ".join(w.text for w in words),
                         words[0].start, words[-1].end, "before")
        for index, (speaker, words) in enumerate(runs, 1))
    return context, " ".join(word.text for word, _move in window)


def _parse_instance(source, number, context_words, conversations):
    split_row = source if isinstance(source, dict) else None
    directory = Path(split_row["directory"] if split_row else source)
    name = directory.name
    record = _read_json(directory / f"{name}.json", "record", number)
    if not isinstance(record, dict):
        raise ManifestError(f"instance {number}: record is not an object")
    move = record.get("move")
    if not isinstance(move, str) or not move:
        raise ManifestError(f"instance {number}: record has no 'move'")
    if record.get("context_words", 0) != 0:
        raise ManifestError(f"instance {number}: record is a context window, not a target")
    conversation_id = unquote(directory.parent.name)
    try:
        conversation = conversations(conversation_id)
    except (KeyError, FileNotFoundError, OSError):
        raise ManifestError(f"instance {number}: conversation annotations are unavailable") from None
    target = next((u for u in conversation.utterances if u.id == move), None)
    if target is None:
        raise ManifestError(f"instance {number}: move is not in its conversation")
    if (record.get("text") or "") != target.text:
        raise ManifestError(f"instance {number}: record text differs from the annotation")
    clip_id = record.get("sample_id")
    tag = clip_id.split("/", 1)[0] if isinstance(clip_id, str) else ""
    if not tag or clip_id != clip_sample_id(tag, move, "target", 0):
        raise ManifestError(f"instance {number}: record has no tag/move/target/0 sample_id")
    true_label = record.get("true_label") or tag
    if true_label != tag:
        raise ManifestError(f"instance {number}: sample_id tag differs from true_label")
    if split_row:
        for field_name, value in (("sample_id", clip_id), ("move", move), ("true_label", true_label)):
            if split_row.get(field_name) not in (None, value):
                raise ManifestError(
                    f"instance {number}: split row {field_name} differs from the instance record")

    context, window_text = _preceding_runs(conversation, target, context_words, number)
    verified = None
    exported_windows = directory / "before" / f"{name}.json"
    if context_words and exported_windows.is_file():
        rows = _read_json(exported_windows, "before windows", number)
        row = next((r for r in rows if isinstance(r, dict) and r.get("context_words") == context_words),
                   None) if isinstance(rows, list) else None
        if row is None:
            raise ManifestError(f"instance {number}: exported before windows lack width {context_words}")
        if row.get("text") != window_text:
            raise ManifestError(f"instance {number}: rebuilt context differs from the exported window")
        verified = True
    elif context_words:
        verified = False

    audio_name = record.get("audio") or f"{name}.wav"
    relative = Path(audio_name)
    if relative.is_absolute() or ".." in relative.parts:
        raise ManifestError(f"instance {number}: audio must be a relative filename")
    source = conversation.audio_sources.get(target.audio_source) if target.audio_source else None
    if source is None and len(conversation.audio_sources) == 1:
        source = next(iter(conversation.audio_sources.values()))
    source_path = source.path if source is not None and source.available else None

    return BaselineExample(
        sample_id=clip_id, sample_id_source=ID_SOURCE, true_label=true_label,
        corpus=str(conversation.corpus), conversation_id=str(conversation.id), target_id=move,
        target_speaker=str(target.speaker), target_text=str(target.text),
        target_start=target.start, target_end=target.end,
        context=context,
        audio=AudioReference(directory / relative, record.get("start"), record.get("end"), "target",
                             source_path, float(source.timeline_offset) if source else 0.0,
                             source.id if source else None),
        provenance={"record_format": RECORD_FORMAT, "context_verified": verified,
                    "selection": {"before": context_words, "after": 0, "audio_scope": "target",
                                  "unit": "words"}},
    ), sha256_file(directory / f"{name}.json")


def with_variant(example, variant_id):
    """The same example, with its target audio swapped for ``variants/<variant_id>.wav``.

    Variants are written by ``DataWriter.write_variant`` (for example
    ``pitch_flat_v1``) and keep the original clip's length, so the usual
    crop still applies. The full-recording fallback is removed: a missing
    variant becomes ``missing_audio`` instead of quietly using the original.
    """
    from dataclasses import replace
    clip = example.audio.clip_path
    variant = clip.parent / "variants" / f"{variant_id}.wav" if clip is not None else None
    return replace(example, audio=replace(example.audio, clip_path=variant, source_path=None),
                   provenance={**example.provenance, "audio_variant": variant_id})


def load_examples(directories, *, context_words=8, conversations=None):
    """Load exported instance folders into ``BaselineExample`` objects.

    ``directories`` are split rows from ``split_records`` or instance folders
    from ``instance_directories``. ``context_words`` is the number of preceding words
    to rebuild, or 0 for none. ``conversations`` is a callable that returns a
    ``Conversation`` for a conversation id. It defaults to the HCRC adapter.
    Returns ``(examples, inputs_provenance)``. The provenance holds hashes and
    counts only, with no paths.
    """
    if isinstance(context_words, bool) or not isinstance(context_words, int) or context_words < 0:
        raise ManifestError("context_words must be a nonnegative integer")
    loader = conversations or _hcrc_conversation
    cache = {}

    def cached(conversation_id):
        if conversation_id not in cache:
            cache[conversation_id] = loader(conversation_id)
        return cache[conversation_id]

    examples, seen, hashes = [], set(), []
    for number, directory in enumerate(directories, 1):
        example, digest = _parse_instance(directory, number, context_words, cached)
        if example.sample_id in seen:
            raise ManifestError(f"instance {number}: duplicate target {example.sample_id!r}")
        seen.add(example.sample_id)
        examples.append(example)
        hashes.append(digest)
    if not examples:
        raise ManifestError("no examples loaded")
    checks = [e.provenance["context_verified"] for e in examples]
    provenance = {
        "record_formats": [RECORD_FORMAT],
        "example_count": len(examples),
        "conversation_count": len({e.conversation_id for e in examples}),
        "corpora": sorted({e.corpus for e in examples}),
        "sample_id_sources": [ID_SOURCE],
        "sample_id_convention": "tag/move/target/0, the export's clip id as listed in the split files",
        "benchmark_ids": True,
        "context_words": context_words,
        "context_verified_against_export": sum(1 for c in checks if c is True),
        "context_without_exported_window": sum(1 for c in checks if c is False),
        "records_sha256": hashlib.sha256("\n".join(sorted(hashes)).encode("utf-8")).hexdigest(),
        "sample_ids_sha256": hashlib.sha256("\n".join(sorted(seen)).encode("utf-8")).hexdigest(),
    }
    return examples, provenance
