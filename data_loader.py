"""Load exported samples and rank words by dialogue-act diversity.

No command-line interface. From the repository root::

    from data_loader import Familiarity, SampleQuery, ambiguous_words, label_diverse_words, load_sample, load_samples

    sample = load_sample("acknowledge/q1nc3.g.move.98/target/0")
    samples = load_samples(SampleQuery(eye_contact=True, familiar=Familiarity.YES, word="right"))
    diverse = label_diverse_words(SampleQuery(eye_contact=False, familiar="familiar"))
    diverse[0].word, diverse[0].label_count, diverse[0].labels
    print(ambiguous_words("right"))
    print(ambiguous_words(move_id="q1nc3.f.move.9"))
    print(ambiguous_words())
"""

import enum
import json
import re
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from urllib.parse import unquote

from dialogue_data.adapters.hcrc import DATA_DIR, HCRCAdapter, LABELS_FILE
from dialogue_data.labels import load_label_descriptions
from dialogue_data.export import CONTEXT_DIRECTIONS
from dialogue_data.short_utterances import (
    DEFAULT_RATIOS, DEFAULT_SEED, assign_splits, lexical_tokens, summarize_short,
)
from dialogue_data.word_stats import tokens

# exports/acknowledge/conversations/<eye_contact|no_eye_contact>/<familiar|unfamiliar>/<conversation>/instance_N/
EXPORT_ROOT = Path(__file__).resolve().parent / "exports" / "acknowledge"
SIGNALS_DIR = DATA_DIR / "signals"
CORPUS_INDEX = DATA_DIR / "corpus-resources" / "maptask-corpus.xml"
# Checked against every conversation in the corpus index: e is eye contact, n is not.
_DIALOGUE_ID = re.compile(r"^q(?P<quad>[1-8])(?P<eye>[en])c(?P<number>[1-8])$")
_EYE_LETTER = {"e": "yes", "n": "no"}
_FAMILIAR_FLAGS = {
    "yes": "yes", "familiar": "yes",
    "no": "no", "unfamiliar": "no",
}


class Familiarity(enum.Enum):
    """Whether the participants know each other. This is not a letter in the ID."""

    YES = "yes"
    NO = "no"


@dataclass(frozen=True)
class SampleQuery:
    """Filters combined with AND. Leave a field unset to ignore it.

    ``eye_contact=True`` keeps conversations whose ID contains ``e`` (they can
    see each other). ``eye_contact=False`` keeps ``n``. Leave it unset to
    ignore eye contact.
    ``familiar`` accepts ``Familiarity``, ``"yes"``, ``"no"``, ``"familiar"``,
    or ``"unfamiliar"``. ``"yes"`` keeps conversations whose participants know
    each other.
    ``word`` is one whole word in the target utterance, not a substring.
    """

    eye_contact: bool | None = None
    familiar: Familiarity | str | None = None
    word: str | None = None


@dataclass(frozen=True)
class Sample:
    """Field names shared by a target clip and each context window.

    ``load_sample`` and the context loaders return a dict with these fields,
    not an instance of this class. On that dict ``audio`` is the wav path and
    ``text`` is the words.
    """

    sample_id: str
    audio_path: Path | None
    text: str
    start: float | None
    end: float | None
    context_words: int
    context: dict


@dataclass(frozen=True)
class WordInstance:
    """One exported target whose whole text is a word, and the folder it lives in."""

    sample_id: str
    directory: Path
    move: str


@dataclass(frozen=True)
class WordLabels:
    """One word and the dialogue-act labels of the utterances that contain it."""

    word: str
    label_count: int
    labels: dict


def load_sample(sample):
    """Return one exported sample and every context window stored beside it.

    ``sample`` is a ``tag/move/direction/width`` sample id, such as
    ``acknowledge/q1ec3.f.move.10/target/0``, or the path of the target JSON
    or its instance folder. The dialogue-act tag is the first part of that
    id, and the clip is read from ``exports/<tag>``.

    The result is a JSON object with the same fields as the clip record:
    ``sample_id``, ``move``, ``audio``, ``start``, ``end``, ``text``, and
    ``context_words``. ``audio`` is the wav path. ``text`` is the transcript.
    ``before``, ``after``, and ``surrounding`` are the same lists
    ``load_before``, ``load_after``, and ``load_surrounding`` return: every
    window in that folder, widths 1 through 8 when they are all present.
    """
    directory, row = _locate_sample(sample)
    return _materialize(directory, row)


def load_before(sample_id):
    """Return every before-context window for ``sample_id``.

    The folder usually holds widths 1 through 8. A folder with fewer windows
    returns all of them. Each item is the clip-record JSON: the wav path in
    ``audio`` and the words in ``text``.
    """
    return _load_direction(sample_id, "before")


def load_after(sample_id):
    """Return every after-context window for ``sample_id``.

    Same window set as ``load_before``.
    """
    return _load_direction(sample_id, "after")


def load_surrounding(sample_id):
    """Return every surrounding-context window for ``sample_id``.

    Same window set as ``load_before``.
    """
    return _load_direction(sample_id, "surrounding")


def _locate_sample(sample):
    """Return the ``(directory, row)`` pair ``_materialize`` reads."""
    if _is_sample_id(sample):
        return _locate_by_sample_id(str(sample))
    candidate = Path(sample)
    if candidate.is_file() and candidate.suffix == ".json":
        if candidate.parent.name in CONTEXT_DIRECTIONS:
            raise ValueError("pass the main sample JSON, not a context file")
        row = json.loads(candidate.read_text())
        if not isinstance(row, dict):
            raise ValueError(f"{candidate} is not a sample record")
        return candidate.parent, row
    if candidate.is_dir():
        json_path = candidate / f"{candidate.name}.json"
        if not json_path.is_file():
            raise FileNotFoundError(json_path)
        return candidate, json.loads(json_path.read_text())
    raise KeyError(f"no exported sample {sample!r}")


def _is_sample_id(sample):
    text = str(sample)
    if not text or Path(text).exists():
        return False
    parts = text.split("/")
    if len(parts) < 4 or not parts[-1].isdigit():
        return False
    return parts[-2] in {"target", *CONTEXT_DIRECTIONS}


def _locate_by_sample_id(sample_id):
    tag = sample_id.split("/", 1)[0]
    root = EXPORT_ROOT.parent / tag
    if not root.is_dir():
        raise FileNotFoundError(f"export directory does not exist: {root}")
    for path in sorted(root.rglob("*.json")):
        data = json.loads(path.read_text())
        if path.parent.name in CONTEXT_DIRECTIONS:
            if not isinstance(data, list):
                continue
            if any(isinstance(row, dict) and row.get("sample_id") == sample_id for row in data):
                instance_dir = path.parent.parent
                sidecar = instance_dir / f"{instance_dir.name}.json"
                return instance_dir, json.loads(sidecar.read_text())
            continue
        if isinstance(data, dict) and data.get("sample_id") == sample_id:
            return path.parent, data
    raise KeyError(f"no exported sample {sample_id!r}")


def _load_direction(sample_id, direction, sample_dir=None):
    """Every context window in one folder, nearest first.

    Widths 1 through 8 are the usual export. A shorter folder returns every
    window it has. ``sample_dir`` is set when the caller already opened the
    instance, so ``load_sample`` can fill its lists without a second search.
    """
    if sample_dir is None:
        directory, row = _locate_by_sample_id(sample_id)
        sample_dir = _sample_dir(directory, row)
    return _window_records(sample_dir, direction)


def export_conversation_clips(conversation, output_dir, **options):
    """Cut one conversation's clips and delete a full mix downloaded for that cut.

    A missing ``*.mix.wav`` is downloaded, the clips are extracted, and the mix
    is removed before this returns, including when extraction fails. A recording
    that was already on disk is left in place.
    """
    from dialogue_data.export import export_conversation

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


def download_instances(word, dialogue_act, min_conversations=10):
    """Export one short form under one dialogue-act tag.

    ``word`` is a form returned by ``SelectShort`` for ``dialogue_act``, such as
    ``"mmhmm"`` with ``"reply_y"``. ``min_conversations`` is how many
    conversations that whole form must appear in before it counts. Only
    utterances of that whole form and tag are written. Each one is the word
    clip plus ``before``, ``after``, and ``surrounding`` context, in
    ``exports/<dialogue_act>/conversations/eye_contact`` or
    ``no_eye_contact``, then familiarity and the conversation id.     A missing mix
    is downloaded for the cut and then removed. A clip whose instance folder
    is already on disk is skipped. Returns how many clips were written.
    """
    if dialogue_act is None or not str(dialogue_act).strip():
        raise ValueError("dialogue_act is required")
    normalized = " ".join(tokens(str(word)))
    if not normalized:
        raise ValueError("word is required")
    forms = SelectShort()(dialogue_act, min_conversations=min_conversations)
    if normalized not in forms:
        raise ValueError(f"{normalized!r} is not a short form for {dialogue_act}")
    output_dir = EXPORT_ROOT.parent / str(dialogue_act)
    adapter = HCRCAdapter()
    exported = 0
    for conversation_id in adapter.list_conversations():
        conversation = adapter.load_conversation(conversation_id)
        matches = [
            utterance for utterance in conversation.utterances
            if utterance.label == dialogue_act and _short_form(utterance) == normalized
        ]
        if not matches:
            continue
        present = _exported_moves(output_dir, conversation_id)
        pending = [utterance for utterance in matches if utterance.id not in present]
        skipped = len(matches) - len(pending)
        if skipped:
            print(f"skip {normalized} / {dialogue_act}: {conversation_id} ({skipped} already on disk)")
        if not pending:
            continue
        print(f"{normalized} / {dialogue_act}: {conversation_id} ({len(pending)})")
        exported += export_conversation_clips(
            conversation, output_dir, labels=[dialogue_act],
            utterance_ids=[utterance.id for utterance in pending],
            append=True,
        )
    return exported


def _exported_moves(output_dir, conversation_id):
    """Move ids that already have an instance folder in this conversation."""
    from dialogue_data.export import conversation_directory

    directory = conversation_directory(output_dir, conversation_id)
    moves = set()
    if not directory.is_dir():
        return moves
    for path in directory.glob("instance_*/instance_*.json"):
        row = json.loads(path.read_text())
        if isinstance(row, dict) and row.get("move"):
            moves.add(row["move"])
    return moves


def find_instances(word, export_root=None):
    """Return every exported target whose whole text is ``word``.

    Scans ``export_root``, or all of ``exports`` when it is omitted. Each hit
    is a ``WordInstance`` with the ``tag/move/direction/width`` sample id and
    the sample directory ``load_sample`` accepts. Context windows are not
    separate hits; they live in that directory.
    """
    normalized = " ".join(tokens(str(word)))
    if not normalized:
        raise ValueError("word is required")
    root = Path(export_root) if export_root is not None else EXPORT_ROOT.parent
    if not root.is_dir():
        raise FileNotFoundError(f"export directory does not exist: {root}")
    found = []
    for path in sorted(root.rglob("*.json")):
        if path.parent.name in CONTEXT_DIRECTIONS:
            continue
        row = json.loads(path.read_text())
        if not isinstance(row, dict) or row.get("context_words", 0) != 0:
            continue
        if " ".join(tokens(row.get("text") or "")) != normalized:
            continue
        sample_id = row.get("sample_id")
        move = row.get("move")
        if not sample_id or sample_id.count("/") < 3 or not move:
            continue
        found.append(WordInstance(sample_id, path.parent, move))
    return found


_SPLIT_FILES = {"train": "train.json", "validation": "eval.json", "test": "test.json"}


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
    """
    repo_root = _repo_root()
    export_root = EXPORT_ROOT.parent
    if not export_root.is_dir():
        raise FileNotFoundError(f"export directory does not exist: {export_root}")
    rows = []
    for path in sorted(export_root.rglob("*.json")):
        if path.parent.name in CONTEXT_DIRECTIONS or "splits" in path.parts:
            continue
        row = json.loads(path.read_text())
        if not isinstance(row, dict) or row.get("context_words", 0) != 0:
            continue
        sample_id = row.get("sample_id")
        move = row.get("move")
        if not sample_id or sample_id.count("/") < 3 or not move:
            continue
        directory = path.parent.resolve().relative_to(repo_root).as_posix()
        rows.append({
            "word": " ".join(tokens(row.get("text") or "")),
            "sample_id": sample_id,
            "move": move,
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


def load_splits(split_dir=None):
    """Read the records written to ``train.json``, ``eval.json``, and ``test.json``.

    Returns a dict with keys ``train``, ``validation``, and ``test``.
    ``validation`` is the contents of ``eval.json``. Each value is the list of
    records in that file. A record has ``word``, ``sample_id``, ``move``,
    ``directory``, ``before_directory``, ``after_directory``, and
    ``surrounding_directory``.
    """
    directory = Path(split_dir) if split_dir is not None else EXPORT_ROOT.parent / "splits"
    loaded = {}
    for name, filename in _SPLIT_FILES.items():
        path = directory / filename
        if not path.is_file():
            raise FileNotFoundError(path)
        records = json.loads(path.read_text())
        if not isinstance(records, list):
            raise ValueError(f"{path} must be a list of records")
        loaded[name] = records
    return loaded


def download_all(top_n=10, min_conversations=10):
    """Download every instance of the top short phrases.

    ``top_short_phrases`` supplies the words, using ``min_conversations`` the
    same way ``download_instances`` does. For each word, every native tag that
    keeps that form is exported with ``download_instances``. Returns how many
    clips were written. This does not write the split files.
    """
    if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n < 1:
        raise ValueError("top_n must be a positive integer")
    ranked = top_short_phrases(top_n, min_conversations=min_conversations)
    tags = sorted(load_label_descriptions(LABELS_FILE))
    selector = SelectShort()
    exported = 0
    for form, _count in ranked:
        for tag in tags:
            if form not in selector(tag, min_conversations=min_conversations):
                continue
            exported += download_instances(form, tag, min_conversations=min_conversations)
    return exported


def _short_form(utterance):
    return " ".join(lexical_tokens(utterance)[0])


def _release_mix(path):
    for candidate in (path, Path(str(path) + ".part")):
        if candidate.is_file():
            candidate.unlink()


def load_samples(query=None, *, eye_contact=None, familiar=None, word=None,
                 export_root=EXPORT_ROOT, index=None):
    """Return exported samples matching every filter that is set.

    The result is a list of the same JSON records ``load_sample`` returns.
    Eye contact and familiarity come from the HCRC corpus index. A word filter
    keeps target utterances that contain that whole word.
    """
    eye, familiar_flag, normalized = _resolve_query(query, eye_contact, familiar, word)
    export_root = Path(export_root)
    if not export_root.is_dir():
        raise FileNotFoundError(f"export directory does not exist: {export_root}")
    if index is None and (eye or familiar_flag):
        index = load_conversation_index()
    samples = []
    seen = set()
    manifests = sorted(export_root.rglob("manifest.jsonl"), key=_manifest_rank)
    for manifest in manifests:
        for line in manifest.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            audio = row.get("audio")
            key = str(manifest.parent / audio) if audio else f"{manifest}:{len(seen)}"
            if key in seen:
                continue
            conversation_id = unquote(manifest.parent.name)
            if index is not None and not _design_matches(conversation_id, eye, familiar_flag, index):
                continue
            if normalized and normalized not in tokens(row.get("text") or ""):
                continue
            samples.append(_materialize(manifest.parent, row))
            seen.add(key)
    return samples


def label_diverse_words(query=None, *, eye_contact=None, familiar=None, word=None,
                        adapter=None, index=None, limit=None):
    """Rank words by how many distinct dialogue-act labels they occur under.

    The most label-diverse word is first. ``labels`` maps each label to the
    number of utterances that contain the word. A repeated word inside one
    utterance counts once. The same eye-contact, familiarity, and word filters
    as ``load_samples`` choose which conversations and which word are counted.
    This reads the annotations, not the acknowledge export, so labels other
    than acknowledge are included.
    """
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    eye, familiar_flag, normalized = _resolve_query(query, eye_contact, familiar, word)
    adapter = HCRCAdapter() if adapter is None else adapter
    if index is None and (eye or familiar_flag):
        index = load_conversation_index()
    counts = {}
    for conversation_id in adapter.list_conversations():
        if index is not None and not _design_matches(conversation_id, eye, familiar_flag, index):
            continue
        conversation = adapter.load_conversation(conversation_id)
        for utterance in conversation.utterances:
            if not utterance.label:
                continue
            seen_tokens = set(_utterance_tokens(utterance))
            if normalized:
                seen_tokens &= {normalized}
            for token in seen_tokens:
                counts.setdefault(token, Counter())[utterance.label] += 1
    ranked = [
        WordLabels(token, len(labels), dict(labels.most_common()))
        for token, labels in counts.items()
    ]
    ranked.sort(key=lambda row: (-row.label_count, -sum(row.labels.values()), row.word))
    return ranked[:limit] if limit is not None else ranked


def ambiguous_words(word=None, move_id=None, query=None, *, eye_contact=None, familiar=None,
                    adapter=None, index=None, limit=20):
    """Printable summary of words that vary in dialogue act across conversations.

    A word is ambiguous when it occurs in at least two conversations and under
    at least two dialogue-act labels. Pass a word or a move ID for that word's
    label distribution. Pass nothing for the most label-diverse ambiguous words.
    Eye-contact and familiarity filters use the same flags as ``load_samples``.
    """
    if word is not None and move_id is not None:
        raise ValueError("pass a word or a move ID, not both")
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    eye, familiar_flag, _normalized = _resolve_query(query, eye_contact, familiar, None)
    adapter = HCRCAdapter() if adapter is None else adapter
    if index is None and (eye or familiar_flag):
        index = load_conversation_index()
    utterance = _find_move(move_id, adapter) if move_id else None
    found = _labels_by_conversation(adapter, index, eye, familiar_flag)
    if utterance is not None:
        words = list(dict.fromkeys(_utterance_tokens(utterance)))
        header = f"{utterance.id}: {utterance.text or '(no words)'}"
        if not words:
            return header
        return "\n\n".join([header, *(_format_word(token, found.get(token, {})) for token in words)])
    if word is not None:
        return _format_word(_one_word(word), found.get(_one_word(word), {}))
    ranked = []
    for token, labels in found.items():
        conversations = set().union(*labels.values()) if labels else set()
        if len(labels) >= 2 and len(conversations) >= 2:
            ranked.append((token, labels, conversations))
    ranked.sort(key=lambda item: (-len(item[1]), -len(item[2]), item[0]))
    lines = ["Ambiguous words: at least two conversations and two dialogue-act labels."]
    if not ranked:
        lines.append("None.")
    for token, labels, conversations in ranked[:limit]:
        lines.append(f"{token}: {len(labels)} labels, {_count(len(conversations), 'conversation')}")
    return "\n".join(lines)


class SelectShort:
    """Callable form of ``scripts.select_short``.

    Call it with a native dialogue-act tag. It runs ``summarize_short`` on the
    whole corpus and returns the short forms that tag keeps. Each form is the
    whole utterance, at most ``max_tokens`` tokens, occurring in at least ten
    conversations. ``max_tokens`` defaults to 1.
    """

    def __call__(self, dialogue_act, *, max_tokens=1, min_conversations=10, exclude_labels=()):
        report = summarize_short(
            HCRCAdapter(),
            label=dialogue_act,
            max_tokens=max_tokens,
            min_conversations=min_conversations,
            exclude_labels=exclude_labels,
        )
        self.utterance_counts = {row["form"]: row["utterance_count"] for row in report["forms"]}
        return [row["form"] for row in report["forms"]]


def top_short_phrases(top_n=10, min_conversations=10, max_tokens=1):
    """Print the most common short forms, pooled across every dialogue-act tag.

    Runs ``SelectShort`` once per native tag and adds each form's utterance
    counts. ``top_n`` is how many forms to keep. ``min_conversations`` is how
    many conversations a whole form must appear in before that tag keeps it.
    ``max_tokens`` is passed straight to ``SelectShort`` and defaults to 1.
    The default, 10, prints ``top 10 across all dialogue act tags``.
    """
    if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n < 1:
        raise ValueError("top_n must be a positive integer")
    tags = sorted(load_label_descriptions(LABELS_FILE))
    selector = SelectShort()
    totals = Counter()
    for tag in tags:
        for form in selector(tag, min_conversations=min_conversations, max_tokens=max_tokens):
            totals[form] += selector.utterance_counts[form]
    ranked = totals.most_common(top_n)
    return ranked


def show_act_tags(word):
    """Return every dialogue-act label for one word, with conversation counts.

    Each item is ``(label, conversations)``, sorted by conversation count,
    highest first. A word is ambiguous when it occurs under at least two
    dialogue acts in at least two conversations.
    """
    labels = _labels_by_conversation(HCRCAdapter(), None, None, None).get(_one_word(word), {})
    ordered = sorted(labels.items(), key=lambda item: (-len(item[1]), item[0]))
    return tuple((label, len(ids)) for label, ids in ordered)


@lru_cache(maxsize=1)
def load_conversation_index(path=None):
    """Read eye contact and familiarity from the HCRC corpus index.

    The ``e``/``n`` letter in ``q1ec1``-style IDs must agree with the
    ``eyecontact`` attribute. Familiarity is only the ``familiar`` attribute.
    """
    path = Path(path) if path is not None else CORPUS_INDEX
    if not path.is_file():
        raise FileNotFoundError(path)
    index = {}
    for element in ET.parse(path).getroot().iter("conv"):
        conversation_id = element.get("id")
        match = _DIALOGUE_ID.match(conversation_id or "")
        eye = element.get("eyecontact")
        familiar = element.get("familiar")
        if match is None or eye not in {"yes", "no"} or familiar not in {"yes", "no"}:
            raise ValueError(f"unrecognized conversation design for {conversation_id!r}")
        letter = _EYE_LETTER[match.group("eye")]
        if letter != eye:
            raise ValueError(
                f"{conversation_id} letter {match.group('eye')!r} does not match eyecontact={eye!r}"
            )
        index[conversation_id] = {"eye_contact": eye, "familiar": familiar}
    if not index:
        raise ValueError(f"no conversations in {path}")
    return index


def _resolve_query(query, eye_contact, familiar, word):
    if query is not None:
        eye_contact = query.eye_contact if eye_contact is None else eye_contact
        familiar = query.familiar if familiar is None else familiar
        word = query.word if word is None else word
    return _eye_contact(eye_contact), _flag(familiar, _FAMILIAR_FLAGS, "familiar"), _one_word(word)


def _eye_contact(value):
    if value is None:
        return None
    if value is True:
        return "yes"
    if value is False:
        return "no"
    raise ValueError("eye_contact must be True or False")


def _flag(value, table, name):
    if value is None:
        return None
    if isinstance(value, enum.Enum):
        value = value.value
    key = str(value).strip().casefold()
    if key not in table:
        choices = ", ".join(sorted(set(table)))
        raise ValueError(f"{name} must be one of: {choices}")
    return table[key]


def _one_word(word):
    if word is None:
        return None
    found = tokens(str(word))
    if len(found) != 1:
        raise ValueError("word filter must be exactly one word")
    return found[0]


def _design_matches(conversation_id, eye, familiar, index):
    design = index.get(conversation_id)
    if design is None:
        raise KeyError(f"no corpus design metadata for {conversation_id}")
    if eye and design["eye_contact"] != eye:
        return False
    if familiar and design["familiar"] != familiar:
        return False
    return True


def _labels_by_conversation(adapter, index, eye, familiar):
    found = {}
    for conversation_id in adapter.list_conversations():
        if index is not None and not _design_matches(conversation_id, eye, familiar, index):
            continue
        conversation = adapter.load_conversation(conversation_id)
        for utterance in conversation.utterances:
            if not utterance.label:
                continue
            for token in set(_utterance_tokens(utterance)):
                found.setdefault(token, {}).setdefault(utterance.label, set()).add(conversation_id)
    return found


def _find_move(move_id, adapter):
    utterance_id = move_id
    if move_id.count(":") >= 2:
        _corpus, conversation_id, utterance_id = move_id.split(":", 2)
        candidates = [conversation_id]
    else:
        prefix = move_id.split(".", 1)[0]
        known = set(adapter.list_conversations())
        candidates = [prefix] if prefix in known else list(known)
    for conversation_id in candidates:
        conversation = adapter.load_conversation(conversation_id)
        for utterance in conversation.utterances:
            if utterance.id == utterance_id:
                return utterance
    raise KeyError(f"no move {move_id!r}")


def _format_word(word, labels):
    conversations = set().union(*labels.values()) if labels else set()
    if not labels:
        return f"{word}: not in the selected conversations"
    lines = [f"{word}: {len(labels)} labels, {_count(len(conversations), 'conversation')}"]
    ordered = sorted(labels.items(), key=lambda item: (-len(item[1]), item[0]))
    for label, ids in ordered:
        lines.append(f"  {label}: {_count(len(ids), 'conversation')}")
    if len(labels) < 2:
        lines.append("  not ambiguous (one label)")
    elif len(conversations) < 2:
        lines.append("  not ambiguous (one conversation)")
    return "\n".join(lines)


def _count(number, noun):
    return f"{number} {noun}" if number == 1 else f"{number} {noun}s"


def _utterance_tokens(utterance):
    if utterance.words:
        return [token for word in utterance.words for token in tokens(word.text)]
    return tokens(utterance.text)


def _manifest_rank(path):
    return (0 if "conversations" in path.parts else 1, str(path))


def _sample_dir(directory, row):
    audio = row.get("audio")
    if audio and Path(audio).parent != Path("."):
        return directory / Path(audio).parent
    return directory


def _materialize(directory, row):
    sample_dir = _sample_dir(directory, row)
    record = _clip_record(directory, row)
    if record["sample_id"].count("/") < 3:
        raise ValueError(f"{sample_dir} is missing a tag/move/direction/width sample_id")
    for direction in CONTEXT_DIRECTIONS:
        record[direction] = _load_direction(record["sample_id"], direction, sample_dir)
    return record


def _clip_record(directory, row):
    """JSON object for one clip: the wav path and the words, plus its times."""
    audio = row.get("audio")
    audio_path = (directory / audio).resolve() if audio else None
    if audio_path is not None and not audio_path.is_file():
        raise FileNotFoundError(audio_path)
    identity = row.get("sample_id")
    if not identity or not row.get("move"):
        raise ValueError(f"{directory} is missing a sample_id")
    record = {
        "sample_id": identity,
        "move": row.get("move"),
        "audio": None if audio_path is None else str(audio_path),
        "start": row.get("start"),
        "end": row.get("end"),
        "text": row.get("text") or "",
        "context_words": row.get("context_words", 0),
    }
    if "speakers" in row:
        record["speakers"] = row["speakers"]
    return record


def _window_records(sample_dir, direction):
    """Every context window in one direction folder, nearest first.

    The folder's JSON lists the words. Each entry's ``audio`` name is the wav
    beside that JSON. The list is whatever the export wrote, so a longer
    context does not require a new loader.
    """
    path = sample_dir / direction / f"{sample_dir.name}.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"missing {direction} context for {sample_dir.name}: {path}"
        )
    rows = json.loads(path.read_text())
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{path} must be a JSON list of context windows")
    records = []
    seen = set()
    for row in rows:
        speakers = row.get("speakers")
        if (not isinstance(speakers, dict) or not speakers
                or any(not isinstance(name, str) or not name
                       or not isinstance(words, str) or not words
                       for name, words in speakers.items())):
            raise ValueError(f"{path} width {row.get('context_words')} must split text by speaker")
        width = row.get("context_words")
        if isinstance(width, bool) or not isinstance(width, int) or width < 1:
            raise ValueError(f"{path} has a context window without a length")
        if width in seen:
            raise ValueError(f"{path} repeats context length {width}")
        seen.add(width)
        records.append(_clip_record(sample_dir / direction, row))
    records.sort(key=lambda record: record["context_words"])
    return records


class DataLoader:
    """The data-loader API. Each method keeps the behavior of the function it calls.

    ``exports`` is the folder of clips. ``min_conversations`` is the cutoff
    used when a method is not given one. ``train``, ``eval``, and ``test``
    are filled by ``load_splits`` and ``write_instance_splits``.
    """

    def __init__(self, export_root=None, min_conversations=10):
        self.exports = Path(export_root) if export_root is not None else EXPORT_ROOT.parent
        self.min_conversations = min_conversations
        self.train = None
        self.eval = None
        self.test = None

    def _remember_splits(self, loaded):
        self.train = loaded["train"]
        self.eval = loaded["validation"]
        self.test = loaded["test"]

    def load_label_descriptions(self, path=None, excluded=()):
        return load_label_descriptions(LABELS_FILE if path is None else path, excluded)

    def load_sample(self, sample):
        return load_sample(sample)

    def load_before(self, sample_id):
        return load_before(sample_id)

    def load_after(self, sample_id):
        return load_after(sample_id)

    def load_surrounding(self, sample_id):
        return load_surrounding(sample_id)

    def find_instances(self, word, export_root=None):
        return find_instances(word, self.exports if export_root is None else export_root)

    def show_act_tags(self, word):
        return show_act_tags(word)

    def top_short_phrases(self, top_n=10, min_conversations=None, max_tokens=1):
        if min_conversations is None:
            min_conversations = self.min_conversations
        return top_short_phrases(top_n, min_conversations, max_tokens)

    def select_short(self, dialogue_act, *, max_tokens=1, min_conversations=None, exclude_labels=()):
        if min_conversations is None:
            min_conversations = self.min_conversations
        return SelectShort()(
            dialogue_act,
            max_tokens=max_tokens,
            min_conversations=min_conversations,
            exclude_labels=exclude_labels,
        )

    def assign_splits(self, conversation_ids, *, ratios=DEFAULT_RATIOS, seed=DEFAULT_SEED):
        return assign_splits(conversation_ids, ratios=ratios, seed=seed)

    def write_instance_splits(self, output_dir=None):
        written = write_instance_splits(output_dir)
        self._remember_splits(load_splits(output_dir))
        return written

    def load_splits(self, split_dir=None):
        loaded = load_splits(split_dir)
        self._remember_splits(loaded)
        return loaded

    def download_instances(self, word, dialogue_act, min_conversations=None):
        if min_conversations is None:
            min_conversations = self.min_conversations
        return download_instances(word, dialogue_act, min_conversations)

    def download_all(self, top_n=10, min_conversations=None):
        if min_conversations is None:
            min_conversations = self.min_conversations
        return download_all(top_n, min_conversations)
