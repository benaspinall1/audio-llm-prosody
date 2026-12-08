"""Build a padded speaker-channel clip from a stereo clip already on disk.

The HCRC map sends the giver to channel 0 and the follower to channel 1.
This module reads a stereo wav. It does not open a mix file.
``build_instance_speaker_clip`` returns the target clip in memory.
``build_instance_padded_clips`` also returns the before, after, and surrounding clips.
The command ``python -m dialogue_data.speaker_clip padded <export-root>``
writes those clips under ``<instance>/padded/``. It leaves the original wavs in place.
"""

import argparse
import array
import io
import json
import math
import sys
import wave
from dataclasses import dataclass
from pathlib import Path

from .channel_map import ASSUMED_SPEAKER_CHANNELS

# The midterm report asks for 100–200 ms of pad on the speaker channel.
DEFAULT_PAD_SECONDS = 0.15
PADDED_DIR = "padded"
CLIP_TYPES = ("target", "before", "after", "surrounding")
_CONTEXT_TYPES = ("before", "after", "surrounding")
_INSTANCE_SIDES = {"before", "after", "surrounding", "padded"}


@dataclass(frozen=True)
class SpeakerClip:
    wav: bytes
    speaker: str
    channel: int
    partner_overlap: bool
    start: float
    end: float
    target_start: float
    target_end: float
    padding: float
    sample_rate: int
    source_path: str
    pad_before: float
    pad_after: float
    full_pad: bool


def partner_word_intervals(conversation, speaker):
    """Start and end of each word spoken by someone other than ``speaker``."""
    intervals = []
    for utterance in conversation.utterances:
        if utterance.speaker == speaker:
            continue
        for word in utterance.words:
            intervals.append((word.start, word.end))
    return intervals


def intervals_overlap(start, end, intervals):
    """True when any interval starts before ``end`` and ends after ``start``.

    A shared boundary does not overlap. This is the same rule as
    ``export.partner_overlap``.
    """
    for other_start, other_end in intervals:
        if other_start is None or other_end is None:
            continue
        if other_start < end and other_end > start:
            return True
    return False


def overlapping_partner_words(conversation, speaker, start, end):
    """Partner words that fall inside ``start`` and ``end``.

    A shared boundary does not count. Each record names the word that sets
    the overlap flag.
    """
    found = []
    for utterance in conversation.utterances:
        if utterance.speaker == speaker:
            continue
        for word in utterance.words:
            if word.start is None or word.end is None:
                continue
            if word.start < end and word.end > start:
                found.append({
                    "utterance_id": utterance.id,
                    "speaker": utterance.speaker,
                    "id": word.id,
                    "text": word.text,
                    "start": word.start,
                    "end": word.end,
                })
    return found


def _with_overlap_fields(record, words):
    """Copy ``record`` and set the overlap fields.

    Every existing key stays. ``partner_overlap`` and ``partner_words`` record
    the words that fall inside the clip window.
    """
    updated = dict(record)
    updated["partner_overlap"] = bool(words)
    updated["partner_words"] = words
    return updated


def _write_json(path, record):
    path.write_text(json.dumps(record, indent=2) + "\n")


def save_instance_overlap(instance_dir, conversation, record=None):
    """Add overlap fields to the instance JSON, context JSON, and padded sidecars.

    The instance window is ``start`` and ``end`` in ``<instance>.json``. A
    context row and a padded sidecar each use their own ``start`` and ``end``.
    This function does not write a wav and does not call the export pipeline.
    Return skip records for context JSON files that are missing or unreadable.
    """
    instance_dir = Path(instance_dir)
    path = instance_dir / f"{instance_dir.name}.json"
    if record is None:
        record = json.loads(path.read_text())
    words = overlapping_partner_words(
        conversation, record["speaker_id"], record["start"], record["end"])
    _write_json(path, _with_overlap_fields(record, words))
    _update_existing_padded_sidecars(instance_dir, conversation, record["speaker_id"])
    return _update_existing_context_json(
        instance_dir, conversation, record["speaker_id"])


def _update_existing_padded_sidecars(instance_dir, conversation, speaker):
    padded = Path(instance_dir) / PADDED_DIR
    if not padded.is_dir():
        return
    for path in sorted(padded.glob("*.json")):
        try:
            sidecar = json.loads(path.read_text())
        except (OSError, UnicodeError, json.JSONDecodeError):
            continue
        if not isinstance(sidecar, dict):
            continue
        start = sidecar.get("start", sidecar.get("interval_start"))
        end = sidecar.get("end", sidecar.get("interval_end"))
        if start is None or end is None:
            continue
        words = overlapping_partner_words(conversation, speaker, start, end)
        _write_json(path, _with_overlap_fields(sidecar, words))


def _update_existing_context_json(instance_dir, conversation, speaker):
    """Add overlap fields to each row in before, after, and surrounding JSON.

    Each row uses its own ``start`` and ``end``. The partner is any speaker
    other than ``speaker``. A missing or unreadable file is skipped. Return
    the skip records. This function does not write a wav.
    """
    skipped = []
    name = Path(instance_dir).name
    for clip_type in _CONTEXT_TYPES:
        path = Path(instance_dir) / clip_type / f"{name}.json"
        if not path.is_file():
            skipped.append({"path": str(path), "status": "missing"})
            continue
        try:
            rows = json.loads(path.read_text())
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            skipped.append({"path": str(path), "status": "unreadable", "detail": str(error)})
            continue
        if not isinstance(rows, list):
            skipped.append({
                "path": str(path), "status": "unreadable",
                "detail": "context record must be a list",
            })
            continue
        updated = []
        for index, row in enumerate(rows):
            if not isinstance(row, dict) or "start" not in row or "end" not in row:
                skipped.append({
                    "path": str(path), "status": "unreadable",
                    "detail": f"row {index} needs start and end",
                })
                updated.append(row)
                continue
            words = overlapping_partner_words(
                conversation, speaker, row["start"], row["end"])
            updated.append(_with_overlap_fields(row, words))
        _write_json(path, updated)
    return skipped


def save_export_overlap(export_root, load_conversation):
    """Add overlap fields to every existing instance under ``export_root``.

    ``load_conversation`` takes a conversation id and returns the conversation.
    Each id is loaded once. A missing or unreadable instance JSON is skipped.
    A missing or unreadable before, after, or surrounding JSON is skipped too.
    Return ``{"recorded": [...], "skipped": [...]}``. This function does not
    write a wav and does not run an export.
    """
    recorded, skipped = [], []
    cache = {}
    root = Path(export_root)
    folders = []
    if root.exists():
        folders = [
            path for path in root.rglob("instance_*")
            if path.is_dir() and path.name.startswith("instance_")
            and path.parent.name not in _INSTANCE_SIDES
        ]
    for folder in sorted(folders):
        path = folder / f"{folder.name}.json"
        if not path.is_file():
            skipped.append({"path": str(folder), "status": "missing"})
            continue
        try:
            record = json.loads(path.read_text())
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            skipped.append({"path": str(path), "status": "unreadable", "detail": str(error)})
            continue
        if not isinstance(record, dict) or "conversation_id" not in record or "speaker_id" not in record:
            skipped.append({
                "path": str(path), "status": "unreadable",
                "detail": "instance record needs conversation_id and speaker_id",
            })
            continue
        try:
            conversation_id = record["conversation_id"]
            if conversation_id not in cache:
                cache[conversation_id] = load_conversation(conversation_id)
            skipped.extend(save_instance_overlap(folder, cache[conversation_id], record))
        except (OSError, UnicodeError, json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
            skipped.append({"path": str(path), "status": "unreadable", "detail": str(error)})
            continue
        recorded.append(str(path))
    return {"recorded": recorded, "skipped": skipped}


class ClipDurationMismatch(ValueError):
    """The stereo wav length does not match the JSON start and end."""

    def __init__(self, path):
        self.path = Path(path)
        super().__init__("clip duration does not match source_start and source_end")


def build_speaker_clip(wav_path, speaker, source_start, source_end, target_start, target_end,
                       partner_intervals=(), padding=DEFAULT_PAD_SECONDS, channel_map=None):
    """Cut one channel from a stereo clip and keep up to ``padding`` seconds each side.

    ``source_start`` and ``source_end`` are the conversation times of ``wav_path``.
    The cut is the target interval expanded by ``padding``, then clamped to the
    clip. ``full_pad`` is true only when both sides keep the requested pad.
    ``partner_overlap`` uses the samples that remain, so a partner word
    inside the pad sets the flag. The wav bytes are mono 16-bit at the source rate.
    """
    channel_map = ASSUMED_SPEAKER_CHANNELS if channel_map is None else channel_map
    _check_bounds(source_start, source_end, target_start, target_end, padding)
    if speaker not in channel_map:
        raise ValueError(f"speaker {speaker!r} is absent from the channel map")
    channel = channel_map[speaker]
    if isinstance(channel, bool) or not isinstance(channel, int) or channel < 0:
        raise ValueError(f"channel for {speaker} must be a non-negative integer")

    path = Path(wav_path)
    rate, samples = _read_stereo(path)
    if channel > 1:
        raise ValueError(f"channel for {speaker} must be 0 or 1")
    duration = (len(samples) // 2) / rate
    if abs(duration - (source_end - source_start)) > 1.5 / rate:
        raise ClipDurationMismatch(path)

    nframes = len(samples) // 2
    first = max(0, int((target_start - padding - source_start) * rate))
    last = min(nframes, int(math.ceil((target_end + padding - source_start) * rate)))
    if first >= last:
        raise ValueError("padded interval does not overlap the clip")
    kept = array.array("h", samples[channel::2][first:last])
    start = source_start + first / rate
    end = source_start + last / rate
    pad_before = target_start - start
    pad_after = end - target_end
    slack = 1.0 / rate
    full_pad = pad_before + slack >= padding and pad_after + slack >= padding
    return SpeakerClip(
        wav=_mono_wav(kept, rate),
        speaker=speaker,
        channel=channel,
        partner_overlap=intervals_overlap(start, end, partner_intervals),
        start=start,
        end=end,
        target_start=target_start,
        target_end=target_end,
        padding=padding,
        sample_rate=rate,
        source_path=str(path),
        pad_before=pad_before,
        pad_after=pad_after,
        full_pad=full_pad,
    )


def select_covering_window(rows, target_start, target_end, padding):
    """Return the shortest row whose times cover the padded target.

    ``rows`` are the surrounding-window records already stored beside a clip.
    Return ``None`` when no row covers the target interval.
    """
    need_start = target_start - padding
    need_end = target_end + padding
    covering = [
        row for row in rows
        if row["start"] <= need_start and row["end"] >= need_end
    ]
    if covering:
        return min(covering, key=lambda row: (row["end"] - row["start"], row["context_words"]))
    target_rows = [row for row in rows if row["start"] <= target_start and row["end"] >= target_end]
    if not target_rows:
        return None
    return max(target_rows, key=lambda row: (row["end"] - row["start"], row["context_words"]))


def build_instance_speaker_clip(instance_dir, conversation, padding=DEFAULT_PAD_SECONDS,
                                channel_map=None):
    """Cut the padded target clip. This function does not write a file."""
    built, rejected = build_instance_padded_clips(
        instance_dir, conversation, padding, channel_map)
    for clip_type, _width, clip in built:
        if clip_type == "target":
            return clip
    if rejected:
        raise ClipDurationMismatch(rejected[0])
    raise ValueError("instance has no target clip")


def build_instance_padded_clips(instance_dir, conversation, padding=DEFAULT_PAD_SECONDS,
                                channel_map=None):
    """Cut padded target, before, after, and surrounding clips.

    Return ``(clips, rejected_paths)``. Each clip is ``(clip_type, width,
    SpeakerClip)``. ``width`` is ``None`` on the target and the context width
    on the other types. The pad comes from a surrounding stereo wav. A partner
    word inside the padded span sets ``partner_overlap``. A surrounding wav
    whose length does not match its JSON start and end is left out, and its
    path is returned in ``rejected_paths``. This function does not write a file.
    """
    instance_dir = Path(instance_dir)
    name = instance_dir.name
    record = json.loads((instance_dir / f"{name}.json").read_text())
    windows = _context_rows(instance_dir, "surrounding")
    target = next(utterance for utterance in conversation.utterances if utterance.id == record["move"])
    if target.speaker != record["speaker_id"]:
        raise ValueError("instance speaker does not match the move")
    intervals = partner_word_intervals(conversation, target.speaker)
    jobs = [("target", None, record["start"], record["end"])]
    for clip_type in _CONTEXT_TYPES:
        for row in _context_rows(instance_dir, clip_type):
            jobs.append((clip_type, row["context_words"], row["start"], row["end"]))
    built = []
    rejected = []
    seen = set()
    for clip_type, width, start, end in jobs:
        key = (clip_type, width)
        if key in seen:
            raise ValueError(f"duplicate {clip_type} width {width} in {name}")
        seen.add(key)
        window = select_covering_window(windows, start, end, padding)
        if window is None:
            raise ValueError(f"no surrounding clip covers {record['move']} {clip_type}")
        source = instance_dir / "surrounding" / window["audio"]
        try:
            clip = build_speaker_clip(
                source,
                target.speaker,
                window["start"],
                window["end"],
                start,
                end,
                intervals,
                padding,
                channel_map,
            )
        except ClipDurationMismatch:
            if source not in rejected:
                rejected.append(source)
            continue
        built.append((clip_type, width, clip))
    return built, rejected


def _context_rows(instance_dir, clip_type):
    path = Path(instance_dir) / clip_type / f"{Path(instance_dir).name}.json"
    if not path.is_file():
        return []
    rows = json.loads(path.read_text())
    if not isinstance(rows, list):
        raise ValueError(f"{path} must be a list")
    return rows


def padded_clip_path(instance_dir, clip_type="target", width=None):
    """Path of one saved clip under ``<instance>/padded/``.

    The target file is ``<instance>.padded.target.wav``. A context file is
    ``<instance>.padded.<type>.<width>.wav``.
    """
    instance_dir = Path(instance_dir)
    name = instance_dir.name
    if clip_type == "target":
        filename = f"{name}.padded.target.wav"
    else:
        if clip_type not in _CONTEXT_TYPES or width is None:
            raise ValueError(f"context clip needs a type and a width, got {clip_type} {width}")
        filename = f"{name}.padded.{clip_type}.{width}.wav"
    return instance_dir / PADDED_DIR / filename


def instance_directories(export_root):
    """Instance folders under an export root.

    A folder counts when it holds ``<name>/<name>.json`` and ``name`` starts
    with ``instance_``. JSON files inside ``before``, ``after``, ``surrounding``,
    and ``padded`` are context records, so they are left out.
    """
    root = Path(export_root)
    found = []
    for path in root.rglob("instance_*.json"):
        if path.parent.name in _INSTANCE_SIDES or path.stem != path.parent.name:
            continue
        found.append(path.parent)
    return sorted(found)


def check_instance_boundaries(instance_dir, conversation, tolerance=0.001):
    """Compare one instance with its word times, wav duration, and channel energy.

    The target bounds must match the move's word span. A target wav, when
    present, must last for that span. During the span, the speaker's channel
    in a surrounding stereo wav must be the louder channel. Context wavs must
    last for the window in their JSON. Return a dict with ``matches`` false
    when any mismatch is listed.
    """
    instance_dir = Path(instance_dir)
    name = instance_dir.name
    record = json.loads((instance_dir / f"{name}.json").read_text())
    target = next(utterance for utterance in conversation.utterances if utterance.id == record["move"])
    mismatches = []
    words = [word for word in target.words if word.start is not None and word.end is not None]
    if not words:
        mismatches.append("move has no word times")
    else:
        word_start = min(word.start for word in words)
        word_end = max(word.end for word in words)
        if abs(record["start"] - word_start) > tolerance or abs(record["end"] - word_end) > tolerance:
            mismatches.append("target bounds differ from word times")
    target_wav = instance_dir / f"{name}.wav"
    if target_wav.is_file():
        duration = _wav_duration(target_wav)
        if duration is None:
            mismatches.append("target wav cannot be read")
        elif abs(duration - (record["end"] - record["start"])) > tolerance:
            mismatches.append("target wav duration differs from the target bounds")
    windows = _context_rows(instance_dir, "surrounding")
    window = select_covering_window(windows, record["start"], record["end"], 0.0)
    if window is None:
        mismatches.append("no surrounding clip covers the target")
    else:
        louder = _louder_channel_on_span(
            instance_dir / "surrounding" / window["audio"],
            window["start"], window["end"], record["start"], record["end"])
        expected = ASSUMED_SPEAKER_CHANNELS.get(target.speaker)
        if louder is None:
            mismatches.append("speaker channel energy cannot be read")
        elif louder != expected:
            mismatches.append("speaker channel is not the louder channel")
    for clip_type in _CONTEXT_TYPES:
        for row in _context_rows(instance_dir, clip_type):
            wav_path = instance_dir / clip_type / f"{row['context_words']}.wav"
            if not wav_path.is_file():
                continue
            duration = _wav_duration(wav_path)
            span = row["end"] - row["start"]
            if duration is None or abs(duration - span) > tolerance:
                mismatches.append(
                    f"{clip_type} {row['context_words']} wav duration differs from its bounds")
    return {
        "move": record["move"],
        "matches": not mismatches,
        "mismatches": mismatches,
    }


def _wav_duration(path):
    try:
        with wave.open(str(path), "rb") as audio:
            rate = audio.getframerate()
            if rate <= 0:
                return None
            return audio.getnframes() / rate
    except (wave.Error, EOFError):
        return None


def _louder_channel_on_span(path, source_start, source_end, start, end):
    try:
        rate, samples = _read_stereo(path)
    except (wave.Error, EOFError, ValueError):
        return None
    nframes = len(samples) // 2
    if abs((nframes / rate) - (source_end - source_start)) > 1.5 / rate:
        return None
    first = max(0, int((start - source_start) * rate))
    last = min(nframes, int(math.ceil((end - source_start) * rate)))
    if first >= last:
        return None
    totals = [0.0, 0.0]
    for frame in range(first, last):
        totals[0] += samples[frame * 2] ** 2
        totals[1] += samples[frame * 2 + 1] ** 2
    if totals[0] == totals[1]:
        return None
    return 0 if totals[0] > totals[1] else 1


def _clip_record(clip_type, width, clip, boundary):
    return {
        "clip_type": clip_type,
        "width": width,
        "speaker": clip.speaker,
        "channel": clip.channel,
        "partner_overlap": clip.partner_overlap,
        "full_pad": clip.full_pad,
        "requested_padding": clip.padding,
        "pad_before": clip.pad_before,
        "pad_after": clip.pad_after,
        "start": clip.start,
        "end": clip.end,
        "interval_start": clip.target_start,
        "interval_end": clip.target_end,
        "boundary_matches": boundary["matches"],
        "boundary_mismatches": boundary["mismatches"],
    }


def save_instance_speaker_clip(instance_dir, conversation, padding=DEFAULT_PAD_SECONDS,
                               channel_map=None):
    """Write padded clips and a JSON sidecar under ``padded/``.

    Return ``(saved_paths, skipped_paths, rejected_paths)``. A wav that already
    exists is left in place. A missing sidecar is written. A surrounding wav
    whose length does not match its JSON start and end is listed in
    ``rejected_paths`` and the other windows continue. Original wavs outside
    ``padded/`` are not opened for writing.
    """
    instance_dir = Path(instance_dir)
    save_instance_overlap(instance_dir, conversation)
    boundary = check_instance_boundaries(instance_dir, conversation)
    saved, skipped = [], []
    built, rejected = build_instance_padded_clips(
        instance_dir, conversation, padding, channel_map)
    for clip_type, width, clip in built:
        dest = padded_clip_path(instance_dir, clip_type, width)
        sidecar = dest.with_suffix(".json")
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            skipped.append(dest)
        else:
            dest.write_bytes(clip.wav)
            saved.append(dest)
        if not sidecar.exists():
            payload = _clip_record(clip_type, width, clip, boundary)
            payload["partner_words"] = overlapping_partner_words(
                conversation, clip.speaker, clip.start, clip.end)
            _write_json(sidecar, payload)
    return saved, skipped, rejected


def save_export_speaker_clips(export_root, load_conversation, padding=DEFAULT_PAD_SECONDS):
    """Save padded clips for every instance folder under ``export_root``.

    ``load_conversation`` takes a conversation id and returns the conversation.
    Each id is loaded once. Return ``(saved_paths, skipped_paths,
    rejected_paths)``. A rejected path is a surrounding wav whose length does
    not match its JSON start and end. The batch continues after that wav.
    """
    saved, skipped, rejected = [], [], []
    cache = {}
    for folder in instance_directories(export_root):
        record = json.loads((folder / f"{folder.name}.json").read_text())
        conversation_id = record["conversation_id"]
        if conversation_id not in cache:
            cache[conversation_id] = load_conversation(conversation_id)
        new_saved, new_skipped, new_rejected = save_instance_speaker_clip(
            folder, cache[conversation_id], padding=padding)
        saved.extend(new_saved)
        skipped.extend(new_skipped)
        rejected.extend(new_rejected)
    return saved, skipped, rejected


def main(argv=None):
    """Save padded speaker clips for every instance under an export root."""
    parser = argparse.ArgumentParser(
        description="Build padded speaker-channel clips from an export.")
    commands = parser.add_subparsers(dest="command", required=True)
    padded = commands.add_parser(
        "padded",
        help="save padded target, before, after, and surrounding clips")
    padded.add_argument("export_root", type=Path, help="export directory, such as exports")
    padded.add_argument("--padding", type=float, default=DEFAULT_PAD_SECONDS,
                        help="seconds of pad on each side (default: 0.15)")
    overlap = commands.add_parser(
        "overlap",
        help="record partner overlap for every instance, including instances with no padded clip")
    overlap.add_argument("export_root", type=Path, help="export directory, such as exports")
    args = parser.parse_args(argv)
    from dialogue_data.adapters.hcrc import HCRCAdapter
    load = HCRCAdapter().load_conversation
    if args.command == "overlap":
        result = save_export_overlap(args.export_root, load)
        print(
            f"recorded overlap for {len(result['recorded'])} instances, "
            f"skipped {len(result['skipped'])}")
        for item in result["skipped"]:
            print(f"skipped {item['status']}: {item['path']}")
        return 0
    saved, skipped, rejected = save_export_speaker_clips(
        args.export_root, load, padding=args.padding)
    print(f"saved {len(saved)} padded clips, left {len(skipped)} existing files")
    for path in rejected:
        print(f"skipped duration: {path}")
    return 0


def _check_bounds(source_start, source_end, target_start, target_end, padding):
    values = (source_start, source_end, target_start, target_end, padding)
    if not all(isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
               for value in values):
        raise ValueError("times and padding must be finite numbers")
    if source_end <= source_start or target_end <= target_start or padding < 0:
        raise ValueError("require a positive interval and nonnegative padding")
    if target_start < source_start or target_end > source_end:
        raise ValueError("target interval must lie inside the stereo clip")


def _read_stereo(path):
    with wave.open(str(path), "rb") as audio:
        channels, width, rate, nframes = (
            audio.getnchannels(), audio.getsampwidth(), audio.getframerate(), audio.getnframes())
        if channels != 2 or width != 2 or rate <= 0:
            raise ValueError("speaker-channel cut needs a 16-bit stereo wav")
        raw = audio.readframes(nframes)
    samples = array.array("h")
    samples.frombytes(raw)
    if sys.byteorder == "big":
        samples.byteswap()
    if len(samples) != nframes * 2:
        raise ValueError("wav frame count does not match the channel layout")
    return rate, samples


def _mono_wav(samples, rate):
    if sys.byteorder == "big":
        samples.byteswap()
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(rate)
        audio.writeframes(samples.tobytes())
    return buffer.getvalue()


if __name__ == "__main__":
    sys.exit(main())
