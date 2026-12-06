"""Compare a stereo mix with a speaker-to-channel map.

The HCRC pipeline uses channel 0 for the giver and channel 1 for the follower.
``check_speaker_channels`` reads a wav file before it can report agreement.
A missing file leaves ``agrees`` empty.
"""

import argparse
import array
import math
import sys
import wave
from dataclasses import dataclass
from pathlib import Path

ASSUMED_SPEAKER_CHANNELS = {"g": 0, "f": 1}
DEFAULT_MARGIN = 2.0
DEFAULT_MIN_SOLO_SECONDS = 1.0


@dataclass(frozen=True)
class ChannelMapReport:
    conversation_id: str
    status: str
    examined: bool
    agrees: bool | None
    assumed: dict
    louder: dict
    rms: dict
    solo_seconds: dict
    path: str


def solo_intervals(conversation, speaker):
    """Word intervals for ``speaker`` with no overlapping word from another speaker.

    A word overlaps when it starts before the other word ends and ends after
    the other word starts. A shared boundary stays in the interval.
    """
    own = []
    other = []
    for utterance in conversation.utterances:
        for word in utterance.words:
            if word.start is None or word.end is None or word.end <= word.start:
                continue
            bucket = own if utterance.speaker == speaker else other
            bucket.append((word.start, word.end))
    solo = []
    for start, end in own:
        if any(o_start < end and o_end > start for o_start, o_end in other):
            continue
        solo.append((start, end))
    return solo


def check_speaker_channels(conversation, path, assumed=None, margin=DEFAULT_MARGIN,
                           min_solo_seconds=DEFAULT_MIN_SOLO_SECONDS):
    """Compare channel RMS on solo words with ``assumed``.

    ``examined`` is true only after sample frames are read.
    ``agrees`` is true only when each speaker's louder channel is the mapped
    channel and that RMS is at least ``margin`` times the next channel.
    """
    assumed = _require_map(ASSUMED_SPEAKER_CHANNELS if assumed is None else assumed)
    path = Path(path)
    spans = {speaker: solo_intervals(conversation, speaker) for speaker in assumed}
    solo_seconds = {
        speaker: sum(end - start for start, end in spans[speaker]) for speaker in assumed
    }

    def report(status, examined, agrees, louder=None, rms=None):
        return ChannelMapReport(
            conversation.id, status, examined, agrees, assumed,
            {} if louder is None else louder, {} if rms is None else rms,
            solo_seconds, str(path),
        )

    if not path.is_file():
        return report("audio_missing", False, None)
    if any(seconds < min_solo_seconds for seconds in solo_seconds.values()):
        return report("insufficient_solo_speech", False, None)
    try:
        channels, rate, samples, nframes = _read_pcm16(path)
    except (wave.Error, EOFError, ValueError):
        return report("unsupported_audio", False, None)
    if channels <= max(assumed.values()):
        return report("unsupported_audio", False, None)

    louder = {}
    rms = {}
    for speaker, speaker_spans in spans.items():
        energy = _channel_rms(samples, channels, rate, nframes, speaker_spans)
        if energy is None:
            return report("insufficient_solo_speech", True, None, louder, rms)
        rms[speaker] = energy
        louder[speaker] = _louder_channel(energy, margin)
    if any(channel is None for channel in louder.values()):
        return report("ambiguous", True, None, louder, rms)
    if any(louder[speaker] != channel for speaker, channel in assumed.items()):
        return report("disagrees", True, False, louder, rms)
    return report("agrees", True, True, louder, rms)


def format_report(report):
    """One status line, then one line per speaker."""
    examined = "yes" if report.examined else "no"
    lines = [f"{report.conversation_id} status={report.status} examined={examined}"]
    for speaker, channel in report.assumed.items():
        seconds = report.solo_seconds.get(speaker, 0.0)
        energy = report.rms.get(speaker)
        if energy is None:
            lines.append(f"  {speaker} map={channel} solo={seconds:.2f}s")
            continue
        rendered = " ".join(f"ch{index}={value:.1f}" for index, value in enumerate(energy))
        lines.append(
            f"  {speaker} map={channel} solo={seconds:.2f}s {rendered} "
            f"louder={report.louder.get(speaker)}"
        )
    return "\n".join(lines)


def available_mix_paths(signals_dir):
    """Mix files present in ``signals_dir``, named ``<dialogue>.mix.wav``."""
    return sorted(Path(signals_dir).glob("*.mix.wav"))


def check_available_mixes(signals_dir, load_conversation, margin=DEFAULT_MARGIN,
                          min_solo_seconds=DEFAULT_MIN_SOLO_SECONDS):
    """Run ``check_speaker_channels`` on every mix file in ``signals_dir``.

    Return one report per file, in filename order. A dialogue with no mix file
    is left out.
    """
    reports = []
    for path in available_mix_paths(signals_dir):
        conversation_id = path.name.removesuffix(".mix.wav")
        reports.append(check_speaker_channels(
            load_conversation(conversation_id), path,
            margin=margin, min_solo_seconds=min_solo_seconds))
    return reports


def main(argv=None):
    """Compare HCRC mix files with the assumed channel map."""
    parser = argparse.ArgumentParser(description="Compare HCRC mix channels with solo word energy.")
    parser.add_argument("conversations", nargs="*", help="dialogue ids, such as q1ec1")
    parser.add_argument("--available", action="store_true",
                        help="check every mix file present in the signals directory")
    parser.add_argument("--signals", type=Path, help="directory of <id>.mix.wav files")
    parser.add_argument("--margin", type=float, default=DEFAULT_MARGIN)
    parser.add_argument("--min-solo-seconds", type=float, default=DEFAULT_MIN_SOLO_SECONDS)
    args = parser.parse_args(argv)
    if not args.available and not args.conversations:
        parser.error("give dialogue ids or --available")

    from dialogue_data.adapters.hcrc import HCRCAdapter
    adapter = HCRCAdapter()
    if args.available:
        signals = args.signals or (adapter.data_dir / "signals")
        conversation_ids = [path.name.removesuffix(".mix.wav") for path in available_mix_paths(signals)]
    else:
        signals = args.signals
        conversation_ids = list(args.conversations)
    failed = False
    for conversation_id in conversation_ids:
        conversation = adapter.load_conversation(conversation_id)
        if signals is not None:
            path = signals / f"{conversation_id}.mix.wav"
        else:
            path = adapter.audio_source(conversation_id).path
        report = check_speaker_channels(
            conversation, path, margin=args.margin, min_solo_seconds=args.min_solo_seconds)
        print(format_report(report))
        if report.agrees is not True:
            failed = True
    return 1 if failed else 0


def _require_map(assumed):
    if not assumed:
        raise ValueError("speaker channel map is empty")
    channels = []
    for speaker, channel in assumed.items():
        if isinstance(channel, bool) or not isinstance(channel, int) or channel < 0:
            raise ValueError(f"channel for {speaker} must be a non-negative integer")
        channels.append(channel)
    if len(set(channels)) != len(channels):
        raise ValueError("each speaker needs a distinct channel")
    return dict(assumed)


def _read_pcm16(path):
    with wave.open(str(path), "rb") as audio:
        channels, width, rate, nframes = (
            audio.getnchannels(), audio.getsampwidth(), audio.getframerate(), audio.getnframes())
        if width != 2 or channels < 1 or rate <= 0:
            raise ValueError("need 16-bit PCM with a positive sample rate")
        raw = audio.readframes(nframes)
    samples = array.array("h")
    samples.frombytes(raw)
    if len(samples) != nframes * channels:
        raise ValueError("wav frame count does not match the channel layout")
    return channels, rate, samples, nframes


def _channel_rms(samples, channels, rate, nframes, spans):
    sums = [0.0] * channels
    count = 0
    for start, end in spans:
        first = max(0, int(start * rate))
        last = min(nframes, int(math.ceil(end * rate)))
        for frame in range(first, last):
            base = frame * channels
            for channel in range(channels):
                value = samples[base + channel]
                sums[channel] += value * value
            count += 1
    if count == 0:
        return None
    return tuple(math.sqrt(total / count) for total in sums)


def _louder_channel(rms, margin):
    top = max(range(len(rms)), key=lambda index: rms[index])
    quiet = max((rms[index] for index in range(len(rms)) if index != top), default=0.0)
    if quiet == 0.0:
        return top if rms[top] > 0.0 else None
    if rms[top] / quiet < margin:
        return None
    return top


if __name__ == "__main__":
    sys.exit(main())
