"""Synthetic fixture built with the shared ``export_conversation``.

Everything here is synthetic. Tones stand in for speech, so a run on this
fixture only checks that the pipeline works. It says nothing about HCRC data
or model quality. The layout matches what ``data_loader.download_instances``
writes: one export root per dialogue-act tag, then
``conversations/<conversation>/instance_N/``.
"""

import json
import math
import struct
import wave
from pathlib import Path

from data_writer import export_conversation
from dialogue_data.models import AudioSource, Conversation, Utterance, Word

FIXTURE_RATE = 16000
FIXTURE_DURATION = 9.0
FIXTURE_CONVERSATION = "fixture-conv"

# (speaker, id, native label, start, end, text). Labels are synthetic.
_UTTERANCES = [
    ("A", "u1", "inform", 0.0, 1.5, "the bridge is on the left"),
    ("B", "u2", "acknowledge", 1.6, 2.0, "okay"),
    ("A", "u3", "inform", 2.1, 3.7, "then go down past the well"),
    ("B", "u4", "query", 3.8, 4.6, "past the well"),
    ("A", "u5", "agree", 4.7, 5.1, "yeah"),
    ("A", "u6", "inform", 5.2, 7.0, "and stop at the fence"),
    ("B", "u7", "acknowledge", 7.1, 7.5, "right"),
    ("B", "u8", "agree", 7.6, 8.0, "yeah"),
]
FIXTURE_TARGET_LABELS = ["acknowledge", "agree", "query"]
MISSING_AUDIO_TARGET = "u7"


def _write_tone_recording(path):
    """Stereo 16-bit recording: speaker A tone on the left, B on the right."""
    frames = []
    for i in range(int(FIXTURE_DURATION * FIXTURE_RATE)):
        t = i / FIXTURE_RATE
        left = right = 0
        for speaker, _, _, start, end, _ in _UTTERANCES:
            if start <= t < end:
                value = int(8000 * math.sin(2 * math.pi * (220 if speaker == "A" else 330) * t))
                if speaker == "A":
                    left = value
                else:
                    right = value
        frames.append(struct.pack("<hh", left, right))
    with wave.open(str(path), "wb") as audio:
        audio.setnchannels(2)
        audio.setsampwidth(2)
        audio.setframerate(FIXTURE_RATE)
        audio.writeframes(b"".join(frames))


def _words(uid, text, start, end):
    """Evenly timed words; the first starts and the last ends on the utterance bounds."""
    parts = text.split()
    step = (end - start) / len(parts)
    return [Word(f"{uid}.w{i}", word, round(start + i * step, 6),
                 end if i == len(parts) - 1 else round(start + (i + 1) * step, 6))
            for i, word in enumerate(parts)]


def fixture_conversation(recording_path):
    utterances = [
        Utterance(FIXTURE_CONVERSATION, speaker, uid, label, start, end, text,
                  _words(uid, text, start, end), source_index=index, audio_source="mix")
        for index, (speaker, uid, label, start, end, text) in enumerate(_UTTERANCES)
    ]
    return Conversation(
        "synthetic", FIXTURE_CONVERSATION, utterances, speakers={"A": None, "B": None},
        audio_sources={"mix": AudioSource("mix", Path(recording_path))},
        label_set="fixture-native",
        label_descriptions={"inform": "States information", "acknowledge": "Shows the speaker heard",
                            "agree": "Agrees with the partner", "query": "Asks a question"},
        description="A synthetic two-speaker route-description conversation (fixture).")


def build_fixture(directory):
    """Write instance folders with target clips and word-window context files.

    The source recording is deleted after export (so there is no fallback), and
    one target clip is deleted so the run must report ``missing_audio``.
    Returns {"export_root", "directories", "conversations", "sample_count"};
    ``conversations`` is the lookup ``load_examples`` needs for this synthetic data.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    recording = directory / "source-recording.wav"
    _write_tone_recording(recording)
    conversation = fixture_conversation(recording)
    exports = directory / "exports"
    count = 0
    for label in FIXTURE_TARGET_LABELS:
        count += export_conversation(conversation, exports / label, labels=[label], save_audio=True)
    recording.unlink()
    directories = sorted(path.parent for path in exports.rglob("instance_*/instance_*.json")
                         if path.stem == path.parent.name)
    for instance in directories:
        record = json.loads((instance / f"{instance.name}.json").read_text())
        if record["move"] == MISSING_AUDIO_TARGET:
            (instance / record["audio"]).unlink()

    def conversations(conversation_id):
        if conversation_id != FIXTURE_CONVERSATION:
            raise KeyError(conversation_id)
        return conversation

    return {"export_root": exports, "directories": directories,
            "conversations": conversations, "sample_count": count}
