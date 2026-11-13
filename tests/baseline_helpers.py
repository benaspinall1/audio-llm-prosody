"""Shared setup for the baseline tests: a synthetic export in the data loader's layout."""

import array
import io
import json
import struct
import wave
from pathlib import Path

from baselines.data import load_examples
from data_writer import export_conversation
from tests.helpers import conversation

RATE = 100
NATIVE_LABELS = ("question", "answer", "ack")  # true labels of tests.helpers.conversation()


def write_indexed_wav(path, frames=600, rate=RATE):
    """Stereo 16-bit WAV whose left sample equals its frame index."""
    with wave.open(str(path), "wb") as audio:
        audio.setnchannels(2)
        audio.setsampwidth(2)
        audio.setframerate(rate)
        audio.writeframes(b"".join(struct.pack("<hh", i, -i) for i in range(frames)))


def left_samples(wav_bytes):
    with wave.open(io.BytesIO(wav_bytes), "rb") as audio:
        samples = array.array("h", audio.readframes(audio.getnframes()))
    return list(samples[0::2])


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]


def export_synthetic(tmp, root="exports", offset=0.0):
    """Export tests.helpers.conversation() one tag at a time, as download_instances does.

    Returns (directories, conversations, recording): instance folders, the
    conversation lookup for load_examples, and the source recording path.
    Utterances: A "are you sure" 0-3 s, B "yes" 1-2 s (target/yes), A "okay" 4-5 s.
    """
    conv = conversation()
    recording = Path(tmp) / "recording.wav"
    write_indexed_wav(recording)
    conv.audio_sources["recording"].path = recording
    conv.audio_sources["recording"].timeline_offset = offset
    out = Path(tmp) / root
    for label in NATIVE_LABELS:
        export_conversation(conv, out / label, labels=[label], save_audio=True)
    directories = sorted(p.parent for p in out.rglob("instance_*/instance_*.json")
                         if p.stem == p.parent.name)

    def conversations(conversation_id):
        if conversation_id != conv.id:
            raise KeyError(conversation_id)
        return conv

    return directories, conversations, recording


def synthetic_examples(tmp, root="exports", offset=0.0, keep_source=True, context_words=8):
    directories, conversations, recording = export_synthetic(tmp, root, offset)
    if not keep_source:
        recording.unlink()
    examples, info = load_examples(directories, context_words=context_words, conversations=conversations)
    return {e.target_id: e for e in examples}, info


def record_directories(directories):
    """Map each move id to its instance folder."""
    return {json.loads((d / f"{d.name}.json").read_text())["move"]: d for d in directories}


def rewrite_record(directory, change):
    path = Path(directory) / f"{Path(directory).name}.json"
    record = json.loads(path.read_text())
    change(record)
    path.write_text(json.dumps(record, indent=2) + "\n")
