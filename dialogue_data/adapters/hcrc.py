"""HCRC NXT XML parsing, adapted from the original maptask_align loader.

The mix file is stereo. The pipeline uses channel 0 for the giver and
channel 1 for the follower. ``audio_source`` copies that map and does not
open the wav file. Compare a recording with ``dialogue_data.channel_map``.
See ``docs/hcrc_channels.md``.
"""

import re
import xml.etree.ElementTree as ET
from pathlib import Path

from ..channel_map import ASSUMED_SPEAKER_CHANNELS
from ..labels import load_label_descriptions
from ..models import AudioSource, Conversation, Utterance, Word

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "hcrcmaptask.nxtformatv2-1/maptaskv2-1/Data"
LABELS_FILE = ROOT / "hcrc" / "maptask_move_labels.json"
SPEAKERS = {"g": "giver", "f": "follower"}
HREF_RE = re.compile(r"#id\(([^)]+)\)(?:\.\.id\(([^)]+)\))?")
DESCRIPTION = ("HCRC Map Task: an instruction giver describes a route on a map to an "
               "instruction follower, who cannot see the giver's map.")


def _local(tag):
    return tag.rsplit("}", 1)[-1]


def _load_timed_units(dialogue, speaker, data_dir):
    """Return all timed elements (words, silences, noises) in file order, and an id -> index map."""
    path = data_dir / "timed-units" / f"{dialogue}.{speaker}.timed-units.xml"
    units = []
    for el in ET.parse(path).getroot():
        units.append((_local(el.tag), el.get("id"), float(el.get("start")), float(el.get("end")), (el.text or "").strip()))
    return units, {u[1]: i for i, u in enumerate(units)}


def _load_speaker_moves(dialogue, speaker, data_dir):
    units, index = _load_timed_units(dialogue, speaker, data_dir)
    path = data_dir / "moves" / f"{dialogue}.{speaker}.moves.xml"
    moves = []
    for source_index, el in enumerate(ET.parse(path).getroot()):
        if _local(el.tag) != "move":
            continue
        words = []
        span = []
        for child in el:
            m = HREF_RE.search(child.get("href", ""))
            if not m:
                continue
            first, last = m.group(1), m.group(2) or m.group(1)
            for kind, uid, start, end, text in units[index[first]:index[last] + 1]:
                span.append((start, end))
                if kind == "tu":
                    words.append(Word(uid, text, start, end))
        if not span:
            continue
        timed = [(w.start, w.end) for w in words] or span
        moves.append(Utterance(
            dialogue=dialogue,
            speaker=speaker,
            id=el.get("id"),
            label=el.get("label", ""),
            start=min(s for s, _ in timed),
            end=max(e for _, e in timed),
            text=" ".join(w.text for w in words),
            words=words,
            speaker_role=SPEAKERS[speaker],
            source_index=source_index,
            audio_source="main",
            metadata={key: value for key, value in el.attrib.items() if key not in {"id", "label"}},
        ))
    return moves


class HCRCAdapter:
    def __init__(self, data_dir=DATA_DIR, labels_file=LABELS_FILE):
        self.data_dir = Path(data_dir)
        self.labels_file = Path(labels_file)

    def list_conversations(self):
        return sorted({p.name.split(".")[0]
                       for p in (self.data_dir / "moves").glob("*.moves.xml")})

    def audio_source(self, conversation_id):
        """Return the stereo mix path and the speaker channel map.

        The map sends the giver to channel 0 and the follower to channel 1.
        This method does not open the wav file.
        """
        return AudioSource(
            "main",
            self.data_dir / "signals" / f"{conversation_id}.mix.wav",
            speaker_channels=dict(ASSUMED_SPEAKER_CHANNELS),
        )

    def load_conversation(self, conversation_id):
        moves = []
        for speaker in SPEAKERS:
            moves.extend(_load_speaker_moves(conversation_id, speaker, self.data_dir))
        moves.sort(key=lambda move: (move.start, move.end))
        return Conversation(
            corpus="hcrc", id=conversation_id, utterances=moves,
            speakers=dict(SPEAKERS), audio_sources={"main": self.audio_source(conversation_id)},
            label_set="hcrc-moves", label_descriptions=load_label_descriptions(self.labels_file),
            description=DESCRIPTION,
            metadata={"ordering": "start_then_end", "source_root": str(self.data_dir)},
        )

    def ensure_audio(self, conversation_id, download=False):
        source = self.audio_source(conversation_id)
        if not source.available and download:
            from hcrc.download_maptask import download as fetch
            source.path.parent.mkdir(parents=True, exist_ok=True)
            fetch(source.path.name, source.path.parent, overwrite=False)
        return source.available
