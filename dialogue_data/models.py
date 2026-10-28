"""Shared records. All timestamps use seconds on the conversation timeline."""

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Word:
    id: str
    text: str
    start: float | None = None
    end: float | None = None


@dataclass
class Utterance:
    dialogue: str
    speaker: str
    id: str
    label: str  # Native annotation; never overwritten by label mapping.
    start: float | None
    end: float | None
    text: str
    words: list[Word] = field(default_factory=list)
    speaker_role: str | None = None
    source_index: int | None = None
    audio_source: str | None = None
    mapped_label: str | None = None
    metadata: dict = field(default_factory=dict)

    @property
    def role(self):
        return self.speaker_role or self.speaker


@dataclass
class AudioSource:
    id: str
    path: Path | None = None
    # Conversation time at the beginning of this recording.
    timeline_offset: float = 0.0
    speaker_channels: dict[str, int] = field(default_factory=dict)

    @property
    def available(self):
        return self.path is not None and self.path.is_file()


@dataclass
class Conversation:
    corpus: str
    id: str
    utterances: list[Utterance]
    speakers: dict[str, str | None] = field(default_factory=dict)
    audio_sources: dict[str, AudioSource] = field(default_factory=dict)
    label_set: str = ""
    label_descriptions: dict[str, str] = field(default_factory=dict)
    description: str = ""
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        ids = [utterance.id for utterance in self.utterances]
        if len(ids) != len(set(ids)):
            raise ValueError("utterance IDs must be unique within a conversation")
        if any(utterance.dialogue != self.id for utterance in self.utterances):
            raise ValueError("utterances must belong to their containing conversation")
        word_ids = [word.id for utterance in self.utterances for word in utterance.words]
        if len(word_ids) != len(set(word_ids)):
            raise ValueError("word IDs must be unique within a conversation")


@dataclass
class Example:
    corpus: str
    conversation_id: str
    target_id: str
    context_ids: list[str]
    selection: dict
    target_start: float | None
    target_end: float | None
    clip_start: float | None
    clip_end: float | None
    audio_source: str | None
    word_ids: list[str] = field(default_factory=list)
    anchor_word_ids: list[str] = field(default_factory=list)
    target_word: str | None = None
    provenance: dict = field(default_factory=dict)
