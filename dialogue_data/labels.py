"""Explicit, versioned label mappings; native annotations remain unchanged."""

import json
from dataclasses import dataclass, field, replace
from pathlib import Path

from .models import Conversation


def load_label_descriptions(path: Path, excluded=()):
    labels = json.loads(path.read_text())["labels"]
    return {name: details["description"] for name, details in labels.items()
            if name not in excluded}


@dataclass
class LabelMapping:
    name: str
    version: str
    labels: dict[str, str | None]
    descriptions: dict[str, str] = field(default_factory=dict)
    unknown: str = "error"

    def __post_init__(self):
        if self.unknown not in {"error", "exclude", "identity"}:
            raise ValueError("unknown policy must be error, exclude, or identity")

    def resolve(self, native_label):
        if native_label in self.labels:
            return self.labels[native_label]
        if self.unknown == "identity":
            return native_label
        if self.unknown == "exclude":
            return None
        raise ValueError(f"unmapped label {native_label!r} in {self.name}:{self.version}")

    def apply(self, conversation: Conversation):
        # Excluded utterances stay in context; only target eligibility changes.
        utterances = [replace(u, mapped_label=self.resolve(u.label))
                      for u in conversation.utterances]
        provenance = {"name": self.name, "version": self.version,
                      "unknown": self.unknown, "labels": dict(self.labels)}
        descriptions = {
            u.mapped_label: (conversation.label_descriptions.get(u.label, u.label)
                             if u.mapped_label == u.label else u.mapped_label)
            for u in utterances if u.mapped_label is not None
        }
        descriptions.update(self.descriptions)
        return replace(conversation, utterances=utterances,
                       metadata={**conversation.metadata, "label_mapping": provenance,
                                 "mapped_label_descriptions": descriptions})
