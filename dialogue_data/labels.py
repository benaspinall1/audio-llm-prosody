"""Explicit, versioned label mappings; native annotations remain unchanged."""

import json
from dataclasses import dataclass, field, replace
from pathlib import Path

from .models import Conversation


def load_label_descriptions(path: Path, excluded=()):
    labels = json.loads(path.read_text())["labels"]
    return {name: details["description"] for name, details in labels.items()
            if name not in excluded}


# This is the label mapping we agreed on. HCRC move tags become class
# indices for training and scoring. Alphabetical, starting at 0.
LABEL_INDEX = Path(__file__).resolve().parents[1] / "hcrc" / "label_index.json"


def load_label_index(path=None):
    """The mapping we agreed on, tag to class index."""
    stored = json.loads(Path(LABEL_INDEX if path is None else path).read_text())
    labels = stored.get("labels") if isinstance(stored, dict) else None
    if not isinstance(labels, dict) or not labels:
        raise ValueError("label index must map each move tag to an integer")
    table = {}
    for name, index in labels.items():
        if isinstance(index, bool) or not isinstance(index, int):
            raise ValueError(f"{name} must map to an integer")
        table[name] = index
    return table


def class_index(true_label, table=None):
    """Class index for one move tag."""
    labels = load_label_index() if table is None else table
    try:
        return labels[true_label]
    except KeyError:
        raise ValueError(f"no class index for {true_label!r}") from None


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
