"""Build the prompts for the four conditions from one shared instruction.

| condition     | target input            | context input                      |
|---------------|-------------------------|------------------------------------|
| text_only     | target text             | none                               |
| text_context  | target text             | preceding words + speaker          |
| audio_only    | target-interval audio   | none                               |
| audio_context | target-interval audio   | same preceding text as above       |

The audio conditions do not get the target transcript. A request holds no
true labels, file paths, or other sample details beyond the speaker and, for
the text conditions, the target words.
"""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from . import CONDITIONS
from .audio_input import AudioInput, prepare_target_audio

PROMPT_VERSION = "zs_prompt_v2"
SYSTEM_PROMPT = "You are an expert annotator of dialogue acts in spoken conversations."
CONTEXT_POLICY = "preceding_words_v1"


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class Request:
    key: str  # label-free move key, for routing only; never placed in prompt text
    condition: str
    system_prompt: str
    user_prompt: str
    allowed_labels: tuple[str, ...]
    audio: AudioInput | None
    generation: dict

    def describe(self):
        """JSON-safe summary without audio bytes."""
        return {"condition": self.condition, "system_prompt": self.system_prompt,
                "user_prompt": self.user_prompt, "allowed_labels": list(self.allowed_labels),
                "audio": self.audio.describe() if self.audio else None,
                "generation": dict(self.generation)}


def load_config(path):
    path = Path(path)
    raw = path.read_bytes()
    config = json.loads(raw)
    validate_config(config)
    config = dict(config)
    config["_sha256"] = hashlib.sha256(raw).hexdigest()
    return config


def validate_config(config):
    for key in ("config_id", "prompt_version", "label_policy", "context_policy", "task_description"):
        if key not in config:
            raise ConfigError(f"config missing {key!r}")
    if config["prompt_version"] != PROMPT_VERSION:
        raise ConfigError(f"config prompt_version {config['prompt_version']!r} != code {PROMPT_VERSION!r}")
    labels = config["label_policy"].get("labels")
    if not isinstance(labels, dict) or not labels or not all(isinstance(v, str) for v in labels.values()):
        raise ConfigError("label_policy.labels must map label names to descriptions")
    policy = config["context_policy"]
    if policy.get("name") != CONTEXT_POLICY:
        raise ConfigError(f"unsupported context policy {policy.get('name')!r}")
    if policy.get("after", 0) != 0:
        raise ConfigError("following context is not part of this protocol")
    if not isinstance(policy.get("before"), int) or policy["before"] < 0:
        raise ConfigError("context_policy.before must be a nonnegative integer")


def allowed_labels(config):
    return tuple(config["label_policy"]["labels"])


def preceding_context(example, config):
    """Return the speaker runs for the preceding-word window.

    The target and any later words are left out. The loader already builds the
    window at ``context_policy.before`` words, so the runs are used whole.
    """
    if not config["context_policy"]["before"]:
        return []
    return [c for c in example.context if c.position == "before"]


def _label_block(config):
    lines = [f"- {name}: {description}" for name, description in config["label_policy"]["labels"].items()]
    return "\n".join(lines)


def _quote(text):
    return json.dumps(text, ensure_ascii=False)


def build_user_prompt(example, condition, config):
    if condition not in CONDITIONS:
        raise ConfigError(f"unknown condition {condition!r}")
    labels = allowed_labels(config)
    parts = [config["task_description"].strip(),
             "Classify the dialogue act of the target utterance using exactly one of these labels:\n"
             + _label_block(config)]
    if condition.endswith("_context"):
        context = preceding_context(example, config)
        if context:
            lines = "\n".join(f"{c.speaker}: {_quote(c.text)}" for c in context)
            parts.append("The last words spoken in the conversation before the target utterance "
                         f"(up to {config['context_policy']['before']} words, oldest first, grouped "
                         "by speaker as speaker: words):\n" + lines)
        else:
            parts.append("Words spoken before the target utterance: none "
                         "(the target is at the start of the conversation).")
    else:
        parts.append("No conversational context is provided.")
    if condition.startswith("text_"):
        parts.append(f"Target utterance (speaker {example.target_speaker}): {_quote(example.target_text)}")
    else:
        parts.append(f"Target utterance (speaker {example.target_speaker}): provided as the attached "
                     "audio recording of the target interval only. No transcript is provided. "
                     "The recording may contain overlapping speech from another speaker.")
    parts.append('Respond with only a JSON object of the form {"label": "<label>"}, where <label> '
                 "is exactly one of: " + ", ".join(labels) + ".")
    return "\n\n".join(parts)


def build_request(example, condition, config, audio_loader=prepare_target_audio):
    """Sanitized request. Audio conditions raise AudioInputError if target audio is unusable."""
    audio = audio_loader(example, config) if condition.startswith("audio_") else None
    return Request(example.move_key, condition, SYSTEM_PROMPT,
                   build_user_prompt(example, condition, config), allowed_labels(config),
                   audio, dict(config.get("generation", {})))


def prompt_template_sha256(config):
    """Hash of the rendered template structure using placeholder inputs."""
    from .data import AudioReference, BaselineExample, ContextUtterance
    placeholder = BaselineExample(
        "<sample>", "placeholder", "<corpus>", "<conv>", "<target>", "<speaker>", "<target text>",
        0.0, 1.0, (ContextUtterance("<c>", "<ctx speaker>", "<ctx text>", 0.0, 0.5, "before"),),
        AudioReference(None, None, None, None, None, 0.0, None))
    rendered = {c: build_user_prompt(placeholder, c, config) for c in CONDITIONS}
    rendered["system"] = SYSTEM_PROMPT
    return hashlib.sha256(json.dumps(rendered, sort_keys=True).encode("utf-8")).hexdigest()
