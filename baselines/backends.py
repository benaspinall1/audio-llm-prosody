"""Backends take a request and return the model's text.

A backend has ``generate(request) -> str`` and ``describe() -> dict``.
``FakeBackend`` is deterministic and sees only the request, not true labels.
Its outputs are synthetic and shouldn't be taken as actual results.
"""

import hashlib
import json


class FakeBackend:
    name = "fake"
    real_model = False

    def __init__(self, forced=None):
        """``forced`` maps sample_id -> behaviour for every condition, or
        (sample_id, condition) -> behaviour. Behaviours: "malformed", "unknown_label",
        "empty", "raise", "duplicate_key", "extra_key"."""
        self.forced = dict(forced or {})
        self.calls = []

    def describe(self):
        return {"backend": self.name, "real_model": False, "model_id": None, "revision": None,
                "behaviour": "label = allowed_labels[sha256(sample_id|condition) mod n]",
                "forced_failures": {(k if isinstance(k, str) else "|".join(k)): v
                                    for k, v in sorted(self.forced.items(), key=str)}}

    def generate(self, request):
        self.calls.append(request)
        behaviour = self.forced.get((request.sample_id, request.condition),
                                    self.forced.get(request.sample_id))
        if behaviour == "raise":
            raise RuntimeError("forced fake backend failure")
        if behaviour == "malformed":
            return '{"label": '
        if behaviour == "empty":
            return ""
        if behaviour == "unknown_label":
            return json.dumps({"label": "not_a_label"})
        digest = hashlib.sha256(f"{request.sample_id}|{request.condition}".encode()).digest()
        label = request.allowed_labels[int.from_bytes(digest[:4], "big") % len(request.allowed_labels)]
        if behaviour == "duplicate_key":
            return f'{{"label": "{label}", "label": "{label}"}}'
        if behaviour == "extra_key":
            return json.dumps({"label": label, "reason": "x"})
        return json.dumps({"label": label})
