"""A fine-tuned checkpoint as a ``python -m baselines`` backend.

    python -m baselines --backend finetuned --checkpoint runs/<run>/best --split test \\
        --config baselines/configs/hcrc_native_proposed_v1.json --conditions all --output runs/<eval>

The runner, prompts, parsing and output files are the baselines' own, so the
predictions line up row for row with the zero-shot runs.
"""

import json
import re
from pathlib import Path


class FinetunedBackend:
    name = "finetuned"
    real_model = True
    model_class = "Qwen2_5OmniThinkerForConditionalGeneration + LoRA + prosody adapter"

    def __init__(self, checkpoint, device="cuda", dtype="bfloat16"):
        from .model import CHECKPOINT_META
        self.checkpoint = Path(checkpoint)
        self.meta = json.loads((self.checkpoint / CHECKPOINT_META).read_text())
        self.device, self.dtype = device, dtype
        run = re.sub(r"[^a-z0-9]+", "", self.meta.get("run_name", "run").lower())
        self.experiment_prefix = f"qwen25omni3b_ft_{run}_{self.checkpoint.name}"
        self._bundle = None
        # When True the runner calls score_labels() instead of generate() (--score-labels).
        self.label_scoring = False

    def describe(self):
        return {"backend": self.name, "real_model": self.real_model, "model_id": self.meta["model_id"],
                "revision": self.meta["revision"], "model_class": self.model_class,
                "checkpoint": str(self.checkpoint), "finetune": self.meta, "dtype": self.dtype,
                "device": self.device,
                "decoding": ("label scoring: the sum of each allowed answer's teacher-forced token "
                             "log-probs; the answer is the argmax") if self.label_scoring else
                            "greedy (do_sample=False); stop at <|im_end|>"}

    def runtime_info(self):
        try:
            import torch
            if self._bundle is not None and torch.cuda.is_available():
                return {"torch": torch.__version__,
                        "cuda_max_memory_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3)}
        except ImportError:
            pass
        return {}

    def _loaded(self):
        from .model import load
        if self._bundle is None:
            self._bundle = load(checkpoint=self.checkpoint, trainable=False, device=self.device, dtype=self.dtype)
        return self._bundle

    def generate(self, request):
        from .model import generate
        return generate(self._loaded(), request, request.generation.get("max_new_tokens", 20))

    def score_labels(self, request):
        """{label: log-prob} for ``--score-labels``, scored like the zero-shot QwenBackend."""
        from .model import score_labels
        return score_labels(self._loaded(), request)
