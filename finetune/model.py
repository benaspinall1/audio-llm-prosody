"""Qwen2.5-Omni-3B Thinker with LoRA on the language model and a prosody token adapter.

The model sees three streams (proposal Figure 1):

- the prompt from ``baselines.prompts`` as text tokens (instructions, labels,
  and the preceding words for the ``*_context`` conditions);
- the target clip through the frozen audio encoder as audio tokens;
- eight prosody tokens right after the audio tokens. A placeholder token
  ``<|prosody|>`` is written into the prompt eight times. A forward hook on
  the input embedding swaps those positions for the adapter's output, which
  is computed from speaker-normalized log-F0, voicing, energy and duration.

Only the LoRA weights (rank 16, alpha 32, attention and MLP projections of the
language model) and the adapter are trained. The audio encoder, projector
and vision tower stay frozen.

Imports of torch, transformers and peft are inside functions, so the rest of
the repository and its tests do not need them.
"""

import json
import math
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from baselines.qwen_backend import (DEFAULT_MODEL_ID, DEFAULT_REVISION, MODEL_SAMPLE_RATE,
                                    build_messages as baseline_messages, wav_to_mono_float)
from .data import move_from_sample_id, speaker_key
from .prosody import FEATURE_DIM, read_wav, stats_for
from .prosody import features as prosody_features

PROSODY_TOKEN = "<|prosody|>"
N_PROSODY_TOKENS = 8
LORA_TARGETS = (r"^model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)"
                r"|mlp\.(gate_proj|up_proj|down_proj))$")
CHECKPOINT_META = "finetune_config.json"
ADAPTER_WEIGHTS = "prosody_adapter.pt"
STATS_FILE = "speaker_stats.json"
IGNORE = -100


def build_messages(request, use_prosody):
    """The baseline's chat messages, with the prosody placeholders right after the audio."""
    messages = baseline_messages(request)
    if use_prosody and request.audio is not None:
        user = messages[1]["content"]
        position = next(i for i, part in enumerate(user) if part["type"] == "audio") + 1
        user.insert(position, {"type": "text", "text": PROSODY_TOKEN * N_PROSODY_TOKENS})
    return messages


def response_text(label):
    """The training target, in exactly the format ``baselines.runner.parse_prediction`` accepts."""
    return json.dumps({"label": label}) + "<|im_end|>"


def _make_adapter_class():
    import torch
    from torch import nn

    class ProsodyAdapter(nn.Module):
        """Frame features (B, T, F) -> N soft tokens (B, N, hidden). About 1M parameters at width 256."""

        def __init__(self, hidden_size, embedding_rms, feature_dim=FEATURE_DIM, width=256,
                     n_tokens=N_PROSODY_TOKENS):
            super().__init__()
            self.n_tokens = n_tokens
            self.conv = nn.Sequential(
                nn.Conv1d(feature_dim, width, kernel_size=5, padding=2), nn.GELU(),
                nn.Conv1d(width, width, kernel_size=5, padding=2), nn.GELU())
            self.mlp = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, hidden_size))
            self.norm = nn.LayerNorm(hidden_size, elementwise_affine=False)
            # Output at the scale of the text embeddings, behind a gate that starts closed: at
            # step 0 the model sees only the neutral placeholder embedding (ProsodyInjector), so
            # the untrained adapter cannot push it off its normal answers. Random full-scale
            # vectors did exactly that in the first smoke run (garbled audio-condition answers).
            self.register_buffer("rms", torch.tensor(float(embedding_rms)))
            self.gate = nn.Parameter(torch.zeros(()))

        def forward(self, frames, lengths):
            hidden = self.conv(frames.transpose(1, 2))  # (B, width, T)
            pooled = torch.stack([nn.functional.adaptive_avg_pool1d(hidden[i:i + 1, :, :int(n)],
                                                                    self.n_tokens)[0]
                                  for i, n in enumerate(lengths)])  # (B, width, N)
            return self.norm(self.mlp(pooled.transpose(1, 2))) * self.rms * torch.tanh(self.gate)

    return ProsodyAdapter


class ProsodyInjector:
    """Forward hook on the input embedding that writes the adapter output over the placeholders.

    Set ``pending`` to (frames, lengths) before a forward or generate call that
    has placeholders. Calls without placeholders (later decoding steps, or a
    model without the adapter) pass through untouched.
    """

    def __init__(self, embedding, adapter, token_id):
        self.adapter, self.token_id, self.pending = adapter, token_id, None
        # Neutral base for the placeholders: the mean of the trained vocabulary's embeddings. The
        # placeholder's own row was never trained, and the row is left untouched because the
        # input and output embeddings can be tied.
        with_rows = min(token_id, embedding.num_embeddings)
        self.base = embedding.weight.detach()[:with_rows].float().mean(dim=0)
        self.handle = embedding.register_forward_hook(self._hook)

    def _hook(self, _module, args, output):
        ids = args[0]
        mask = ids == self.token_id
        if not bool(mask.any()):
            return output
        if self.pending is None:
            raise RuntimeError("prosody placeholders in the input but no prosody features were set")
        counts = mask.sum(dim=1)
        if bool((counts != N_PROSODY_TOKENS).any()):
            raise RuntimeError(f"each row needs {N_PROSODY_TOKENS} prosody placeholders, got {counts.tolist()}")
        frames, lengths = self.pending
        tokens = self.adapter(frames, lengths) + self.base.to(frames.device)
        output = output.clone()
        output[mask] = tokens.to(output.dtype).reshape(-1, output.shape[-1])
        return output


@dataclass
class Bundle:
    processor: object
    model: object
    adapter: object | None
    injector: ProsodyInjector | None
    speaker_stats: dict | None
    meta: dict = field(default_factory=dict)

    @property
    def use_prosody(self):
        return self.adapter is not None

    @property
    def device(self):
        return self.model.device


def load(model_id=DEFAULT_MODEL_ID, revision=DEFAULT_REVISION, *, use_prosody=True, checkpoint=None,
         trainable=False, lora_rank=16, lora_alpha=32, lora_dropout=0.05, speaker_stats=None,
         device="cuda", dtype="bfloat16", local_files_only=True, gradient_checkpointing=False):
    """Load the Thinker, add LoRA (new, or from ``checkpoint``) and the prosody adapter.

    With ``checkpoint``, ``use_prosody``, the speaker stats and the LoRA
    settings come from the checkpoint's ``finetune_config.json``.
    """
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration

    meta = {}
    if checkpoint is not None:
        checkpoint = Path(checkpoint)
        meta = json.loads((checkpoint / CHECKPOINT_META).read_text())
        model_id, revision = meta["model_id"], meta["revision"]
        use_prosody = meta["use_prosody"]
        if use_prosody:
            speaker_stats = json.loads((checkpoint / STATS_FILE).read_text())
    if use_prosody and speaker_stats is None:
        raise ValueError("the prosody adapter needs speaker stats")

    common = {"revision": revision, "local_files_only": local_files_only}
    processor = Qwen2_5OmniProcessor.from_pretrained(model_id, **common)
    model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        model_id, dtype=getattr(torch, dtype), device_map=device, attn_implementation="sdpa", **common)
    model.requires_grad_(False)
    tokenizer = processor.tokenizer
    tokenizer.padding_side = "right"

    adapter = injector = None
    if use_prosody:
        # add_tokens(special_tokens=True) keeps the tokenizer's existing special tokens on every
        # transformers version; add_special_tokens' replace_* keyword was removed in 5.x.
        tokenizer.add_tokens([PROSODY_TOKEN], special_tokens=True)
        token_id = tokenizer.convert_tokens_to_ids(PROSODY_TOKEN)
        embedding = model.get_input_embeddings()
        if token_id >= embedding.num_embeddings:
            model.resize_token_embeddings(token_id + 1)
            embedding = model.get_input_embeddings()
            with torch.no_grad():
                embedding.weight[token_id].zero_()
        rms = embedding.weight.detach().float().pow(2).mean().sqrt().item()
        adapter = _make_adapter_class()(model.config.get_text_config().hidden_size, rms).to(model.device)
        if checkpoint is not None:
            adapter.load_state_dict(torch.load(checkpoint / ADAPTER_WEIGHTS, map_location=model.device))
        adapter.requires_grad_(trainable)
        injector = ProsodyInjector(embedding, adapter, token_id)

    if gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if checkpoint is not None:
        model = PeftModel.from_pretrained(model, checkpoint, is_trainable=trainable)
    else:
        model = get_peft_model(model, LoraConfig(r=lora_rank, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
                                                 target_modules=LORA_TARGETS, bias="none"))
    _check_trainable(model, trainable)
    model.train(trainable)
    if adapter is not None:
        adapter.train(trainable)
    return Bundle(processor, model, adapter, injector, speaker_stats, meta)


def _check_trainable(model, trainable):
    names = [name for name, p in model.named_parameters() if p.requires_grad]
    if trainable and not names:
        raise RuntimeError("no LoRA parameters were created; check LORA_TARGETS against the model")
    stray = [n for n in names if "lora_" not in n]
    if stray:
        raise RuntimeError(f"unexpected trainable parameters: {stray[:5]}")
    lora_modules = {n.split(".lora_")[0] for n in names}
    if any("audio_tower" in n or "visual" in n for n in lora_modules):
        raise RuntimeError("LoRA reached the audio or vision tower")


def trainable_parameters(bundle):
    params = [p for p in bundle.model.parameters() if p.requires_grad]
    adapter = [p for p in bundle.adapter.parameters()] if bundle.adapter is not None else []
    return params, adapter


def _frames(bundle, requests):
    """Prosody features for each request's target audio, padded to (B, T, F)."""
    import numpy as np
    import torch

    tables = []
    for request in requests:
        samples, rate, _ = read_wav(request.audio.wav_bytes)
        # request.key is the label-free move key, corpus:conversation:move (baselines/prompts.py).
        stats = stats_for(bundle.speaker_stats, speaker_key(move_from_sample_id(request.key)))
        tables.append(prosody_features(samples, rate, stats))
    lengths = [len(t) for t in tables]
    padded = np.zeros((len(tables), max(lengths), FEATURE_DIM), dtype=np.float32)
    for i, table in enumerate(tables):
        padded[i, :len(table)] = table
    return torch.from_numpy(padded).to(bundle.device), lengths


def encode(bundle, requests, labels=None):
    """Tokenize requests (and, for training, the label responses) into one padded batch.

    Returns (inputs, target_mask). ``target_mask`` marks the response tokens
    (None when ``labels`` is None). Also sets the prosody features on the injector.
    """
    import torch

    processor = bundle.processor
    texts = [processor.apply_chat_template(build_messages(r, bundle.use_prosody), add_generation_prompt=True,
                                           tokenize=False) for r in requests]
    responses = None
    if labels is not None:
        responses = [response_text(label) for label in labels]
        texts = [t + r for t, r in zip(texts, responses)]
    kwargs = {"text": texts, "return_tensors": "pt", "padding": True}
    audio = [r.audio for r in requests]
    if any(a is not None for a in audio):
        if not all(a is not None for a in audio):
            raise ValueError("a batch must be all-audio or all-text")
        kwargs["audio"] = [wav_to_mono_float(a.wav_bytes) for a in audio]
        kwargs["sampling_rate"] = MODEL_SAMPLE_RATE
    inputs = processor(**kwargs).to(bundle.device)
    if "input_features" in inputs:
        inputs["input_features"] = inputs["input_features"].to(bundle.model.dtype)
    if bundle.injector is not None:
        bundle.injector.pending = _frames(bundle, requests) if audio[0] is not None else None
    if responses is None:
        return inputs, None
    target = torch.zeros_like(inputs["input_ids"], dtype=torch.bool)
    # The Omni processor pads on the left whatever the tokenizer says, so find each row's last
    # real token from the attention mask rather than assuming right padding.
    for row, response in enumerate(responses):
        ids = processor.tokenizer(response, add_special_tokens=False)["input_ids"]
        end = int(inputs["attention_mask"][row].nonzero().max()) + 1
        actual = inputs["input_ids"][row, end - len(ids):end].tolist()
        if actual != ids:
            raise RuntimeError("the response did not tokenize the same inside the prompt")
        target[row, end - len(ids):end] = True
    return inputs, target


def sequence_logps(bundle, inputs, target):
    """Sum of log-probabilities of the target tokens per row, and the token counts."""
    import torch

    logits = bundle.model(**inputs, use_cache=False).logits[:, :-1]
    mask = target[:, 1:]
    ids = inputs["input_ids"][:, 1:][mask]
    picked = logits[mask].float().log_softmax(dim=-1).gather(1, ids[:, None])[:, 0]
    rows = mask.nonzero()[:, 0]
    sums = torch.zeros(mask.shape[0], device=picked.device).index_add(0, rows, picked)
    return sums, mask.sum(dim=1)


def score_labels_full(bundle, request):
    """``score_labels`` without the KV cache: the prompt is run once per candidate in one
    batch. Slower (about 7x); kept as the reference the cached version is checked against."""
    import torch

    labels = list(request.allowed_labels)
    inputs, target = encode(bundle, [request] * len(labels), labels)
    with torch.no_grad():
        sums, _ = sequence_logps(bundle, inputs, target)
    return {label: round(float(total), 6) for label, total in zip(labels, sums.tolist())}


def score_labels(bundle, request):
    """{label: log-prob} of each allowed answer, teacher-forced after the prompt.

    The same scoring as ``baselines.qwen_backend.QwenBackend.score_labels``: each
    candidate is ``{"label": "<label>"}`` followed by ``<|im_end|>`` and its score is
    the sum of those tokens' log-probs; the argmax is the answer. As there, the prompt
    (audio and prosody tokens included) runs once, its KV cache is repeated for the
    candidates, and the candidates are scored in one right-padded batch.
    """
    import torch

    labels = list(request.allowed_labels)
    tokenizer = bundle.processor.tokenizer
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else \
        tokenizer.convert_tokens_to_ids("<|im_end|>")
    inputs, _ = encode(bundle, [request])  # sets the prosody features for this one prompt
    prompt = inputs["input_ids"]
    answers = [tokenizer(response_text(label), add_special_tokens=False)["input_ids"] for label in labels]
    n, p, width = len(labels), prompt.shape[1], max(len(a) for a in answers)
    ids = torch.full((n, width), pad, dtype=prompt.dtype, device=prompt.device)
    mask = torch.zeros((n, width), dtype=torch.long, device=prompt.device)
    for row, answer in enumerate(answers):
        ids[row, :len(answer)] = torch.tensor(answer, dtype=prompt.dtype, device=prompt.device)
        mask[row, :len(answer)] = 1
    model = bundle.model
    with torch.inference_mode():
        prefill = model(**inputs, use_cache=True)
        first = torch.log_softmax(prefill.logits[0, -1].float(), dim=-1)
        cache = prefill.past_key_values
        cache.batch_repeat_interleave(n)
        # Text after the prompt has the same position on all three M-RoPE axes: its index plus
        # the offset the prefill computed (the audio tokens shift it).
        thinker = model.get_base_model() if hasattr(model, "get_base_model") else model
        delta = thinker.rope_deltas.reshape(-1)[0]
        positions = (torch.arange(p, p + width, device=prompt.device) + delta).view(1, 1, width)
        positions = positions.expand(3, n, width)
        attention = torch.cat([torch.ones((n, p), dtype=torch.long, device=prompt.device), mask], dim=1)
        rest = model(input_ids=ids, attention_mask=attention, position_ids=positions,
                     past_key_values=cache, use_cache=True).logits.float()
    logprobs = torch.cat([first.expand(n, 1, -1), torch.log_softmax(rest[:, :-1], dim=-1)], dim=1)
    picked = logprobs.gather(-1, ids.unsqueeze(-1)).squeeze(-1) * mask
    return {label: round(float(total), 6) for label, total in zip(labels, picked.sum(dim=1).tolist())}


def generate(bundle, request, max_new_tokens=20):
    """Greedy decoding for one request, as the baseline backend does it."""
    import torch

    tokenizer = bundle.processor.tokenizer
    stop = tokenizer.convert_tokens_to_ids("<|im_end|>")
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else stop
    inputs, _ = encode(bundle, [request])
    with torch.no_grad():
        output = bundle.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                       eos_token_id=[stop], pad_token_id=pad)
    prompt = inputs["input_ids"].shape[1]
    return bundle.processor.batch_decode(output[:, prompt:], skip_special_tokens=True,
                                         clean_up_tokenization_spaces=False)[0]


def save(bundle, directory, meta):
    """Write LoRA weights, adapter weights, speaker stats and ``finetune_config.json``."""
    import torch

    directory = Path(directory)
    tmp = directory.with_name(directory.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    bundle.model.save_pretrained(tmp)
    if bundle.adapter is not None:
        torch.save(bundle.adapter.state_dict(), tmp / ADAPTER_WEIGHTS)
        (tmp / STATS_FILE).write_text(json.dumps(bundle.speaker_stats) + "\n")
    (tmp / CHECKPOINT_META).write_text(json.dumps(meta, indent=2) + "\n")
    if directory.exists():
        shutil.rmtree(directory)
    tmp.rename(directory)


def lr_lambda(warmup, total):
    """Linear warmup, then cosine decay to 10%."""
    def schedule(step):
        if step < warmup:
            return (step + 1) / max(1, warmup)
        progress = (step - warmup) / max(1, total - warmup)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
    return schedule
