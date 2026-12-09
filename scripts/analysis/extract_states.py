"""Hidden states of zero-shot Qwen2.5-Omni for linear probes (RQ2, proposal baseline B4).

    python scripts/analysis/extract_states.py --model-id Qwen/Qwen2.5-Omni-7B \
        --revision <40-char sha> --out runs/analysis/states_7b

For each clip it runs the audio_only prompt of the seven-tag config (padded
speaker-channel clip, no transcript, no context) through the Thinker once,
with no answer, and keeps two vectors per selected language-model layer:

- ``last``: the hidden state at the final prompt position, where the model
  is about to answer;
- ``audio``: the mean hidden state over the audio-token positions.

Train, eval and test use the original clips; test is also run on the
``pitch_flat_v1`` variant, so a probe trained on original audio can be scored
on the same clips with their pitch contour removed. Writes one
``<split>_<version>.npz`` per pass (float16 arrays [layers, clips, hidden],
plus sample ids and the layer indices). Labels are not used here.
"""

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from baselines.data import load_examples, split_records, with_variant  # noqa: E402
from baselines.prompts import build_request, load_config  # noqa: E402
from baselines.qwen_backend import QwenBackend  # noqa: E402
from finetune import FLAT_VARIANT  # noqa: E402

CONFIG = REPO / "baselines" / "configs" / "hcrc_native_seven_v1.json"


def audio_token_id(model, tokenizer):
    for owner in (model.config, getattr(model.config, "thinker_config", None)):
        for name in ("audio_token_id", "audio_token_index"):
            value = getattr(owner, name, None) if owner is not None else None
            if isinstance(value, int):
                return value
    return tokenizer.convert_tokens_to_ids("<|AUDIO|>")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--layer-step", type=int, default=4)
    parser.add_argument("--limit", type=int, help="first N clips per split (smoke test)")
    args = parser.parse_args(argv)

    import numpy as np
    import torch

    config = load_config(args.config)
    backend = QwenBackend(model_id=args.model_id, revision=args.revision)
    backend._ensure_loaded()
    model, tokenizer = backend._model, backend._processor.tokenizer
    audio_id = audio_token_id(model, tokenizer)
    args.out.mkdir(parents=True, exist_ok=True)
    summary = {"model_id": args.model_id, "revision": args.revision, "audio_token_id": audio_id,
               "condition": "audio_only", "config_id": config["config_id"], "passes": {}}

    for split in ("train", "eval", "test"):
        examples, _ = load_examples(split_records(split), context_words=config["context_policy"]["before"])
        examples = sorted(examples, key=lambda e: e.key)
        if args.limit:
            examples = examples[:args.limit]
        versions = [("original", None)] + ([("pitch_flat_v1", FLAT_VARIANT)] if split == "test" else [])
        for version, variant in versions:
            path = args.out / f"{split}_{version}.npz"
            if path.is_file():
                print(f"{path} exists, kept", flush=True)
                continue
            ids, last, pooled, failed = [], [], [], []
            layers = None
            started = time.perf_counter()
            for number, example in enumerate(examples, 1):
                source = with_variant(example, variant) if variant else example
                try:
                    request = build_request(source, "audio_only", config)
                    inputs = backend._inputs(request)
                    with torch.inference_mode():
                        output = model(**inputs, output_hidden_states=True, use_cache=False)
                except Exception as error:  # missing audio etc.: recorded, not dropped silently
                    failed.append({"sample_id": example.sample_id, "error": f"{type(error).__name__}: {error}"[:200]})
                    continue
                states = output.hidden_states
                if layers is None:
                    layers = sorted(set(range(0, len(states), args.layer_step)) | {len(states) - 1})
                mask = inputs["input_ids"][0] == audio_id
                last.append(torch.stack([states[k][0, -1] for k in layers]).float().cpu().numpy().astype(np.float16))
                if mask.any():
                    pooled.append(torch.stack([states[k][0, mask].mean(0) for k in layers])
                                  .float().cpu().numpy().astype(np.float16))
                else:
                    pooled.append(np.zeros_like(last[-1]))
                ids.append(example.sample_id)
                if number % 500 == 0:
                    rate = number / (time.perf_counter() - started)
                    print(f"{split}/{version}: {number}/{len(examples)} ({rate:.1f} clips/s)", flush=True)
            if not ids:
                summary["passes"][f"{split}_{version}"] = {"ok": 0, "failed": len(failed)}
                continue
            np.savez(path, sample_id=np.array(ids), layers=np.array(layers),
                     last=np.stack(last, axis=1), audio=np.stack(pooled, axis=1))
            (args.out / f"{split}_{version}_failed.json").write_text(json.dumps(failed, indent=1))
            summary["passes"][f"{split}_{version}"] = {"ok": len(ids), "failed": len(failed),
                                                       "seconds": round(time.perf_counter() - started, 1)}
            print(split, version, summary["passes"][f"{split}_{version}"], flush=True)
    summary["runtime"] = backend.runtime_info()
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
