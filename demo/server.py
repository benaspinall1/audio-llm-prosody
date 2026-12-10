"""Demo server: zero-shot 3B, E6, E7 and E8 scoring the demo clips live, behind a small web page.

Audio conditions compare zero-shot 3B, E7 and E8 on original, pitch-flattened and transplanted audio;
text conditions compare zero-shot 3B and E6 (text-only LoRA) on the transcript.

Runs on a Sol GPU node (scripts/sol/demo.sbatch) and is reached through an SSH tunnel
(demo/connect.sh). Requests are built exactly as in the paper's runs (baselines.prompts.build_request
with the seven-tag config), so a live score matches the stored one up to GPU nondeterminism.

    python -m demo.server --port 8765                 # on Sol, from the repository root
    python3 -m demo.server --stored --port 8766        # any laptop: stored scores and bundled audio
"""
import argparse
import json
import math
import re
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
CLIPS = json.loads((HERE / "clips.json").read_text())
BY_ID = {c["sample_id"]: c for c in CLIPS["clips"]}
# Stored mode: the exact wavs the models receive and the preceding words, fetched once from the live
# server (demo/audio/<move>/<variant>.wav, demo/contexts.json). Map Task audio, CC BY-NC-SA 2.5.
AUDIO_DIR = HERE / "audio"
CONTEXTS = json.loads((HERE / "contexts.json").read_text()) if (HERE / "contexts.json").exists() else {}


def stored_audio(sample_id, variant):
    path = AUDIO_DIR / re.sub(r"[^A-Za-z0-9.]+", "_", sample_id.split("/")[1]) / f"{variant}.wav"
    return path.read_bytes() if path.exists() else None
MODEL_NAMES = {"zeroshot": "Zero-shot 3B", "e6": "E6 text-only LoRA", "e7": "E7 standard LoRA",
               "e8": "E8 matched LoRA"}
AUDIO = set(CLIPS["audio_conditions"])


def models_for(condition):
    return CLIPS["models"]["audio" if condition in AUDIO else "text"]


def variants_for(condition):
    return CLIPS["variants"] if condition in AUDIO else ["original"]


def softmax(logps):
    top = max(logps.values())
    exp = {k: math.exp(v - top) for k, v in logps.items()}
    total = sum(exp.values())
    return {k: v / total for k, v in exp.items()}


def calibrated(logps, condition):
    """Zero-shot meannorm, as in the paper: each tag's probability over its training mean, renormalized."""
    mean = CLIPS["zeroshot_calibration"][condition]
    p = {k: v / mean[k] for k, v in softmax(logps).items()}
    total = sum(p.values())
    return {k: v / total for k, v in p.items()}


def summary(model, logps, condition):
    probs = calibrated(logps, condition) if model == "zeroshot" else softmax(logps)
    return {"probs": probs, "answer": max(probs, key=probs.get)}


class Live:
    """The four models and the demo clips' examples, loaded once; scoring is serialized."""

    def __init__(self, args):
        from baselines.data import load_examples, split_records
        from baselines.prompts import load_config
        from baselines.qwen_backend import QwenBackend
        from finetune.backend import FinetunedBackend

        self.config = load_config(args.config)
        wanted = set(BY_ID)
        root = args.data_root or ROOT
        splits = args.splits_dir or (root / "exports" / "splits" if args.data_root else None)
        records = [r for r in split_records("test", splits, repo_root=root) if r["sample_id"] in wanted]
        examples, _ = load_examples(records, context_words=self.config["context_policy"]["before"])
        self.examples = {e.sample_id: e for e in examples}
        missing = wanted - set(self.examples)
        if missing:
            print(f"warning: {len(missing)} demo clips are not in this split: {sorted(missing)[:3]}")
        self.backends = {"zeroshot": QwenBackend(device=args.device),
                         "e6": FinetunedBackend(args.e6, device=args.device),
                         "e7": FinetunedBackend(args.e7, device=args.device),
                         "e8": FinetunedBackend(args.e8, device=args.device)}
        self.lock = threading.Lock()
        started = time.time()
        for name, backend in self.backends.items():  # load now, not on the first click
            print(f"loading {name} ...", flush=True)
            backend._ensure_loaded() if name == "zeroshot" else backend._loaded()
        print(f"models loaded in {time.time() - started:.0f} s", flush=True)

    def example(self, sample_id, variant):
        from baselines.data import with_variant
        example = self.examples[sample_id]
        return example if variant == "original" else with_variant(example, variant)

    def audio(self, sample_id, variant):
        """The exact wav the models receive for this clip and variant."""
        from baselines.audio_input import prepare_target_audio
        return prepare_target_audio(self.example(sample_id, variant), self.config).wav_bytes

    def context(self, sample_id):
        from baselines.prompts import preceding_context
        return [{"speaker": c.speaker, "text": c.text}
                for c in preceding_context(self.examples[sample_id], self.config)]

    def score(self, sample_id, variant, condition):
        from baselines.prompts import build_request
        request = build_request(self.example(sample_id, variant), condition, self.config)
        out = {}
        with self.lock:
            for name in models_for(condition):
                backend, started = self.backends[name], time.time()
                logps = backend.score_labels(request)
                out[name] = {**summary(name, logps, condition), "logprobs": logps,
                             "seconds": round(time.time() - started, 2)}
        return out


class Handler(BaseHTTPRequestHandler):
    live = None  # Live, or None with --fake

    def log_message(self, fmt, *args):
        print(f"{self.address_string()} {fmt % args}", flush=True)

    def send(self, body, content_type="application/json", status=HTTPStatus.OK):
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url = urlparse(self.path)
        query = {k: v[0] for k, v in parse_qs(url.query).items()}
        try:
            if url.path in ("/", "/index.html"):
                return self.send((HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
            if url.path == "/api/clips":
                return self.send(self.clips())
            sample_id, variant = query.get("id"), query.get("variant", "original")
            if sample_id not in BY_ID or variant not in CLIPS["variants"]:
                return self.send({"error": "unknown clip or variant"}, status=HTTPStatus.NOT_FOUND)
            if url.path == "/api/audio":
                audio = self.live.audio(sample_id, variant) if self.live else stored_audio(sample_id, variant)
                if audio is None:
                    return self.send({"error": "no bundled audio for this clip"}, status=HTTPStatus.NOT_FOUND)
                return self.send(audio, "audio/wav")
            if url.path == "/api/score":
                condition = query.get("condition", "audio_only")
                if condition not in CLIPS["conditions"] or variant not in variants_for(condition):
                    return self.send({"error": "unknown condition"}, status=HTTPStatus.BAD_REQUEST)
                if self.live is None:
                    stored = BY_ID[sample_id]["stored"][condition]
                    return self.send({m: summary(m, stored[m][variant], condition) for m in stored})
                return self.send(self.live.score(sample_id, variant, condition))
            return self.send({"error": "not found"}, status=HTTPStatus.NOT_FOUND)
        except Exception as error:  # show the reason in the page instead of a dropped connection
            return self.send({"error": f"{type(error).__name__}: {error}"}, status=HTTPStatus.INTERNAL_SERVER_ERROR)

    def clips(self):
        out = []
        for clip in CLIPS["clips"]:
            stored = {c: {m: {v: summary(m, logps, c) for v, logps in by_variant.items()}
                          for m, by_variant in by_model.items()} for c, by_model in clip["stored"].items()}
            context = self.live.context(clip["sample_id"]) if self.live else CONTEXTS.get(clip["sample_id"])
            out.append({k: clip[k] for k in ("sample_id", "word", "true_label", "twin_label")}
                       | {"stored": stored, "context": context})
        has_audio = self.live is not None or stored_audio(CLIPS["clips"][0]["sample_id"], "original") is not None
        return {"live": self.live is not None, "audio": has_audio, "labels": CLIPS["labels"], "model_names": MODEL_NAMES,
                "conditions": CLIPS["conditions"], "variants": CLIPS["variants"],
                "audio_conditions": CLIPS["audio_conditions"], "clips": out}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--stored", "--fake", dest="fake", action="store_true",
                        help="no models: the paper's stored scores with the bundled audio (runs anywhere)")
    parser.add_argument("--config", type=Path, default=ROOT / "baselines/configs/hcrc_native_seven_v1.json")
    parser.add_argument("--splits-dir", type=Path, default=None, help="default <data root>/exports/splits")
    parser.add_argument("--data-root", type=Path, default=None,
                        help="folder holding exports/ (a demo kit); default the repository root")
    parser.add_argument("--e6", type=Path, default=ROOT / "runs/e6-textonly-3b-seed0-3431656/sft/best")
    parser.add_argument("--e7", type=Path, default=ROOT / "runs/e7-standard-3b-seed0-3431477/sft/best")
    parser.add_argument("--e8", type=Path, default=ROOT / "runs/e8-matched-3b-seed0-3431475/sft/best")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    Handler.live = None if args.fake else Live(args)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"demo server ready on port {args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
