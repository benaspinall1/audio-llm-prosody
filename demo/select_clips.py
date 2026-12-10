"""Pick the demo clips and attach the paper's committed scores for them.

Reads the gzipped diagnostics in results/rq2_rq3_3b (no audio, no GPU) and writes demo/clips.json:
a few test clips per (word, tag) for words that occur with several tags, each with an accepted
pitch-transplant twin, and the stored label scores of zero-shot 3B, E7 and E8 on the original,
pitch-flattened and transplanted audio. The live server recomputes the same numbers on Sol.

    python demo/select_clips.py
"""
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results" / "rq2_rq3_3b"
OUT = Path(__file__).resolve().parent / "clips.json"

VARIANTS = {"original": "test", "pitch_flat_v1": "test_pitch_flat_v1", "transplant_v1": "test_transplant_v1"}
MODELS = {"zeroshot": DATA / "analysis", "e7": DATA / "finetuned" / "e7-standard",
          "e8": DATA / "finetuned" / "e8-matched"}
CONDITIONS = ("audio_only", "audio_context")
WORDS = ("right", "okay", "yeah", "mmhmm", "no", "uh-huh")
PER_TAG = 2


def rows(path):
    with gzip.open(path, "rt") as f:
        return [json.loads(line) for line in f if line.strip()]


def softmax(logps):
    top = max(logps.values())
    exp = {k: math.exp(v - top) for k, v in logps.items()}
    total = sum(exp.values())
    return {k: v / total for k, v in exp.items()}


def scores(directory, sub):
    out = {}
    for r in rows(directory / ("zs3b_" + sub if directory.name == "analysis" else sub) / "diagnostics.jsonl.gz"):
        if r.get("label_logprobs"):
            out[(r["sample_id"], r["condition"])] = r["label_logprobs"]
    return out


def main():
    twins = {r["sample_id"]: r for r in rows(DATA / "analysis" / "transplant_v1.jsonl.gz")
             if r.get("split") == "test" and r.get("accepted")}
    table = {m: {v: scores(d, sub) for v, sub in VARIANTS.items()} for m, d in MODELS.items()}
    # Zero-shot meannorm calibration, as in the paper: each tag's probability divided by its mean on eval.
    eval_scores = scores(DATA / "analysis", "eval")
    calibration = {}
    for cond in CONDITIONS:
        probs = [softmax(v) for (_, c), v in eval_scores.items() if c == cond]
        calibration[cond] = {t: sum(p[t] for p in probs) / len(probs) for t in probs[0]}

    def complete(sid):
        return all((sid, c) in table[m][v] for m in MODELS for v in VARIANTS for c in CONDITIONS)

    def e8_listens(sid):
        """E8 is right on the original and takes the donor's tag on the transplant (audio only)."""
        orig = table["e8"]["original"][(sid, "audio_only")]
        trans = table["e8"]["transplant_v1"][(sid, "audio_only")]
        return (max(orig, key=orig.get) == twins[sid]["label"]
                and max(trans, key=trans.get) == twins[sid]["twin_label"])

    groups = defaultdict(list)
    for sid, twin in sorted(twins.items()):
        if twin["word"] in WORDS and complete(sid):
            groups[(twin["word"], twin["label"])].append(sid)
    clips = []
    for word in WORDS:
        tags = sorted((t for w, t in groups if w == word), key=lambda t: -len(groups[(word, t)]))
        for tag in tags[:3]:
            pool = groups[(word, tag)]
            chosen = [s for s in pool if e8_listens(s)][:PER_TAG]
            chosen += [s for s in pool if s not in chosen][:PER_TAG - len(chosen)]
            for sid in chosen:
                twin = twins[sid]
                clips.append({
                    "sample_id": sid, "word": word, "true_label": twin["label"],
                    "twin_label": twin["twin_label"], "twin_source": twin["partner_sample_id"],
                    "stored": {m: {v: {c: table[m][v][(sid, c)] for c in CONDITIONS} for v in VARIANTS}
                               for m in MODELS},
                })
    labels = list(next(iter(calibration.values())))
    OUT.write_text(json.dumps({"labels": labels, "conditions": list(CONDITIONS), "variants": list(VARIANTS),
                               "models": list(MODELS), "zeroshot_calibration": calibration,
                               "clips": clips}, indent=1) + "\n")
    print(f"{len(clips)} clips -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
