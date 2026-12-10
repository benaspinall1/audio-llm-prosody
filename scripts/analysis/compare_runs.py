"""Paired significance tests between fine-tuned runs and zero-shot 3B (RQ2-RQ4).

Same statistics as analyze.py: conversation-level bootstrap, 2,000 resamples, seed 576, macro-F1 over
the tags in the test truth, every comparison on the clips that both systems scored. Zero-shot 3B uses
meannorm calibration from its eval run, as in analyze.py zeroshot.

    python scripts/analysis/compare_runs.py --analysis runs/analysis-<job> \
        --e8 runs/e8-...  --e7 runs/e7-...  --e6 runs/e6-...  [--out compare.md]
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from analyze import B, SEED, boot_index, macro_f1, read_lines, read_scores


def conv_of(sample_id):
    return sample_id.split("/")[1].split(".")[0]


def tag_of(sample_id):
    return sample_id.split("/")[0]


def finetuned(run, sub):
    """{(sample_id, condition): predicted label} for clips scored ok."""
    out = {}
    path = Path(run) / sub / "diagnostics.jsonl"
    if not path.exists() and not path.with_name(path.name + ".gz").exists():
        return out
    for line in read_lines(path):
        r = json.loads(line)
        if r.get("status") == "ok" and r.get("predicted_label"):
            out[(r["sample_id"], r["condition"])] = r["predicted_label"]
    return out


def zeroshot(analysis, sub):
    ev, test = read_scores(Path(analysis) / "zs3b_eval"), read_scores(Path(analysis) / sub)
    tags = sorted(next(iter(test.values())))
    def probs(d, k):
        v = np.array([d[k][t] for t in tags])
        e = np.exp(v - v.max())
        return e / e.sum()
    out = {}
    for cond in {k[1] for k in test}:
        mean = np.mean([probs(ev, k) for k in ev if k[1] == cond], axis=0)
        for k in test:
            if k[1] == cond:
                out[k] = tags[int((probs(test, k) / mean).argmax())]
    return out


def paired(systems, pairs):
    """systems: {name: {sample_id: label}}; pairs: [(a, b)] -> rows of a-b with CI on shared clips."""
    ids = sorted(set.intersection(*(set(s) for s in systems.values())))
    truth = np.array([tag_of(i) for i in ids])
    labels = sorted(set(truth))
    pred = {k: np.array([v[i] for i in ids]) for k, v in systems.items()}
    point = {k: macro_f1(truth, p, labels) for k, p in pred.items()}
    samples = defaultdict(list)
    for idx in boot_index([conv_of(i) for i in ids], np.random.default_rng(SEED)):
        for k, p in pred.items():
            samples[k].append(macro_f1(truth[idx], p[idx], labels))
    samples = {k: np.array(v) for k, v in samples.items()}
    rows = []
    for spec in pairs:
        if len(spec) == 2:      # a - b
            (a, b), d = spec, samples[spec[0]] - samples[spec[1]]
            est, name = point[a] - point[b], f"{a} − {b}"
        else:                   # (a1 - b1) - (a2 - b2): difference of two effects
            a1, b1, a2, b2 = spec
            d = (samples[a1] - samples[b1]) - (samples[a2] - samples[b2])
            est = (point[a1] - point[b1]) - (point[a2] - point[b2])
            name = f"({a1} − {b1}) − ({a2} − {b2})"
        lo, hi = np.percentile(d, [2.5, 97.5])
        p = 2 * min((d <= 0).mean(), (d >= 0).mean())
        rows.append({"comparison": name, "n": len(ids), "delta": round(est, 4),
                     "ci": [round(float(lo), 4), round(float(hi), 4)], "p": round(float(max(p, 1 / B)), 4),
                     "significant": bool(lo > 0 or hi < 0)})
    return rows, {k: round(v, 4) for k, v in point.items()}


def pick(d, cond):
    return {k[0]: v for k, v in d.items() if k[1] == cond}


def main(argv=None):
    ap = argparse.ArgumentParser()
    for name in ("analysis", "e8", "e7", "e6"):
        ap.add_argument("--" + name, type=Path, required=True)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)

    zs = {v: zeroshot(args.analysis, f"zs3b_{s}") for v, s in
          (("orig", "test"), ("flat", "test_pitch_flat_v1"), ("trans", "test_transplant_v1"))}
    ft = {m: {v: finetuned(getattr(args, m), s) for v, s in
              (("orig", "test"), ("flat", "test_pitch_flat_v1"), ("trans", "test_transplant_v1"))}
          for m in ("e8", "e7")}
    e6 = finetuned(args.e6, "test")

    sections = []
    for cond in ("audio_only", "audio_context"):
        text = "text_only" if cond == "audio_only" else "text_context"
        systems = {"ZS": pick(zs["orig"], cond), "E7": pick(ft["e7"]["orig"], cond),
                   "E8": pick(ft["e8"]["orig"], cond), "E6-text": pick(e6, text)}
        sections.append((f"Systems on original audio, {cond} (E6 uses {text})",
                         *paired(systems, [("E7", "ZS"), ("E8", "ZS"), ("E8", "E7"), ("E7", "E6-text"),
                                           ("E8", "E6-text")])))
        for var, label in (("flat", "pitch-flattened"), ("trans", "transplanted")):
            systems = {}
            for m, d in (("ZS", zs), ("E7", ft["e7"]), ("E8", ft["e8"])):
                systems[m] = pick(d["orig"], cond)
                systems[m + "-" + var] = pick(d[var], cond)
            pairs = [(m, m + "-" + var) for m in ("ZS", "E7", "E8")]
            pairs += [("E8", "E8-" + var, "E7", "E7-" + var), ("E7", "E7-" + var, "ZS", "ZS-" + var),
                      ("E8", "E8-" + var, "ZS", "ZS-" + var)]
            sections.append((f"Drop from {label} audio, {cond} (original − {var}; clips with both versions)",
                             *paired(systems, pairs)))
    sections.append(("Context effect (with context − without), original audio", *paired(
        {"E7+ctx": pick(ft["e7"]["orig"], "audio_context"), "E7": pick(ft["e7"]["orig"], "audio_only"),
         "E8+ctx": pick(ft["e8"]["orig"], "audio_context"), "E8": pick(ft["e8"]["orig"], "audio_only"),
         "ZS+ctx": pick(zs["orig"], "audio_context"), "ZS": pick(zs["orig"], "audio_only"),
         "E6+ctx": pick(e6, "text_context"), "E6": pick(e6, "text_only")},
        [("E7+ctx", "E7"), ("E8+ctx", "E8"), ("ZS+ctx", "ZS"), ("E6+ctx", "E6")])))

    md = ["# Paired comparisons (conversation bootstrap, 2,000 resamples, seed 576, macro-F1)", "",
          "Δ = first minus second. * marks a 95% CI that excludes 0. p is the two-sided bootstrap p.", ""]
    for title, rows, point in sections:
        md += [f"### {title}", "", "Macro-F1 on shared clips: " + ", ".join(f"{k} {v:.3f}" for k, v in point.items()),
               "", "| Comparison | n | Δ macro-F1 [95% CI] | p |", "|---|---|---|---|"]
        md += [f"| {r['comparison']} | {r['n']} | {r['delta']:+.3f} [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}]"
               f"{' *' if r['significant'] else ''} | {r['p']:.4f} |" for r in rows]
        md.append("")
    text = "\n".join(md)
    print(text)
    if args.out:
        args.out.write_text(text)
        args.out.with_suffix(".json").write_text(json.dumps(
            [{"title": t, "macro_f1": p, "rows": r} for t, r, p in sections], indent=1))


if __name__ == "__main__":
    main()
