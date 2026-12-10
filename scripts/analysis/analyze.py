"""RQ2/RQ3 analyses from the outputs of scripts/sol/analysis.sbatch. CPU only.

    python scripts/analysis/analyze.py classifier --run RUN_DIR
    python scripts/analysis/analyze.py probes     --run RUN_DIR --model {3b,7b}
    python scripts/analysis/analyze.py zeroshot   --run RUN_DIR --model {3b,7b} [--counterfactuals transplant_v1.jsonl]

RUN_DIR is a copy of runs/analysis-<job>/ from Sol. Each command writes
<command>.md and <command>.json into RUN_DIR.

classifier: logistic regression on (a) the word, (b) word + pitch/energy/duration
  summaries, (c) word + the eight preceding context words, (d) all three, and
  (e) prosody alone. Regularization and class weighting are chosen on eval
  macro-F1, the model is fit on train, and test is scored once. The word +
  prosody models are also scored on the test clips' pitch-flattened features.
probes: the same procedure on Omni hidden states (audio_only prompt), per
  layer, for the last prompt position and the mean over audio tokens. The
  layer reported as the headline is the one with the best eval macro-F1; the
  probe is scored on original and pitch-flattened test clips.
zeroshot: Omni label scores on original, flattened and transplanted test
  audio, with the label-free meannorm calibration estimated on eval.

Macro-F1 averages over the tags present in the test truth (as in evaluation.py).
95% CIs: 2,000 bootstrap resamples of test conversations (seed 576); paired
differences resample the same conversations for both systems.
"""

import argparse
import gzip
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from scipy import sparse

B, SEED = 2000, 576
PROSODY = ("log_duration", "voiced_frac", "no_pitch", "f0_mean", "f0_std", "f0_min", "f0_max", "f0_slope",
           "f0_end_minus_start", "f0_final", "abs_delta_mean", "db_mean", "db_std", "db_slope",
           "db_end_minus_start")
GRID = [(c, w) for c in (0.01, 0.1, 1.0, 10.0) for w in (None, "balanced")]


# ---------------------------------------------------------------- metrics
def macro_f1(truth, pred, labels):
    return float(f1_score(truth, pred, labels=labels, average="macro", zero_division=0))


def boot_index(conversations, rng):
    """Bootstrap index arrays that resample whole conversations."""
    by_conv = defaultdict(list)
    for i, c in enumerate(conversations):
        by_conv[c].append(i)
    groups = [np.array(v) for v in by_conv.values()]
    for _ in range(B):
        pick = rng.integers(0, len(groups), len(groups))
        yield np.concatenate([groups[k] for k in pick])


def scores_with_ci(truth, preds, conversations, labels, baseline=None):
    """{name: {acc, macro_f1, ci, [diff vs baseline with ci]}} with shared resamples."""
    truth = np.asarray(truth)
    preds = {k: np.asarray(v) for k, v in preds.items()}
    names = list(preds)
    point = {k: (float((preds[k] == truth).mean()), macro_f1(truth, preds[k], labels)) for k in names}
    samples = defaultdict(list)
    for idx in boot_index(conversations, np.random.default_rng(SEED)):
        for k in names:
            samples[k].append(macro_f1(truth[idx], preds[k][idx], labels))
    out = {}
    for k in names:
        s = np.array(samples[k])
        out[k] = {"acc": round(point[k][0], 4), "macro_f1": round(point[k][1], 4),
                  "ci": [round(float(np.percentile(s, 2.5)), 4), round(float(np.percentile(s, 97.5)), 4)]}
        if baseline and k != baseline:
            d = s - np.array(samples[baseline])
            out[k]["diff_vs_" + baseline] = {"macro_f1": round(point[k][1] - point[baseline][1], 4),
                                             "ci": [round(float(np.percentile(d, 2.5)), 4),
                                                    round(float(np.percentile(d, 97.5)), 4)]}
    return out


def ambiguous_words(train_rows):
    tags = defaultdict(set)
    for r in train_rows:
        tags[r["word"]].add(r["true_label"])
    return {w for w, t in tags.items() if len(t) >= 2}


def fit_select(Xtr, ytr, Xev, yev, labels):
    """Pick (C, class_weight) on eval macro-F1; return the model fit on train and the choice."""
    best = None
    for c, w in GRID:
        model = LogisticRegression(C=c, class_weight=w, max_iter=3000)
        model.fit(Xtr, ytr)
        f = macro_f1(yev, model.predict(Xev), labels)
        if best is None or f > best[0]:
            best = (f, c, w, model)
    return best[3], {"C": best[1], "class_weight": best[2], "eval_macro_f1": round(best[0], 4)}


def table(results, title, extra_cols=()):
    lines = [f"### {title}", "", "| System | Acc | Macro-F1 [95% CI] | " + " | ".join(extra_cols) +
             (" |" if extra_cols else "") + " Δ macro-F1 vs reference [95% CI] |",
             "|---|---|---|" + "---|" * len(extra_cols) + "---|"]
    for name, r in results.items():
        diff = next((v for k, v in r.items() if k.startswith("diff_vs_")), None)
        d = f"{diff['macro_f1']:+.3f} [{diff['ci'][0]:+.3f}, {diff['ci'][1]:+.3f}]" if diff else "ref"
        extras = "".join(f" {r.get(c, '')} |" for c in extra_cols)
        lines.append(f"| {name} | {r['acc']:.3f} | {r['macro_f1']:.3f} [{r['ci'][0]:.3f}, {r['ci'][1]:.3f}] |"
                     f"{extras} {d} |")
    return "\n".join(lines) + "\n"


def read_lines(path):
    """Lines of a text file, or of its gzipped copy (<path>.gz, as committed under results/)."""
    path = Path(path)
    if not path.exists() and path.with_name(path.name + ".gz").exists():
        return gzip.decompress(path.with_name(path.name + ".gz").read_bytes()).decode().splitlines()
    return path.read_text().splitlines()


# ---------------------------------------------------------------- classifier
def load_features(run):
    rows = [json.loads(line) for line in read_lines(run / "features.jsonl") if line.strip()]
    return rows


def prosody_matrix(rows, scaler=None):
    X = np.array([[r.get(k, 0.0) if r["status"] == "ok" else 0.0 for k in PROSODY] +
                  [0.0 if r["status"] == "ok" else 1.0] for r in rows], dtype=float)
    if scaler is None:
        scaler = StandardScaler().fit(X)
    return scaler.transform(X), scaler


def classifier(run):
    rows = load_features(run)
    split = defaultdict(list)
    for r in rows:
        split[(r["split"], r["version"])].append(r)
    train, ev, test = split[("train", "original")], split[("eval", "original")], split[("test", "original")]
    flat = {r["sample_id"]: r for r in split[("test", "pitch_flat_v1")]}
    # Flattened rows for the test clips; a clip whose flat variant was rejected keeps its original row
    # out of the flattened comparison (matched clips only).
    matched = [i for i, r in enumerate(test) if flat.get(r["sample_id"], {}).get("status") == "ok"
               and r["status"] == "ok"]
    test_flat = [flat.get(r["sample_id"], r) for r in test]
    labels = sorted({r["true_label"] for r in test})
    y = {k: [r["true_label"] for r in v] for k, v in (("train", train), ("eval", ev), ("test", test))}

    words = OneHotEncoder(handle_unknown="ignore").fit([[r["word"]] for r in train])
    W = {k: words.transform([[r["word"]] for r in v]) for k, v in
         (("train", train), ("eval", ev), ("test", test), ("flat", test_flat))}
    P = {}
    P["train"], scaler = prosody_matrix(train)
    for k, v in (("eval", ev), ("test", test), ("flat", test_flat)):
        P[k], _ = prosody_matrix(v, scaler)
    vec = CountVectorizer(binary=True, min_df=2, token_pattern=r"[^\s]+").fit([r["context"] for r in train])
    C = {k: vec.transform([r["context"] for r in v]) for k, v in
         (("train", train), ("eval", ev), ("test", test), ("flat", test))}

    def interact(w, p):  # per-word prosody slopes: word one-hot (x) prosody
        w = w.toarray()
        return sparse.csr_matrix(np.einsum("nw,np->nwp", w, p).reshape(len(p), -1))

    feats = {
        "word": lambda k: W[k],
        "prosody": lambda k: sparse.csr_matrix(P[k]),
        "word+prosody": lambda k: sparse.hstack([W[k], P[k], interact(W[k], P[k])]).tocsr(),
        "word+context": lambda k: sparse.hstack([W[k], C[k]]).tocsr(),
        "word+context+prosody": lambda k: sparse.hstack([W[k], C[k], P[k], interact(W[k], P[k])]).tocsr(),
    }
    preds, preds_flat, chosen = {}, {}, {}
    for name, f in feats.items():
        model, chosen[name] = fit_select(f("train"), y["train"], f("eval"), y["eval"], labels)
        preds[name] = model.predict(f("test"))
        if "prosody" in name:
            preds_flat[name] = model.predict(f("flat"))
    majority = Counter(y["train"]).most_common(1)[0][0]
    by_word = defaultdict(Counter)
    for r in train:
        by_word[r["word"]][r["true_label"]] += 1
    preds["train majority tag"] = [majority] * len(test)
    preds["word majority tag (lookup)"] = [by_word[r["word"]].most_common(1)[0][0] if r["word"] in by_word
                                           else majority for r in test]
    conv = [r["conversation_id"] for r in test]
    out = {"n_test": len(test), "labels": labels, "chosen_on_eval": chosen,
           "missing_audio_test": sum(r["status"] != "ok" for r in test)}
    out["all"] = scores_with_ci(y["test"], preds, conv, labels, baseline="word")
    amb = ambiguous_words(train)
    idx = [i for i, r in enumerate(test) if r["word"] in amb]
    out["ambiguous_words"] = sorted(amb)
    out["ambiguous"] = scores_with_ci([y["test"][i] for i in idx], {k: [v[i] for i in idx] for k, v in preds.items()},
                                      [conv[i] for i in idx], labels, baseline="word")
    with_context = {k: preds[k] for k in ("word", "word+context", "word+prosody", "word+context+prosody")}
    out["context_vs_prosody"] = scores_with_ci(y["test"], with_context, conv, labels, baseline="word+context")
    # Flattening: same trained model, matched clips, original vs flattened features.
    flat_res = {}
    for name in preds_flat:
        t = [y["test"][i] for i in matched]
        r = scores_with_ci(t, {"original": [preds[name][i] for i in matched],
                               "flattened": [preds_flat[name][i] for i in matched]},
                           [conv[i] for i in matched], labels, baseline="original")
        flat_res[name] = {"n_matched": len(matched), **r}
    out["flattening"] = flat_res
    (run / "classifier.json").write_text(json.dumps(out, indent=1))

    md = ["# Pitch-feature classifier (logistic regression, seven tags, updated split)", "",
          f"Test clips: {len(test)} ({out['missing_audio_test']} without usable audio get zero prosody "
          f"features and a missing flag). Settings chosen on eval: "
          + "; ".join(f"{k}: C={v['C']}, weights={v['class_weight']}" for k, v in chosen.items()) + ".", "",
          table(out["all"], "All test clips (reference: word only)"),
          table(out["ambiguous"], f"Ambiguous words only ({', '.join(out['ambiguous_words'])})"),
          table(out["context_vs_prosody"], "Context vs prosody (reference: word + context)")]
    for name, r in flat_res.items():
        md.append(table({k: v for k, v in r.items() if k != "n_matched"},
                        f"{name}: original vs pitch-flattened features ({r['n_matched']} matched clips)"))
    (run / "classifier.md").write_text("\n".join(md))
    print("\n".join(md))


# ---------------------------------------------------------------- probes
def probes(run, tag="7b"):
    rows = {(r["split"], r["sample_id"]): r for r in load_features(run) if r["version"] == "original"}
    d = run / f"states_{tag}"
    data = {k: np.load(d / f"{k}.npz") for k in ("train_original", "eval_original", "test_original",
                                                   "test_pitch_flat_v1")}
    meta = lambda split, ids: [rows[(split, s)] for s in ids]  # noqa: E731
    tr, ev, te = (meta(s, data[f"{s}_original"]["sample_id"]) for s in ("train", "eval", "test"))
    labels = sorted({r["true_label"] for r in te})
    ytr, yev, yte = ([r["true_label"] for r in m] for m in (tr, ev, te))
    flat_pos = {s: i for i, s in enumerate(data["test_pitch_flat_v1"]["sample_id"])}
    matched = [i for i, s in enumerate(data["test_original"]["sample_id"]) if s in flat_pos]
    flat_idx = [flat_pos[data["test_original"]["sample_id"][i]] for i in matched]
    layers = list(data["train_original"]["layers"])
    conv = [r["conversation_id"] for r in te]
    grid = [(c, "balanced") for c in (0.001, 0.01, 0.1)]
    per_layer, best = [], None
    for kind in ("last", "audio"):
        for li, layer in enumerate(layers):
            X = {k: data[k][kind][li].astype(np.float32) for k in data}
            sc = StandardScaler().fit(X["train_original"])
            Xs = {k: sc.transform(v) for k, v in X.items()}
            top = None
            for c, w in grid:
                m = LogisticRegression(C=c, class_weight=w, max_iter=2000).fit(Xs["train_original"], ytr)
                f = macro_f1(yev, m.predict(Xs["eval_original"]), labels)
                if top is None or f > top[0]:
                    top = (f, c, m)
            f_eval, c, m = top
            p = m.predict(Xs["test_original"])
            pf = m.predict(Xs["test_pitch_flat_v1"])
            entry = {"kind": kind, "layer": int(layer), "C": c, "eval_macro_f1": round(f_eval, 4),
                     "test_macro_f1": round(macro_f1(yte, p, labels), 4),
                     "test_acc": round(float((np.array(p) == np.array(yte)).mean()), 4),
                     "matched_orig_f1": round(macro_f1([yte[i] for i in matched], p[matched], labels), 4),
                     "matched_flat_f1": round(macro_f1([yte[i] for i in matched], pf[flat_idx], labels), 4)}
            per_layer.append(entry)
            print(entry, flush=True)
            if best is None or f_eval > best[0]:
                best = (f_eval, entry, p, pf)
    _, entry, p, pf = best
    by_word = defaultdict(Counter)
    for r in tr:
        by_word[r["word"]][r["true_label"]] += 1
    lookup = [by_word[r["word"]].most_common(1)[0][0] for r in te]
    head = scores_with_ci(yte, {"word majority tag (lookup)": lookup, "probe (best eval layer)": p}, conv, labels,
                          baseline="word majority tag (lookup)")
    t = [yte[i] for i in matched]
    flat = scores_with_ci(t, {"original": p[matched], "flattened": pf[flat_idx]}, [conv[i] for i in matched],
                          labels, baseline="original")
    amb = ambiguous_words(tr)
    ai = [i for i, r in enumerate(te) if r["word"] in amb]
    amb_res = scores_with_ci([yte[i] for i in ai], {"word majority tag (lookup)": [lookup[i] for i in ai],
                                                    "probe (best eval layer)": p[ai]},
                             [conv[i] for i in ai], labels, baseline="word majority tag (lookup)")
    out = {"best": entry, "per_layer": per_layer, "headline": head, "flattening": flat,
           "ambiguous": amb_res, "n_matched": len(matched)}
    (run / f"probes_{tag}.json").write_text(json.dumps(out, indent=1))
    md = [f"# Linear probes on Qwen2.5-Omni-{tag.upper()} hidden states (audio_only prompt)", "",
          f"Best layer on eval: {entry['kind']} layer {entry['layer']} (C={entry['C']}).", "",
          table(head, "All test clips"), table(amb_res, "Ambiguous words"),
          table(flat, f"Same probe, original vs pitch-flattened audio ({len(matched)} matched clips)"),
          "### Per layer", "", "| kind | layer | eval F1 | test F1 | matched orig F1 | matched flat F1 |",
          "|---|---|---|---|---|---|"]
    md += [f"| {e['kind']} | {e['layer']} | {e['eval_macro_f1']:.3f} | {e['test_macro_f1']:.3f} | "
           f"{e['matched_orig_f1']:.3f} | {e['matched_flat_f1']:.3f} |" for e in per_layer]
    (run / f"probes_{tag}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


# ---------------------------------------------------------------- zero-shot listening
def read_scores(path):
    out = {}
    for line in read_lines(path / "diagnostics.jsonl"):
        r = json.loads(line)
        if r.get("label_logprobs"):
            out[(r["sample_id"], r["condition"])] = r["label_logprobs"]
    return out


def zeroshot(run, counterfactuals=None, tag="7b"):
    tags = None
    ev, orig = read_scores(run / f"zs{tag}_eval"), read_scores(run / f"zs{tag}_test")
    flat, trans = read_scores(run / f"zs{tag}_test_pitch_flat_v1"), read_scores(run / f"zs{tag}_test_transplant_v1")
    feats = {r["sample_id"]: r for r in load_features(run) if r["split"] == "test" and r["version"] == "original"}
    twin = {}
    if counterfactuals:
        for line in read_lines(counterfactuals):
            r = json.loads(line)
            if r.get("accepted") and r.get("split") == "test":
                twin[r["sample_id"]] = r["twin_label"]
    out = {}
    md = [f"# Zero-shot Qwen2.5-Omni-{tag.upper()} on original, pitch-flattened and transplanted test audio", "",
          "Seven-tag label scoring; meannorm calibration (each tag's probability divided by its mean on eval, "
          "no labels used). Matched clips: both versions scored.", ""]
    for cond in ("audio_only", "audio_context"):
        tags = tags or sorted(next(iter(orig.values())))
        def probs(d, key):
            v = np.array([d[key][t] for t in tags])
            e = np.exp(v - v.max())
            return e / e.sum()
        mean = np.mean([probs(ev, k) for k in ev if k[1] == cond], axis=0)
        labels = sorted({feats[s]["true_label"] for s, c in orig if c == cond and s in feats})
        res = {}
        for name, var in (("pitch_flat_v1", flat), ("transplant_v1", trans)):
            keys = [k for k in orig if k[1] == cond and k in var and k[0] in feats]
            truth = [feats[k[0]]["true_label"] for k in keys]
            conv = [feats[k[0]]["conversation_id"] for k in keys]
            po = np.array([probs(orig, k) for k in keys])
            pv = np.array([probs(var, k) for k in keys])
            a = [tags[i] for i in (po / mean).argmax(1)]
            b = [tags[i] for i in (pv / mean).argmax(1)]
            raw_a = [tags[i] for i in po.argmax(1)]
            raw_b = [tags[i] for i in pv.argmax(1)]
            gold = np.array([tags.index(t) for t in truth])
            dlog = np.log(pv[np.arange(len(gold)), gold]) - np.log(po[np.arange(len(gold)), gold])
            r = scores_with_ci(truth, {"original": a, name: b}, conv, labels, baseline="original")
            r_raw = scores_with_ci(truth, {"original (raw)": raw_a, f"{name} (raw)": raw_b}, conv, labels,
                                   baseline="original (raw)")
            entry = {"n": len(keys), "calibrated": r, "raw": r_raw,
                     "flip_rate": round(float(np.mean(np.array(a) != np.array(b))), 4),
                     "mean_delta_log_p_gold": round(float(dlog.mean()), 4)}
            if name == "transplant_v1" and twin:
                elig = [i for i, k in enumerate(keys) if k[0] in twin and a[i] != twin[k[0]]]
                if elig:
                    entry["moved_to_twin"] = round(float(np.mean([b[i] == twin[keys[i][0]] for i in elig])), 4)
                    entry["eligible"] = len(elig)
                    fk = {k[0]: i for i, k in enumerate(keys)}
                    fkeys = [k for k in keys if k in flat]
                    if fkeys:
                        pf = {k[0]: tags[int((probs(flat, k) / mean).argmax())] for k in fkeys}
                        ctrl = [pf[keys[i][0]] == twin[keys[i][0]] for i in elig if keys[i][0] in pf]
                        entry["flattened_to_twin_control"] = round(float(np.mean(ctrl)), 4) if ctrl else None
                    del fk
            res[name] = entry
            md.append(table({**r, **r_raw}, f"{cond}: original vs {name} ({len(keys)} clips)"))
            md.append(f"Flip rate {entry['flip_rate']:.3f}; mean change in log p(true tag) "
                      f"{entry['mean_delta_log_p_gold']:+.4f}"
                      + (f"; moved to twin's tag {entry['moved_to_twin']:.3f} of {entry['eligible']} "
                         f"(flattened control {entry.get('flattened_to_twin_control')})"
                         if "moved_to_twin" in entry else "") + "\n")
        out[cond] = res
    (run / f"zeroshot_{tag}.json").write_text(json.dumps(out, indent=1))
    (run / f"zeroshot_{tag}.md").write_text("\n".join(md))
    print("\n".join(md))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("classifier", "probes", "zeroshot"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--counterfactuals", type=Path, help="exports/counterfactuals/transplant_v1.jsonl")
    parser.add_argument("--model", choices=("3b", "7b"), default="3b", help="probes/zeroshot: which model's outputs")
    args = parser.parse_args(argv)
    if args.command == "classifier":
        classifier(args.run)
    elif args.command == "probes":
        probes(args.run, args.model)
    else:
        zeroshot(args.run, args.counterfactuals, args.model)


if __name__ == "__main__":
    main()
