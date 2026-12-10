"""Build a one-file demo page from finished test runs: python -m finetune.demo

The picked example is selected, not typical: it is chosen because SFT + DPO follows the
borrowed pitch, standard LoRA does not, and the tune change is easy to hear. It illustrates
the effect; it does not measure it. Across the test set (audio + context) SFT + DPO changes
its answer on 22% of borrowed-pitch clips and standard LoRA on 8%
(results/finetune_padded_top10/summary.md), so present the example with those rates. The
slides' clip is shown unselected. Following the borrowed pitch shows the model reacts to the
tune, not that it is right: no one has checked that the borrowed versions sound like the
other label.

Shows the fine-tuned models' answers (audio + context) on the slides' clip,
q1ec3.g.move.37 ("right", acknowledge), plus one more test clip where SFT + DPO
moves to the other label when it hears the borrowed pitch and standard LoRA does
not, chosen among the clips whose borrowed tune differs most from the original
(so the change is audible). For each clip the page plays the original, the flat-pitch copy and the
borrowed-pitch copy. Nothing is run: answers come from the saved
predictions.jsonl files.

    python -m finetune.demo                         # slide clip + 1 picked clip
    python -m finetune.demo --count 0               # slide clip only
    python -m finetune.demo --seed 1                # a different picked clip

Writes demo/demo.html (the audio is embedded, so the file works offline).
"""

import argparse
import base64
import html
import random
import sys
from pathlib import Path

from . import FLAT_VARIANT, TRANSPLANT_VARIANT
from .data import REPO, read_manifest
from .results import RUNS, _predictions, find_runs

CONDITION = "audio_context"
SLIDE_MOVE = "q1ec3.g.move.37"
# Same names as the slides. Zero-shot is left out: its flat and borrowed-pitch answers are
# uncalibrated, so they would not match the calibrated answers on the zero-shot slides.
MODELS = [("b3", "Standard LoRA"), ("full", "SFT + DPO")]
VERSIONS = [("original", "Original", "test"),
            ("flat", "Flat pitch", f"test_{FLAT_VARIANT}"),
            ("borrowed", "Borrowed pitch", f"test_{TRANSPLANT_VARIANT}")]
SPEAKERS = {"g": "Giver", "f": "Follower"}
# Plain-English versions of the config's label descriptions, for the page's label key.
MEANINGS = {
    "acknowledge": "&ldquo;Got it.&rdquo; Shows the speaker heard and understood.",
    "ready": "&ldquo;OK, next.&rdquo; Marks the speaker as ready to move on to the next step.",
    "check": "&ldquo;…right?&rdquo; Asks to confirm something the speaker thinks they already know.",
    "align": "&ldquo;With me?&rdquo; Checks that the partner is following.",
    "reply_y": "A yes-type answer to a question.",
    "reply_n": "A no-type answer to a question.",
    "uncodable": "The annotators couldn&rsquo;t classify it.",
}


def _answers(run):
    """{version: {move: label}} for one run, audio + context."""
    return {version: _predictions(run / folder / "predictions.jsonl").get(CONDITION, {})
            for version, _title, folder in VERSIONS}


def _paths(record):
    from dialogue_data.speaker_clip import padded_clip_path
    directory = Path(record["directory"])
    return {"original": padded_clip_path(directory),
            "flat": directory / "variants" / f"{FLAT_VARIANT}.wav",
            "borrowed": directory / "variants" / f"{TRANSPLANT_VARIANT}.wav"}


def tune_change(record):
    """Mean |semitones| between the original and borrowed-pitch contours, on frames voiced in both.

    How audible the swap is: a large value means a clearly different tune (e.g. a rise
    swapped for a fall), a small one means the two versions sound nearly the same.
    """
    import numpy as np
    from .prosody import read_wav, track_pitch
    if record["move"] in _TUNE_CHANGE:
        return _TUNE_CHANGE[record["move"]]
    paths = _paths(record)
    change = 0.0
    if paths["original"].is_file() and paths["borrowed"].is_file():
        _t, before = track_pitch(*read_wav(paths["original"])[:2])
        _t, after = track_pitch(*read_wav(paths["borrowed"])[:2])
        n = min(len(before), len(after))
        both = (before[:n] > 0) & (after[:n] > 0)
        if both.sum() >= 3:
            change = float(np.mean(np.abs(12 * np.log2(after[:n][both] / before[:n][both]))))
    _TUNE_CHANGE[record["move"]] = change
    return change


_TUNE_CHANGE = {}


def pick(records, twins, flat_ok, answers, count, seed, skip=()):
    """Clips where SFT + DPO is right on the original and follows the borrowed pitch, and LoRA does
    not move; among them, the ones whose borrowed tune differs most from the original."""
    full, b3 = answers["full"], answers["b3"]
    good = [r for r in records
            if r["move"] not in skip and r["move"] in twins and r["move"] in flat_ok
            and full["original"].get(r["move"]) == r["true_label"]
            and full["borrowed"].get(r["move"]) == twins[r["move"]]["twin_label"]
            and b3["original"].get(r["move"]) == r["true_label"]
            and b3["borrowed"].get(r["move"]) == r["true_label"]]
    print(f"{len(good)} clips qualify; measuring how much the tune changes", file=sys.stderr)
    good.sort(key=tune_change, reverse=True)
    # The 15 most audible swaps, shuffled by --seed so reruns can show different ones.
    good = good[:15]
    random.Random(seed).shuffle(good)
    chosen, words = [], set()
    for r in good:
        if r["word"].lower() not in words:
            chosen.append(r)
            words.add(r["word"].lower())
        if len(chosen) == count:
            break
    return sorted(chosen, key=tune_change, reverse=True)


def _read(path):
    """(params, 16-bit samples) of a mono or stereo 16-bit WAV."""
    import array
    import wave
    with wave.open(str(path)) as w:
        params = w.getparams()
        samples = array.array("h", w.readframes(w.getnframes()))
    return params, samples


def _gain(paths):
    """One gain for all versions of a clip, so the loudest peak reaches -1 dBFS.

    The Map Task clips peak around -20 dBFS and are hard to hear on laptop
    speakers; the same gain keeps the three versions comparable.
    """
    peaks = [max(map(abs, _read(p)[1]), default=0) for p in paths if p and Path(p).is_file()]
    peak = max(peaks, default=0)
    return 29000 / peak if peak else 1.0


def _audio(path, gain=1.0):
    import io
    import wave
    if not path or not Path(path).is_file():
        return "not available"
    params, samples = _read(path)
    for i, value in enumerate(samples):
        samples[i] = max(-32768, min(32767, round(value * gain)))
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as w:
        w.setparams(params)
        w.writeframes(samples.tobytes())
    data = base64.b64encode(buffer.getvalue()).decode()
    return f'<audio controls preload="auto" src="data:audio/wav;base64,{data}"></audio>'


def _card(number, record, example, twin, answers):
    paths = _paths(record)
    if not twin:
        paths["borrowed"] = None
    other = twin["twin_label"] if twin else None
    expected = {"original": record["true_label"], "flat": record["true_label"], "borrowed": other}
    context = " ".join(f"<b>{SPEAKERS.get(c.speaker, c.speaker)}:</b> {html.escape(c.text)}"
                       for c in example.context) or "<i>(start of conversation)</i>"
    word = html.escape(example.target_text)
    speaker = SPEAKERS.get(example.target_speaker, example.target_speaker)
    gain = _gain(paths.values())
    listen = "".join(f"<td>{_audio(paths[v], gain)}</td>" for v, _t, _f in VERSIONS)
    labels = (f"<td>{record['true_label']}</td><td>{record['true_label']}</td>"
              f"<td>{other + ' (label of the borrowed tune)' if other else '–'}</td>")
    rows = []
    for name, title in MODELS:
        cells = []
        for version, _title, _folder in VERSIONS:
            label = answers[name][version].get(record["move"])
            text = html.escape(label or "–")
            cells.append(f"<td><b>{text}</b></td>" if label and label == expected[version] else f"<td>{text}</td>")
        rows.append(f"<tr><th>{title}</th>{''.join(cells)}</tr>")
    head = "".join(f"<th>{title}</th>" for _v, title, _f in VERSIONS)
    return f"""
<section>
  <h2>{number}. &ldquo;{word}&rdquo; <small>({html.escape(record['move'])}; borrowed tune differs by
    {tune_change(record) if twin else 0:.1f} semitones on average)</small></h2>
  <p class="context">{context} <b>{speaker}:</b> <mark>{word}</mark></p>
  <table>
    <tr><th></th>{head}</tr>
    <tr><th>Listen</th>{listen}</tr>
    <tr><th>Label to match</th>{labels}</tr>
    {''.join(rows)}
  </table>
</section>"""


PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Fine-Tuned Answers</title>
<style>
  body {{ font-family: system-ui, sans-serif; max-width: 900px; margin: 2rem auto; padding: 0 16px;
         line-height: 1.5; color: #111; background: #fff; }}
  table {{ border-collapse: collapse; width: 100%; margin-top: .5rem; }}
  th, td {{ border: 1px solid #ccc; padding: 6px 8px; text-align: left; vertical-align: middle; }}
  th {{ font-weight: 600; }}
  td b {{ color: #0a6b2e; }}
  small {{ font-weight: 400; color: #666; }}
  audio {{ width: 100%; max-width: 220px; }}
  .context {{ color: #444; }}
  section {{ margin-bottom: 2.5rem; }}
  @media (prefers-color-scheme: dark) {{
    body {{ color: #eee; background: #161616; }}
    th, td {{ border-color: #444; }}
    td b {{ color: #6fd394; }}
    small, .context {{ color: #bbb; }}
  }}
</style>
</head>
<body>
<h1>Does the fine-tuned 3B model follow the pitch?</h1>
<p>Each clip is played three ways: as recorded, with the pitch held flat at the clip's median,
and with a pitch pattern borrowed from another recording of the same word that had a different
label. The table shows each fine-tuned model's answer (audio + context). &ldquo;Label to
match&rdquo; is the human annotators' label for the original and flat pitch, and the label of
the recording the tune was borrowed from for the borrowed pitch. Bold means the answer matches
it.</p>
<p>The labels say what a short reply is doing in the conversation (HCRC Map Task):</p>
<ul>
{legend}
</ul>
{cards}
<p>On all 2,667 test moves (audio + context): with borrowed pitch, SFT + DPO changed its answer
on 22% of clips and gave the other label on 29% (mean of three seeds); standard LoRA did so on 8%
and 19%. Flattening the pitch lowered
macro-F1 by at most .04 for every model, so most of the accuracy comes from the word and the
context, not the pitch.</p>
</body>
</html>
"""


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, default=RUNS)
    parser.add_argument("--out", type=Path, default=REPO / "demo" / "demo.html")
    parser.add_argument("--move", action="append", help=f"clip to show (default {SLIDE_MOVE}); repeatable")
    parser.add_argument("--count", type=int, default=1, help="extra clips picked automatically")
    parser.add_argument("--seed", type=int, default=0, help="change to pick different clips")
    args = parser.parse_args(argv)

    from baselines.data import load_examples, split_records
    records = split_records("test")
    by_move = {r["move"]: r for r in records}
    twins = {r["move"]: r for r in read_manifest(TRANSPLANT_VARIANT) if r.get("split") == "test"}
    flat_ok = {r["move"] for r in read_manifest(FLAT_VARIANT)}
    runs = find_runs(args.runs)
    missing = [name for name, _ in MODELS if name not in runs]
    if missing:
        sys.exit(f"no finished runs for: {', '.join(missing)}")
    answers = {name: _answers(runs[name][min(runs[name])]) for name, _ in MODELS}

    moves = args.move or [SLIDE_MOVE]
    unknown = [m for m in moves if m not in by_move]
    if unknown:
        sys.exit(f"not in the test split: {', '.join(unknown)}")
    chosen = [by_move[m] for m in moves]
    chosen += pick(records, twins, flat_ok, answers, args.count, args.seed, skip=set(moves))
    examples, _ = load_examples(chosen, context_words=8)
    by_id = {e.sample_id: e for e in examples}
    cards = [_card(i, r, by_id[r["sample_id"]], twins.get(r["move"]), answers)
             for i, r in enumerate(chosen, 1)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    # Key for the labels that appear on the page, in the MEANINGS order.
    used = {r["true_label"] for r in chosen}
    used |= {twins[r["move"]]["twin_label"] for r in chosen if r["move"] in twins}
    used |= {answers[name][v].get(r["move"]) for r in chosen for name, _ in MODELS for v, _t, _f in VERSIONS}
    legend = "\n".join(f"<li><b>{label}</b>: {meaning}</li>" for label, meaning in MEANINGS.items() if label in used)
    args.out.write_text(PAGE.format(cards="".join(cards), legend=legend))
    for r in chosen:
        twin = twins.get(r["move"])
        said = ", ".join(f"{title}: " + " / ".join(answers[name][v].get(r["move"]) or "–" for v, _t, _f in VERSIONS)
                         for name, title in MODELS)
        change = tune_change(r) if twin else 0.0
        print(f"{r['move']:18} {r['word']:7} {r['true_label']} (other: {twin['twin_label'] if twin else '–'}, "
              f"tune change {change:.1f} st)  {said}")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
