"""Manually evaluate a WAV, preferring its corpus-neutral JSON sidecar.

Usage: python -m scripts.test_audio clip.wav [--metadata example.json] [--dry-run]
Legacy HCRC WAV/TXT pairs remain supported. Importing this module makes no API call.
"""

import argparse
import base64
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CLIP = ROOT / "clips/q1ec1/instruct/context/q1ec1.g.move.24.w1.b5.a6.wav"


def _label_descriptions():
    from dialogue_data.adapters.hcrc import LABELS_FILE
    from dialogue_data.labels import load_label_descriptions
    return load_label_descriptions(LABELS_FILE, excluded={"uncodable"})


def load_metadata(clip, metadata_path=None):
    clip = Path(clip)
    sidecar = Path(metadata_path) if metadata_path else clip.with_suffix(".json")
    if sidecar.exists():
        metadata = json.loads(sidecar.read_text())
        if "schema_version" in metadata or not ({"sample_id", "text"} & metadata.keys()):
            raise ValueError("example metadata must include text or sample_id, and no schema version")
        return metadata
    elif metadata_path:
        raise FileNotFoundError(sidecar)

    # Compatibility with old HCRC exports that only have a human-readable TXT.
    from dialogue_data.adapters.hcrc import DESCRIPTION, LABELS_FILE, SPEAKERS
    from dialogue_data.labels import load_label_descriptions

    expected_word = expected_label = None
    txt = clip.with_suffix(".txt")
    if txt.exists():
        for line in txt.read_text().splitlines():
            if line.startswith(">>"):
                label = re.search(r"\((\w+)\):", line)
                word = re.search(r"\*(.+?)\*", line)
                expected_label = label.group(1) if label else None
                expected_word = word.group(1) if word else None
    counts = re.search(r"\.b(\d+)(?:\.a\d+)?$", clip.stem)
    return {
        "corpus_description": DESCRIPTION, "speakers": SPEAKERS,
        "label_descriptions": load_label_descriptions(LABELS_FILE, excluded={"uncodable"}),
        "label": expected_label, "target_word": expected_word,
        "legacy_words_before": int(counts.group(1)) if counts else None,
    }


def target_instruction(metadata):
    """Locate the target without disclosing its transcript or gold label."""
    target = metadata.get("target", {})
    anchors = set(metadata.get("anchor_word_ids", []))
    words = [word for word in target.get("words", []) if word["id"] in anchors]
    start, end = metadata.get("target_start"), metadata.get("target_end")
    if words and all(word.get("start") is not None and word.get("end") is not None for word in words):
        start, end = min(w["start"] for w in words), max(w["end"] for w in words)
    clip_start = metadata.get("audio_extraction", {}).get("start", metadata.get("clip_start"))
    if start is not None and end is not None and clip_start is not None:
        unit = "word" if len(anchors) == 1 else "utterance"
        return f"The target {unit} spans approximately {start - clip_start:.3f}–{end - clip_start:.3f} seconds in this clip."
    positions = metadata.get("selection", {}).get("anchor_positions", [])
    if len(positions) == 1:
        return f"The target is word number {positions[0] + 1} in the annotated word sequence."
    before = metadata.get("legacy_words_before")
    if before is not None:
        return f"The target word is word number {before + 1} in the clip ({before} words are spoken before it)."
    return "The target is the main utterance in the clip."


def build_prompt(metadata):
    labels = metadata.get("label_descriptions") or _label_descriptions()
    if not labels:
        raise ValueError("no label descriptions in hcrc/maptask_move_labels.json")
    label_lines = "\n".join(f"- {name}: {description}" for name, description in labels.items())
    speakers = metadata.get("speakers", {})
    speaker_options = list(dict.fromkeys(role or sid for sid, role in speakers.items()))
    return f"""{metadata.get('corpus_description') or 'This audio contains a conversation.'}

{target_instruction(metadata)}

1. Transcribe everything that is said in the clip.
2. Identify the target word, if a single word is specified.
3. Classify the dialogue act containing the target using exactly one of these labels:
{label_lines}

Speaker identifiers: {json.dumps(speaker_options)}.
Respond with only a JSON object:
{{"transcript": "...", "word": "...", "speaker": "...", "label": "...", "reason": "..."}}"""


def evaluate_clip(clip, metadata, client, model):
    """Inject a client so request construction can be tested without network access."""
    audio_b64 = base64.b64encode(Path(clip).read_bytes()).decode("utf-8")
    response = client.chat.completions.create(
        model=model, modalities=["text"],
        messages=[{"role": "user", "content": [
            {"type": "text", "text": build_prompt(metadata)},
            {"type": "input_audio", "input_audio": {"data": audio_b64, "format": "wav"}},
        ]}], temperature=0,
    )
    return response.choices[0].message.content


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip", nargs="?", type=Path, default=DEFAULT_CLIP)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--model")
    parser.add_argument("--dry-run", action="store_true", help="print prompt without calling an API")
    args = parser.parse_args(argv)
    try:
        metadata = load_metadata(args.clip, args.metadata)
        prompt = build_prompt(metadata)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    if args.dry_run:
        print(prompt)
        return

    import os
    from dotenv import load_dotenv
    from openai import APIError, OpenAI

    load_dotenv(ROOT / ".env")
    model = args.model or os.environ.get("AUDIO_MODEL", "gpt-audio")
    print(f"Model: {model}\nClip: {args.clip}")
    try:
        content = evaluate_clip(args.clip, metadata, OpenAI(), model)
    except (APIError, OSError) as error:
        parser.exit(1, f"Audio evaluation failed: {error}\n")
    print("Model response:", content)
    match = re.search(r"\{.*\}", content or "", re.DOTALL)
    try:
        answer = json.loads(match.group(0)) if match else {}
        if not isinstance(answer, dict):
            answer = {}
    except json.JSONDecodeError:
        answer = {}
    for field in ("word", "label"):
        expected = metadata.get("target_word" if field == "word" else "label")
        if expected is not None:
            got = str(answer.get(field, "")).strip().lower()
            result = "OK" if got == expected.lower() else "MISS"
            print(f"{field}: expected {expected!r}, got {got!r} -> {result}")


if __name__ == "__main__":
    main()
