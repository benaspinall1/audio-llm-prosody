# Repository Guidelines

## Project Structure & Module Organization

This repository processes HCRC Map Task dialogues for audio classification and context selection. Python modules live at the repository root:

- `maptask_align.py`: joins XML annotations, selects dialogue moves and word windows, and exports audio clips.
- `context_select.py`: uses TypeSafe Jev to select sufficient word context.
- `download_maptask.py`: downloads dialogue recordings.
- `analyze_move_lengths.py`: summarizes exported manifests and plots distributions.
- `test_audio.py`: manually evaluates a clip through the OpenAI API.

Corpus annotations and recordings reside in `hcrcmaptask.nxtformatv2-1/maptaskv2-1/Data/`. Generated WAV files, transcripts, and `manifest.jsonl` files go under `clips/<dialogue>/<label>/`; aggregate plots go in `plots/`. Label descriptions are in `maptask_move_labels.json`.

## Build, Test, and Development Commands

Run commands from the repository root using a Python environment with the required dependencies. There is no build step or dependency manifest; external imports include `matplotlib`, `python-dotenv`, `openai`, and `typesafe_sdk`.

- `python download_maptask.py q1ec1`: download one dialogue's audio.
- `python maptask_align.py q1ec1 --limit 10 --no-save`: inspect ten aligned moves without writing outputs.
- `python maptask_align.py --export instruct -c q1ec1`: export instruction-move metadata.
- `python analyze_move_lengths.py`: summarize manifests and create `plots/move_lengths.png`.
- `python context_select.py --move q1ec1.g.move.24 --word 1`: select context through TypeSafe and save results.
- `python test_audio.py <clip.wav>`: submit a clip for transcription and classification.

## Coding Style & Naming Conventions

Follow existing four-space indentation, `snake_case` functions and variables, `PascalCase` dataclasses, and uppercase constants. Use `pathlib.Path` for paths, keep reusable processing separate from CLI parsing, and document CLI examples in module docstrings. No formatter or linter configuration is present. Preserve corpus identifiers such as `q1ec1.g.move.24`; word indices are zero-based.

## Testing Guidelines

No automated test suite or coverage threshold is configured. Validate alignment changes with the inspection command above and check timestamps, speaker labels, and word-window boundaries. `test_audio.py` performs a live API call at module scope; do not treat it as an isolated unit test. For new offline tests, use `tests/test_<module>.py` and mock external services.

## Commit & Pull Request Guidelines

Git history is unavailable in this workspace, so existing commit conventions cannot be verified. Use concise imperative subjects, such as `Fix word-window boundary selection`. PRs should explain behavior changes, include reproduction and validation commands, link relevant issues, and show sample output when formats change.

## Configuration & Data Handling

Keep `OPENAI_API_KEY` and `TYPESAFE_API_KEY` in the environment or local `.env`; `AUDIO_MODEL` selects the audio model. Never commit credentials. Keep bulk recordings and generated clips out of unrelated changes, and record model settings when reporting evaluation results.
