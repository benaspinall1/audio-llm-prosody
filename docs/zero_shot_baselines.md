# Zero-shot baselines (`baselines/`)

The baselines run on the clips and split files from `data_loader.py`. They ask
Qwen2.5-Omni-3B for the dialogue-act label of each clip under four conditions.
First results are in `results/initial_zero_shot/`.

The label set, context length, sample IDs, and prediction format are proposals
until the team agrees on them.

## Commands

Run from the repository root.

```bash
# Tests
python -m unittest discover -s tests

# Fixture run: synthetic tones and a fake backend, to check the pipeline
python -m baselines --backend fake --fixture --conditions all --output <new-dir>

# A split from exports/splits, fake backend
python -m baselines --backend fake --split test \
  --config baselines/configs/hcrc_native_proposed_v1.json --output <new-dir>

# Local Qwen (separate environment, see baselines/requirements-qwen.txt)
<qwen-venv>/Scripts/python -m baselines --backend qwen --split test \
  --config baselines/configs/hcrc_native_proposed_v1.json --conditions all --output <new-dir>

# Every exported instance under a folder
python -m baselines --backend fake --exports exports \
  --config baselines/configs/hcrc_native_proposed_v1.json --output <new-dir>
```

`--output` has to be a new folder. `--limit N` takes the first N examples.
`--splits-dir` points `--split` at another folder of split files.

From Python:

```python
from baselines.data import load_examples, split_directories
from baselines.prompts import load_config
from baselines.backends import FakeBackend
from baselines.runner import run_experiment

config = load_config("baselines/configs/hcrc_native_proposed_v1.json")
examples, inputs = load_examples(split_directories("test"),
                                 context_words=config["context_policy"]["before"])
run_experiment(examples, config, FakeBackend(), "runs/demo", inputs_provenance=inputs)
```

## Conditions

| Condition | Target | Context |
|---|---|---|
| `text_only` | target text | none |
| `text_context` | target text | up to 8 preceding words, grouped by speaker |
| `audio_only` | target audio | none |
| `audio_context` | target audio | same preceding words as `text_context` |

All four use the same system prompt, label list, and output format
(`{"label": "<label>"}`). The audio conditions do not get the target text.
The prompt version is `zs_prompt_v2`.

Context is the 8 words before the target, as text, shown like
`g: "starting at the top of"`. The exported `before` window also contains the
target words, so the window is rebuilt from the corpus annotations without them
and checked against the exported one.

`audio_context` gives the context as text, not audio. The exported context
audio (`before/N.wav`) includes the target.

## Input

`baselines/data.py` reads the instance folders written by `download_instances`:
`<tag>/conversations/.../<conversation>/instance_N/instance_N.json`. Instances
come from the split files (`--split`) or a folder scan (`--exports`).

An instance is rejected if its record is missing or unreadable, has no `move`,
is a context window, does not match the corpus annotation, or duplicates
another target.

**True labels.** The export stores the true label in the clip `sample_id`, the
folder path, `instance_N.txt`, and the record's `true_label` field. None of
these go into a prompt or an output file.

**Sample IDs.** Predictions are keyed by `corpus:conversation:move`, for
example `hcrc:q5ec1:q5ec1.f.move.2`. To join with the export, match the part
after the second colon to the record's `move`.

**Audio.** `audio_input.py` opens `instance_N.wav`, checks its length against
the record's `start` and `end`, and crops to the move. If the clip is missing
and the full recording is there, the move is cut from the recording. Otherwise
the row is `missing_audio`.

## Outputs

- `predictions.jsonl` has one row per `(sample_id, experiment_id)`, including
  failures: `sample_id`, `experiment_id`, `condition`, `predicted_label`,
  `status`.
- `diagnostics.jsonl` has the same keys plus the raw output, error detail, and
  audio bounds.
- `metadata.json` describes the run: config, prompt version, backend, input
  hashes, and status counts. Its `status` is `complete` only when every row
  was written.

Experiment IDs are `<backend>_<condition>_<prompt_version>`, for example
`qwen25omni3b_audio_context_zs_prompt_v2`. Fixture runs are prefixed
`fixture_`.

| Status | Meaning |
|---|---|
| `ok` | the response was one allowed label |
| `invalid_output` | the response was not exactly `{"label": <allowed>}` |
| `missing_audio` | audio condition with no local clip or recording |
| `input_error` | bad timing, target outside the clip, or an unreadable WAV |
| `inference_error` | the backend raised an error |

## Fixture

`baselines/fixtures.py` builds a small synthetic conversation with
`export_conversation`. The fixture run forces one malformed output, one backend
error, and one missing clip, so every status shows up.
`--no-default-fixture-failures` turns the first two off. The audio is tones and
the fake backend's labels are made up.

## What has been run

- 104 tests pass, with system Python and in the Qwen environment.
- All 8,353 clips from `download_all(top_n=10)`, four conditions, local Qwen.
  The only failures are the audio rows of 115 clips from `q6ec2`, whose source
  recording is incomplete.
