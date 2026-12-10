# Zero-shot baselines (`baselines/`)

The baselines run on the clips and split files from `data_loader.py`. They ask
Qwen2.5-Omni-3B for the dialogue-act label of each clip under four conditions.
First results are in `results/initial_zero_shot/`.

The commands below use the earlier configs (`hcrc_native_proposed_v1`, `hcrc_native_six_v1`),
which produced the six-tag results in `results/zero_shot_test/`, `results/zero_shot_scored/` and
`results/zero_shot_scored_7b/`. The final results use the seven-tag padded split
(`hcrc_native_seven_v1.json`) and were produced with
[`kits/updated-top10-baselines-v1/`](../kits/updated-top10-baselines-v1/README.md); they are in
`results/zero_shot_padded_top10/`.

Sample IDs, true labels, class indices, and the prediction row are the shared
ones from `data_loader.py` and `data_writer.py`.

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

# Local Qwen, scoring the six tags that occur for these words instead of generating
<qwen-venv>/Scripts/python -m baselines --backend qwen --split test \
  --config baselines/configs/hcrc_native_six_v1.json --score-labels --conditions all --output <new-dir>

# Every exported instance under a folder
python -m baselines --backend fake --exports exports \
  --config baselines/configs/hcrc_native_proposed_v1.json --output <new-dir>
```

`--score-labels` (Qwen only) does not decode. For each allowed label it
teacher-forces the answer `{"label": "<label>"}<|im_end|>` after the prompt and
sums the answer tokens' log-probs; the prompt and audio run once and their KV
cache is shared by the candidates. The answer is the argmax, so every row is
`ok` unless the input failed, and the per-label log-probs go to
`diagnostics.jsonl` as `label_logprobs` for calibration
(`scripts/zero_shot/calibrate.py`). Experiment IDs get `_scored` after the
model name. `hcrc_native_six_v1.json` keeps the six tags that occur for the ten
target words in the training split.

`--output` has to be a new folder. `--limit N` takes the first N examples.
`--splits-dir` points `--split` at another folder of split files. A `--split`
run ends by passing its `predictions.jsonl` to `DataLoader.check_predictions`
and exits with an error if the file is rejected.

From Python:

```python
from baselines.data import load_examples, split_records
from baselines.prompts import load_config
from baselines.backends import FakeBackend
from baselines.runner import run_experiment

config = load_config("baselines/configs/hcrc_native_proposed_v1.json")
examples, inputs = load_examples(split_records("test"),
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
come from the rows of `DataLoader.load_splits` (`--split`) or a folder scan
(`--exports`).

An instance is rejected if its record is missing or unreadable, has no `move`,
has no `tag/move/target/0` sample ID, is a context window, does not match the
corpus annotation, disagrees with its split row, or duplicates another target.

**Sample IDs.** Predictions are keyed by the clip `sample_id` in the split
files, for example `acknowledge/q2nc1.f.move.76/target/0`.

**True labels.** The sample ID starts with the true tag, and the prediction
row has `true_label`. Neither goes into a prompt. A backend is given the move
key `corpus:conversation:move` in place of the sample ID.

**Audio.** `audio_input.py` opens `instance_N.wav`, checks its length against
the record's `start` and `end`, and crops to the move. If the clip is missing
and the full recording is there, the move is cut from the recording. Otherwise
the row is `missing_audio`.

## Outputs

- `predictions.jsonl` has one row per `(sample_id, experiment_id)`, including
  failures. Each row is written with `DataWriter.append_prediction` and has
  `sample_id`, `experiment_id`, `true_label`, `prediction_label`, `status`.
  `prediction_label` is the class index from `hcrc/label_index.json` on an
  `ok` row and null otherwise.
- `diagnostics.jsonl` has one row per prediction with the condition, the label
  as text, the reason for a failure, the raw output, audio bounds, and with
  `--score-labels` the log-prob of every allowed answer (`label_logprobs`).
- `metadata.json` describes the run: config, prompt version, backend, input
  hashes, class indices, and status counts. Its `status` is `complete` only
  when every row was written.

Experiment IDs are `<backend>_<condition>_<prompt_version>`, for example
`qwen25omni3b_audio_context_zs_prompt_v2`. Fixture runs are prefixed
`fixture_`. The condition is not a column in `predictions.jsonl`. It is in the
experiment ID and in `metadata.json` under `experiments`.

| Status | Reason in `diagnostics.jsonl` | Meaning |
|---|---|---|
| `ok` | `ok` | the response was one allowed label |
| `invalid` | `invalid_output` | the response was not exactly `{"label": <allowed>}` |
| `error` | `missing_audio` | audio condition with no local clip or recording |
| `error` | `input_error` | bad timing, target outside the clip, or an unreadable WAV |
| `error` | `inference_error` | the backend raised an error |

`python -m baselines.convert_legacy <old> <new>` rewrites a predictions file
from before this format (keyed by `corpus:conversation:move`, with
`predicted_label` as text) into these rows without rerunning the model.

Scorers read either format through `baselines/rows.py` (`read_rows`), which
adds `move`, `conversation_id`, `condition` and `predicted_label` (the tag as
text on an `ok` row) to each row. Class indices are decoded with the run's own
table in `metadata.json` when it is next to the predictions, otherwise with
`hcrc/label_index.json`. `evaluation.py`, `finetune.score` and
`finetune.plots` all use it, so a new run is scored with no conversion step.

## Fixture

`baselines/fixtures.py` builds a small synthetic conversation with
`export_conversation`. The fixture run forces one malformed output, one backend
error, and one missing clip, so every status shows up.
`--no-default-fixture-failures` turns the first two off. The audio is tones and
the fake backend's labels are made up.

## What has been run

- All 8,353 clips from the original top-10 export, four conditions, local Qwen.
  The only failures are the audio rows of 115 clips from `q6ec2`, whose source
  recording is incomplete. That run predates the shared row format. Its rows
  were converted, not rerun: see `results/initial_zero_shot/`.
