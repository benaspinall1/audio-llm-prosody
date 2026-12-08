# Audio dialogue-act dataset pipeline

This project prepares HCRC Map Task dialogue-act clips for experiments on
conversational context and prosody. Teammates should use these files:

- `data_loader.py` is the read API. Import `DataLoader`. It loads clips, finds a word,
  and downloads instances.
- `data_writer.py` is the write API. Import `DataWriter`. It writes a variant
  and the train, eval, and test lists.
- `data_pipeline_demo.py` walks through both. It loads the word `aye`, and the
  writer steps are there to look at, including a fake training loop.

## The demo

`data_pipeline_demo.py` is just a demo. It walks through an example of loading
the word `aye` and downloading it, so the shape of the calls is easy to see.
It also goes through a fake training loop, the one in section 9. There is
no model.

## Calling the loader yourself

`loader = DataLoader()` holds `exports`. `loader.min_conversations` is 8.
After `load_splits`, the records are `loader.train`,
`loader.eval`, and `loader.test`. `eval` is the validation split.

| Method | Parameters | Explanation |
| --- | --- | --- |
| `load_sample` | `sample` | `sample` is a `tag/move/direction/width` id. The dialogue-act tag is the first part, and the clip is read from `exports/<tag>`. Returns the clip; `context` maps `before`, `after`, and `surrounding` to word windows 1 through 8. |
| `find_instances` | `word`, `export_root` | One `WordInstance` (`sample_id`, `directory`, `move`) per exported target whose whole text is `word`. `export_root` limits the scan and defaults to `loader.exports`. |
| `top_short_phrases` | `top_n=10`, `max_tokens=1` | Ranks short forms across every dialogue-act tag. A form is kept only when it occurs in at least `loader.min_conversations` conversations. `max_tokens` is the longest phrase, in tokens. The default is 1. Returns the top `top_n` forms and their counts. |
| `select_short` | `dialogue_act`, `max_tokens=1` | Short forms kept for one tag, using `loader.min_conversations`. |
| `assign_splits` | `conversation_ids`, `ratios`, `seed=576` | Assigns conversations to train, validation, and test. The default shares are 80/10/10. |
| `load_splits` | `split_dir` | Reads the split files and stores them on `loader.train`, `loader.eval`, and `loader.test`. Each record has `word`, `sample_id`, `move`, and a `directory` relative to the repository root. `split_dir` defaults to `exports/splits`. |
| `download_instances` | `word`, `dialogue_act` | Exports that short form under that tag, using `loader.min_conversations`. |
| `download_all` | `top_n=10` | Downloads the top short phrases, using `loader.min_conversations`. It is meant to be run on ASU Sol. |
| `load_label_descriptions` | `path` | Reads the dialogue-act tag names. `path` defaults to the corpus label file. |
| `show_act_tags` | `word` | Looks up `word` and returns a tuple of `(label, conversations)` for every dialogue-act label it occurs under, highest conversation count first. |

## Calling the writer

`writer = DataWriter()`.

| Method | Parameters | Explanation |
| --- | --- | --- |
| `write_instance_splits` | `output_dir` | Reads every exported clip under `exports` and writes train, eval, and test. A conversation's clips stay together. `output_dir` defaults to `exports/splits`. Call `loader.load_splits` to read them back. |
| `write_variant` | `sample`, `audio`, `variant_id` | Saves an altered wav next to the original clip. |

## Where the clips live

Checked-in audio for the demo is `mmhmm` tagged `acknowledge`:

`exports/acknowledge/conversations/<eye_contact|no_eye_contact>/<familiar|unfamiliar>/<conversation>/instance_N/`

The `e` or `n` in a conversation ID such as `q1ec3` is eye contact. Familiarity
comes from the corpus index, not from the ID.

Inside each instance folder:

- `instance_N.json` is the target. `sample_id` is `tag/move/direction/width`,
  for example `acknowledge/q1ec3.f.move.10/target/0`. `move` is the move path.
  `audio` is `instance_N.wav`.
- `instance_N.txt` is the transcript.
- `instance_N.wav` is the target clip.
- `before/`, `after/`, and `surrounding/` each hold `instance_N.json`, a list
  of eight windows, plus `<width>.wav` for each window.

`exports/splits/train.json`, `eval.json`, and `test.json` are the split lists.
The demo rewrites them for `mmhmm` under `acknowledge`.

## Setup

Use Python 3.10 or newer from the repository root. The loader uses the
standard library plus the corpus files already in the checkout. Mix
recordings are read from `hcrcmaptask.nxtformatv2-1/maptaskv2-1/Data/signals`
under that root.

Each mix file is stereo. The pipeline uses channel 0 for the giver and
channel 1 for the follower. `docs/hcrc_channels.md` describes the check
that reads a mix file before it reports agreement.

## Zero-shot baselines and listening test

`python -m baselines` runs Qwen2.5-Omni-3B on the exported clips under four input
conditions (text only, text + context, audio only, audio + context). Usage, the
prompt, and the prediction format are in `docs/zero_shot_baselines.md`; the model's
Python dependencies are in `baselines/requirements-qwen.txt`.

The greedy 3B scores and figures are in `results/zero_shot_test/`. They can be
recomputed from the committed prediction files without audio or a GPU:

```bash
pip install numpy scikit-learn matplotlib
python scripts/zero_shot/score_test_split.py
python scripts/zero_shot/score_listening.py
python scripts/zero_shot/plot_figures.py
```

`results/zero_shot_test/README.md` describes each file, the split, and how the
pitch-flattened and pitch-transplanted clips were made.

`results/zero_shot_scored/` reruns the same model with `--score-labels`: it scores the
six tags that occur for these words by likelihood instead of generating, and divides out
the model's mean preference over the training clips (rule chosen on the eval split).
Macro-F1 on test rises from 0.12-0.26 to 0.32-0.40. Its README lists the commands;
`scripts/zero_shot/export_logprobs.py` copies the scores out of the run folders and
`scripts/zero_shot/calibrate.py` does the rest without a GPU.

For the [7B results and paired comparison with 3B](results/zero_shot_scored_7b/README.md),
both models used the frozen 8,353-clip cohort from `results/initial_zero_shot/`.
A fresh top-10 export uses a different word-selection rule and is not a substitute for this split.
