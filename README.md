# Audio dialogue-act dataset pipeline

This project prepares HCRC Map Task dialogue-act clips for experiments on
conversational context and prosody. Teammates should use two files:

- `data_loader.py` is the API. Import `DataLoader`. It loads clips, finds a word,
  downloads instances, and writes the train, eval, and test lists.
- `data_loader_demo.py` is a short walkthrough of that API. It loads the word
  `aye` and downloads it, then steps through a fake training loop. It is there
  to look at.

## The demo

`data_loader_demo.py` is just a demo. It walks through an example of loading
the word `aye` and downloading it, so the shape of the calls is easy to see.
It also goes through a fake training loop, the one in section 9. There is
no model.

## Calling the loader yourself

`loader = DataLoader(min_conversations=10)` holds `exports` and `min_conversations`.
After `load_splits` or `write_instance_splits`, the records are `loader.train`,
`loader.eval`, and `loader.test`. `eval` is the validation split.

| Method | Parameters | Explanation |
| --- | --- | --- |
| `load_sample` | `sample` | `sample` is a `tag/move/direction/width` id. The dialogue-act tag is the first part, and the clip is read from `exports/<tag>`. Returns the clip; `context` maps `before`, `after`, and `surrounding` to word windows 1 through 8. |
| `find_instances` | `word`, `export_root` | One `WordInstance` (`sample_id`, `directory`, `move`) per exported target whose whole text is `word`. `export_root` limits the scan and defaults to `loader.exports`. |
| `top_short_phrases` | `top_n=10`, `min_conversations`, `max_tokens=1` | Ranks short forms across every dialogue-act tag. A form is kept only when it occurs in at least `min_conversations` conversations. That cutoff defaults to `loader.min_conversations`. `max_tokens` is the longest phrase, in tokens. The default is 1. Returns the top `top_n` forms and their counts. |
| `select_short` | `dialogue_act`, `max_tokens=1`, `min_conversations` | Short forms kept for one tag. `min_conversations` defaults to `loader.min_conversations`. |
| `assign_splits` | `conversation_ids`, `ratios`, `seed=576` | Assigns conversations to train, validation, and test. The default shares are 80/10/10. |
| `write_instance_splits` | `output_dir` | Reads every exported clip under `exports`. Nothing is dropped. Each dialogue-act tag is spread as evenly as possible across train, eval, and test, and a conversation's clips stay together. Stores the records on `loader.train`, `loader.eval`, and `loader.test`. `output_dir` defaults to `exports/splits`. |
| `load_splits` | `split_dir` | Reads the split files and stores them on `loader.train`, `loader.eval`, and `loader.test`. Each record has `word`, `sample_id`, `move`, and a `directory` relative to the repository root. `split_dir` defaults to `exports/splits`. |
| `load_label_descriptions` | `path` | Reads the dialogue-act tag names. `path` defaults to the corpus label file. |
| `download_instances` | `word`, `dialogue_act`, `min_conversations` | Exports that short form under that tag, into `exports/<dialogue_act>`. `min_conversations` defaults to `loader.min_conversations`. A missing mix is downloaded for the cut, then removed. A clip whose instance folder is already on disk is skipped. Uncomment the demo call to download. |
| `download_all` | `top_n=10`, `min_conversations` | Downloads every instance of the top short phrases, under every tag that keeps each form. Clips already on disk are skipped. `min_conversations` defaults to `loader.min_conversations`. It downloads a lot of data, so it is meant to be run on ASU Sol. |
| `show_act_tags` | `word` | Looks up `word` and returns a tuple of `(label, conversations)` for every dialogue-act label it occurs under, highest conversation count first. |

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
