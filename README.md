# Audio dialogue-act dataset pipeline

This project prepares dialogue-act examples for experiments on conversational
context and prosody. HCRC Map Task is the implemented corpus adapter. A future
Switchboard adapter can provide the same conversation records without changing
selection, label mapping, or evaluation code.

## Setup and checks

Use Python 3.10 or newer from the repository root. The core pipeline and offline
tests use the standard library. Optional scripts require `matplotlib` for plots,
`python-dotenv` and `openai` for audio evaluation, and `python-dotenv` and
`typesafe-sdk` for Jev context selection. Model credentials belong in the
environment or local `.env`: `OPENAI_API_KEY` and `TYPESAFE_API_KEY`.
HCRC recordings use `HCRC_SIGNALS_DIR`, the directory that contains the
`*.mix.wav` files. Example records store source audio as
`$HCRC_SIGNALS_DIR/<filename>`. The export fails if that variable is unset.
There is no default path.

```bash
export HCRC_SIGNALS_DIR=/path/to/signals
```

Corpus-specific commands live in `hcrc/`. Commands shared by every adapter live in
`scripts/`. Run both from the repository root with `python -m`.

```bash
python -m unittest discover -s tests -v
python -m hcrc.maptask_align q1ec1 --limit 10 --no-save
```

The tests use synthetic XML, WAV recordings, a second adapter, and injected model
clients. They do not download data or call model APIs. Optional Jev tests are
skipped if its dependencies are unavailable.

## Export HCRC examples

The default annotation root is
`hcrcmaptask.nxtformatv2-1/maptaskv2-1/Data/`; override it with `--data-dir`.
Audio acquisition remains a separate, explicit operation:

```bash
python -m hcrc.download_maptask q1ec1
python -m dialogue_data q1ec1 --label acknowledge --before 3 \
  --output exports/hcrc-context3 --save-audio
```

Each matching utterance becomes a target. Its context includes up to three
preceding annotated units across both speakers, including other labels. These
units are not necessarily speaker turns. `--after N` includes following units.
`--audio-scope context` is the default; `--audio-scope target` cuts only the target
while retaining selected context in the metadata.

Without `--save-audio`, exports work even when recordings are absent. No audio is
downloaded automatically. Selecting all native labels includes `uncodable`;
use explicit `--label` filters or a mapping to define your experiment's targets.

The output directory is the dialogue-act folder, for example `exports/acknowledge`.
HCRC samples live under
`<output>/conversations/<eye_contact|no_eye_contact>/<familiar|unfamiliar>/<conversation>/`.
The `e` or `n` in the conversation ID is eye contact. Familiarity comes from the
corpus index, not from the ID: in quads 1–4, conversations 3, 4, 7, and 8 are
familiar and 1, 2, 5, and 6 are strangers; quads 5–8 flip that.

- `manifest.jsonl`: one record per target, each with a required `sample_id`;
- `instance_N/instance_N.json`: the same example metadata as a sidecar;
- `instance_N/instance_N.txt`: selected transcript, marking the target;
- `instance_N/instance_N.wav`: optional continuous audio interval;
- `instance_N/before/instance_N.json`, `instance_N/after/instance_N.json`, and
  `instance_N/surrounding/instance_N.json`: a JSON list of six objects, one per
  window from 1 word through 6. Sample JSON and these lists use 2-space
  indentation. `text` is the words in that window, `start` and `end` cover
  those words, and `speakers` gives each speaker's words. `<width>.wav` is that
  window's clip.

```python
from data_loader import Familiarity, SampleQuery, label_diverse_words, load_sample, load_samples

sample = load_sample(
    "exports/acknowledge/conversations/no_eye_contact/familiar/q1nc3/instance_1")
sample.audio_path, sample.text
sample.context["before"][1]["text"]  # target plus one word before it

# eye_contact=True is E in the conversation ID. False is N. Familiarity is the
# corpus index attribute, not a letter. Filters combine with AND.
familiar_eye = load_samples(SampleQuery(
    eye_contact=True, familiar=Familiarity.YES, word="right"))
diverse = label_diverse_words(eye_contact=False, familiar="familiar")
diverse[0].word, diverse[0].label_count, diverse[0].labels
```

`label_diverse_words` reads the annotations, so a word can count under every
dialogue act, not only acknowledge. Words with the most distinct labels come
first. `labels` maps each label to the number of utterances containing the word.
`ambiguous_words()` prints words that occur in at least two conversations and
under at least two labels. Pass a word or a move ID for that distribution.

Export records do not include label descriptions. Those descriptions stay in
`hcrc/maptask_move_labels.json`, outside `exports/`.

Opaque IDs are escaped for filenames and preserved in metadata. Use a separate
output root for each experiment; existing files require `--overwrite`.
Metadata-only overwrites cannot silently reuse an older WAV with new annotations.

```bash
python -m scripts.analyze_move_lengths --clips-dir exports/hcrc-context3 --summary-only
python -m scripts.test_audio path/to/example.wav --dry-run
python -m scripts.test_audio path/to/example.wav
```

The last command sends audio to the configured model and may incur API charges.
`--dry-run` prints the prompt without contacting a service. Evaluation reads the
sidecar's label descriptions, speakers, and target timing; gold text and labels
are retained for scoring and are not included as answers in the prompt.

## Look up words across dialogue acts

```bash
python -m scripts.analyze_word right
python -m scripts.analyze_word right --json
python -m scripts.analyze_word right --output reports/right.json --plot plots/right.png
python -m scripts.analyze_word okay -c 'q1*' --exclude-label uncodable
```

The command searches **all annotated conversations**, including conversations
without downloaded audio. The default output is a readable summary; `--json`
prints the complete report, and `--output` saves it. `--plot` creates a two-panel
figure showing occurrences and distinct conversations per label. Plotting requires
`matplotlib` in the active Python environment; JSON and summaries need no extra
dependencies.

The report includes total token occurrences, distinct matching utterances,
conversation IDs and counts, label names and counts, counts per conversation,
and up to three example utterances per label. Repeating a word twice in one
utterance counts as two occurrences but only one utterance. A conversation can
contribute to several label counts. `--examples N` adjusts the examples per label.

Matching is case-insensitive by default (`--case-sensitive` preserves case),
normalizes Unicode and curly apostrophes, and ignores surrounding punctuation.
Internal apostrophes and hyphens are retained: `right` does not match `bright`,
`rightly`, or `right-hand`. Annotated word text is preferred; transcripts are
tokenized when word records are absent. Multiword annotation records such as
`all right` are split into lexical tokens; their matches retain the source record's
ID and interval, which may cover the whole phrase. No word timestamps are invented.

Labels describe the **containing utterance**. `multi_label_candidate` is true
when a word appears under more than one label; this identifies candidates for
inspection, not established pragmatic ambiguity. Inspect the counts and examples
to distinguish standalone uses from words inside longer utterances. Native labels,
including `uncodable`, are included unless excluded explicitly. Use
`--exclude-label uncodable` to omit it, or `--mapping mapping.json --label-space
mapped` to analyze an explicit mapped taxonomy.

The shared function works with any adapter:

```python
from dialogue_data.word_stats import analyze_word

report = analyze_word(adapter, "right", exclude_labels={"uncodable"})
```

## Identify short utterances and split conversations

```bash
python -m scripts.select_short --label acknowledge
python -m scripts.select_short --label acknowledge --json
python -m scripts.select_short --label acknowledge --output reports/short.json
python -m scripts.select_short --label acknowledge -c 'q1*' --exclude-label uncodable
python -m scripts.select_short --label acknowledge --eye-contact no --familiar yes --quad 1
python -m scripts.select_short --label acknowledge --group a --number 3
```

`--label` is required. The report includes only utterances whose native
dialogue-act tag is exactly that string. There is no default tag.
The command scans annotated conversations and does not read audio or call a model.
Design filters come from the HCRC corpus index and combine with AND: `--eye-contact`
and `--familiar` accept `yes`, `no`, or `all`; `--quad`, `--group` (`a` or `b`),
`--map`, and `--number` are repeatable. Omitting a filter includes every value.
`-c` still accepts conversation IDs and globs.
An utterance is short when it contains one, two, or three lexical tokens.
A phrase is kept only when it appears in at least 10 conversations
(`--min-conversations`).
Punctuation-only utterances are omitted. The lexical form is the whole utterance
after the same normalization used for word lookup, so `Yeah!` and `yeah` share
`yeah`, while `rightly` and `oh right` stay distinct. Annotated words are
preferred; a transcript is tokenized only when word records are absent. No word
timestamps are invented.

`multi_label` is true when that full form occurs under more than one native
dialogue-act label. With `--label`, the listed utterances and labels are only
the requested tag. Native labels, including `uncodable`, can be that tag;
`--exclude-label` still omits a tag when you name it. This report does not
apply a label mapping. The scan, form grouping, and split functions in
`dialogue_data/short_utterances.py` are stubs to implement.

Conversations that contain at least one kept short utterance are divided into train,
validation, and test. The split is by conversation, uses seed 576, and assigns
80/10/10 with the largest-remainder method. Equal fractional parts prefer train,
then validation, then test. Conversations with only longer utterances are left
out. The same conversation is never placed in two splits, and repeating the
command yields the same assignment.

```python
from dialogue_data.short_utterances import summarize_short

report = summarize_short(adapter, label="acknowledge", exclude_labels={"uncodable"})
```

## Shared API and adapter boundary

```python
from dialogue_data.adapters import HCRCAdapter
from dialogue_data.export import write_example
from dialogue_data.selection import select_examples, word_example

conversation = HCRCAdapter().load_conversation("q1ec1")
examples = select_examples(conversation, labels=["instruct"], before=2)
example = next(examples)
write_example(conversation, example, "exports/demo/first", save_audio=True)

word = word_example(conversation, "q1ec1.g.move.24", word=1, before=5, after=2)
write_example(conversation, word, "exports/demo/word", save_audio=True)
```

`dialogue_data/adapters/base.py` defines two methods: `list_conversations()` and
`load_conversation(id)`. The latter returns a `Conversation` with:

- ordered `Utterance` records, native labels, words, and optional timestamps;
- opaque conversation, utterance, speaker, and word IDs;
- optional speaker roles and recording references;
- label descriptions, corpus setting, and source metadata.

Utterance IDs and word IDs must each be unique within a conversation. The adapter
defines utterance order; HCRC preserves the previous `(start, end)` ordering and
retains each speaker's XML position and annotation flags. No shared function
parses an ID to discover its conversation or speaker.

`models.py` contains records; `selection.py` handles filtering and windows;
`labels.py` handles mappings; `audio.py` handles recordings; `export.py` handles
example metadata and artifacts. Model-specific selection stays in
`scripts/context_select.py`, outside corpus loading.

## Labels and experimental provenance

Native labels are never replaced. `LabelMapping` adds `mapped_label`, records its
name/version/table, and explicitly handles unknown labels (`error`, `exclude`, or
`identity`). A `null` mapping excludes a target while keeping it available as
context. For example, a mapping JSON can contain:

```json
{
  "name": "hcrc-acknowledgment-subset",
  "version": "1",
  "labels": {"acknowledge": "acknowledge"},
  "unknown": "exclude"
}
```

Pass `--mapping mapping.json --label-space mapped` to use it, or call
`mapping.apply(conversation)` in Python. There is deliberately no assumed
HCRC-to-SwDA equivalence table.

`scripts.context_select.select_window(conversation, target_id, word=0)` accepts shared
conversations and keeps the existing Jev scoring algorithm. Use `save_selection`
to save its chosen example and scores. Its provenance records
`strategy=jev-text-gold-label`: it sees text and the correct label. Treat this as
a distinct experimental policy from fixed context selection. The existing HCRC
CLI remains available and supports `--conversation` and `--data-dir`.

## Timing, audio, and compatibility

All timestamps use seconds on the conversation timeline. `AudioSource` records a
path, an optional timeline offset, and any verified speaker-channel associations.
WAV extraction preserves channels and sample rate unless requested otherwise;
`--mono` and `--rate` retain the original 16-bit conversion and linear resampler.
Sidecars record requested intervals, actual frame-aligned bounds, and conversions.

Audio spans are continuous: pauses, intervening speech, and overlapping speakers
remain audible. “Preceding” means earlier in annotation order, not necessarily
finished before the target. Fully untimed words can form text windows in sequence
order; partially timed word streams fail explicitly. Audio extraction requires
alignment and an available recording. Context spanning multiple recording sources
requires an explicit mixing/alignment step, which is not implemented here.

`hcrc/maptask_align.py` keeps its existing HCRC API, CLI, legacy `Move` shape, manifest
format, and output paths. Its legacy label export still saves target-only audio
when `context` metadata is requested; use the new API for explicit audio scope.
`scripts/test_audio.py` supports older HCRC WAV/TXT pairs, and the analyzer reads both
manifest layouts. Missing durations are omitted from duration statistics and
reported through a separate timed count. Choose one experiment root when plotting
to avoid pooling different policies or label taxonomies.

Implement `adapters/swda.py` only after inspecting the available annotations,
recordings, and alignment. Missing audio/timing is represented by `None`; it is
never inferred from transcript length. The shared pipeline currently decodes WAV
only; another recording format would need a decoder at the audio boundary.
