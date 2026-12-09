"""Walk-through of the data pipeline for the group.

Run from the repository root:

    python data_pipeline_demo.py

There is no model in this file. Section 9 pretends to train, then appends
one prediction row. Section 3 really does download, so don't run this if
you don't want new clips under exports. Section 5 stays commented. That
download is the long one. Run it on ASU Sol.

load_samples is not called. It walks every conversation and stops at the
first clip missing its context files. Most exports are in that state: the
target JSON and wav are there, and before, after, and surrounding are not.
A query for eye contact, familiar speakers, and the word "right" raises
FileNotFoundError on q4ec3/instance_1, which has no before/instance_1.json.

Read it from the top. The helpers at the bottom only format the console.

Member 1 is this pipeline. Member 2 writes the prompts (text, text plus
context, audio, audio plus context). Member 3 alters a clip and keeps the
new wav next to the original. Member 4 scores prediction rows. Member 5
trains, and leaves test held out.

Who wants which section:
    1, 2     Member 2. The words and the tags a prompt has to allow.
    3, 5     Whole group. The clips on disk. Section 5 is not run here.
    6        Member 2. Sample ids. Member 3 uses the same folders.
    7, 8     Member 5. The splits. Member 4 scores eval and test.
    9        Member 5 for the loop. Member 4 for the prediction row.
    10       Member 5. Word-window context. Member 2 uses the same windows.
    11       Member 3. A variant next to the original wav.
    12       Member 4. Preflight before scoring.

The last section loads padded target clips. Member 5 uses it.
start and end stay the word times.
"""

import json
from pathlib import Path

from data_loader import DataLoader
from data_writer import DataWriter



def demo():

    loader = DataLoader()
    writer = DataWriter()

    # NOTE: This call ranks the one-word forms that show up in at least loader.min_conversations
    # conversations, most common first. 
    section(
        "1. The most common ambiguous words and how often each one is said",
        "Member 2. Words the prompts are about.",
    )
    phrases = loader.top_short_phrases(top_n=10, max_tokens=1)
    print(phrases)
 
    word = phrases[-1][0]  # This list is sorted on occurrence count so im taking the last one here for demo purposes (faster downlaod)
    # NOTE: This call lists every dialogue act that uses the word, and how many conversations it shows up in.
    section(
        f"2. Which dialogue acts use '{word}', and in how many conversations",
        "Member 2. Which tags this word can be.",
    )
    act_tags = tuple(
        (label, count)
        for label, count in loader.show_act_tags(word)
        if count >= loader.min_conversations
        and word in loader.select_short(label)
    )
    print(act_tags)

    tag = act_tags[-1][0]  # This list is sorted on occurrence count so im taking the last one here for demo purposes (faster downlaod)

    # NOTE: This call downloads the full conversation mix, cuts the clips, and writes them under exports/<tag>/.../instance_1.json 
    # and instance_1.wav and deletes the full conversation mix to save space. 
    section(
        f"3. Download the '{word}' clips tagged '{tag}'",
        "Whole group. This writes the clips the later sections read.",
    )
    # loader.download_instances(word, tag)

    # NOTE: This call is a full version of the download_instances call above. All occurences of all phrases from section 1 are downloaded.
    section(
        "4. Download every ambiguous word. Skipped here because it takes a long time.",
        "Whole group. Commented out. Run download_all on ASU Sol.",
    )
    print(f"loader.download_all(top_n=10, min_conversations={loader.min_conversations})")
    # loader.download_all(top_n=10)

    # NOTE: This demos a reverse lookup of the instances indexed on the word and dialogue act tag. sample_id is tag/move/direction/width.
    # The first 8 are printed so the console stays readable.
    section(
        f"5. Find exported '{tag}' clips whose whole text is '{word}'",
        "Member 2. Sample ids for a run. Member 3 uses the same folders.",
    )
    instances = loader.find_instances(word, f"exports/{tag}")
    print("count:", len(instances))
    for item in instances[:8]:
        print(item.sample_id)
        print(" ", item.directory)
    if len(instances) > 8:
        print(f"... {len(instances) - 8} more")


    # NOTE: This call writes train, eval, and test for every clip under exports.
    # A conversation's clips stay together. The validation file is eval.json, and the loader calls it eval.
    section(
        "6. Split every exported clip into train, eval, and test",
        "Member 5. Train on train. Leave test alone. Member 4 scores eval and test.",
    )
    print("writer.write_instance_splits()")
    written = writer.write_instance_splits()
    for name in ("train", "validation", "test"):
        item = written[name]
        print(f"{name}: {item['count']} instances -> {item['path']}")

    # NOTE: This call reads those split files back onto loader.train, loader.eval, and loader.test.
    # prediction_label is null until a model writes one. variant_id is "original" until an altered wav is saved.
    section(
        "7. Read the train, eval, and test lists",
        "Member 5. This is the row you train on. Member 4 reads eval and test.",
    )
    loader.load_splits()
    for name in ("train", "eval", "test"):
        records = getattr(loader, name)
        print(f"{name}: {len(records)} instances")
        if records:
            record = records[0]
            print(" ", record["word"], record["sample_id"])
            print(
                f"  {record['conversation_id']} speaker {record['speaker_id']}"
                f"  {record['true_label']}  prediction_label={record['prediction_label']!r}"
                f"  variant_id={record['variant_id']}"
            )
            print(" ", record["before_directory"])
            print(" ", record["after_directory"])
            print(" ", record["surrounding_directory"])

    # NOTE: This loop loads the first 3 training clips and prints a fake loss. There is no model.
    # After that, one prediction row is appended for the first training clip.
    section(
        "8. Fake training loop over the training split",
        "Member 5. The loop. Member 4, the prediction row is written at the end.",
    )
    print(f"{len(loader.train)} training clips. A real loop would train on every one. This one does not.")
    for step, record in enumerate(loader.train[:3], start=1):
        sample = loader.load_sample(record["sample_id"])
        fake_loss = 1 / step
        print(f"train step {step}: {sample['text']!r}  {sample['sample_id']}  fake_loss={fake_loss:.3f}")
        print(f"  before {len(sample['before'])}, after {len(sample['after'])}, surrounding {len(sample['surrounding'])}")
    if len(loader.train) > 3:
        print(f"... {len(loader.train) - 3} more training clips not shown")

    if loader.eval:
        held_out = loader.load_sample(loader.eval[0]["sample_id"])
        print(f"fake eval: {held_out['text']!r}  {held_out['sample_id']}  fake_score=0.500")

    # NOTE: This call writes one ok row for the first training clip.
    # prediction_label is the class index. The file is replaced on each run
    # so it matches the splits from section 6. fixtures/predictions.jsonl
    # stays the fixed example and is not part of this run.
    demo_predictions = Path("fixtures/demo_predictions.jsonl")
    if loader.train:
        record = loader.train[0]
        predicted = loader.class_index(record["true_label"])
        demo_predictions.unlink(missing_ok=True)
        print(f"  row = append_prediction({str(demo_predictions)!r}, sample_id, true_label, prediction_label)")
        row = writer.append_prediction(
            demo_predictions,
            record["sample_id"],
            record["true_label"],
            predicted,
            experiment_id="fixture_audio_context_v1",
        )
        print(f"  sample_id         {row['sample_id']}")
        print(f"  true_label        {row['true_label']}")
        print(f"  prediction_label  {row['prediction_label']!r}")



    # NOTE: This loads the clip plus before, after, and surrounding, widths 1 through 8.
    # These are the words around the target. text on the row is the transcript, so an audio-only prompt should not get it.
    section(
        "9. Context windows",
        "Member 5. Context windows. Member 2 uses the same windows in prompts.",
    )
    context_id = loader.train[0]["sample_id"]
    sample = loader.load_sample(context_id)
    target = sample["text"]
    print(f"load_sample   {context_id}")
    print(f"  target      {mark_target(target, target)!r}")
    # class is the integer from the label table we agreed on. acknowledge is 0.
    print(
        f"  {sample['conversation_id']} speaker {sample['speaker_id']}"
        f"  {sample['true_label']}  class {loader.class_index(sample['true_label'])}"
        f"  prediction_label={sample['prediction_label']!r}"
        f"  variant_id={sample['variant_id']}"
    )

    print()
    print("one side, every window in the folder (widths 1 through 8)")
    returned = {}
    for name, load in (
        ("before", loader.load_before),
        ("after", loader.load_after),
        ("surrounding", loader.load_surrounding),
    ):
        windows = load(context_id)
        returned[name] = windows
        widths = [window["context_words"] for window in windows]
        span = f"{widths[0]} through {widths[-1]}" if widths else "none"
        print()
        print(f"  {name}(sample_id) -> {len(windows)} windows, widths {span}")
        print_windows(windows, target, align="target" if name == "surrounding" else "right" if name == "before" else "left")
        for window in windows:
            print(json.dumps(window, indent=2))
        print("-" * 180)

    print()
    print("using the first before window")
    print("  window = load_before(sample_id)[0]")
    window = returned["before"][0]
    print(f"  window['sample_id']        {window['sample_id']}")
    print(f"  window['conversation_id']  {window['conversation_id']}")
    print(f"  window['speaker_id']       {window['speaker_id']}")
    print(f"  window['true_label']   {window['true_label']}")
    print(f"  window['prediction_label'] {window['prediction_label']!r}")
    print(f"  window['variant_id']       {window['variant_id']}")
    print(f"  window['text']             {window['text']}")
    print(f"  window['audio']            {window['audio']}")
    print(f"  directory                  {Path(window['audio']).parent}")
    print(f"  window['speakers']")
    for speaker, words in window["speakers"].items():
        print(f"    {speaker}: {words}")

    # NOTE: This call saves a copy of the wav as pitch_flat_v1 next to the original and lists it in variants.json.
    # Pass the altered wav here. "original" is reserved and this call rejects it.
    section(
        "10. Save an altered clip next to the original",
        "Member 3. A variant next to the original wav.",
    )
    print("The wav here is a copy. A teammate would pass the pitch-flattened file instead.")
    print("  written = write_variant(sample_id, audio, 'pitch_flat_v1', overwrite=True)")
    altered = writer.write_variant(context_id, sample["audio"], "pitch_flat_v1", overwrite=True)
    print(f"  variant_id  {altered['variant_id']}")
    print(f"  sample_id   {altered['sample_id']}")
    print(f"  audio       {altered['audio']}")
    print(f"  prediction_label  {altered['prediction_label']!r}")
    registered = json.loads((Path(sample["audio"]).parent / "variants.json").read_text())
    print("  variants.json")
    for entry in registered:
        print(f"    {entry['variant_id']}  {entry['sample_id']}")
    reloaded = loader.load_variant(context_id, "pitch_flat_v1")
    print(f"  load_variant -> {reloaded['variant_id']}  {Path(reloaded['audio']).name}")

    # NOTE: This call checks that the row written above is in the splits.
    # It raises when a sample id is missing. fixtures/predictions.jsonl still
    # names clips from an older export, so this run does not check that file.
    section(
        "11. Check the demo prediction against the splits",
        "Member 4. Run this before scoring.",
    )
    print(f"  rows = check_predictions({str(demo_predictions)!r})")
    predictions = loader.check_predictions(demo_predictions)
    for row in predictions:
        print(f"  {row['status']:<8} {row['prediction_label']!r:<16} {row['sample_id']}")

    # NOTE: This call loads one saved padded wav by sample id.
    # The file under padded/ is the whole clip. It does not take a padding amount.
    section(
        "12. Load one padded clip by sample id",
        "Member 5. The whole padded wav for this id.",
    )
    print(f"  clip = loader.load_padded_clip({context_id!r})")
    try:
        clip = loader.load_padded_clip(context_id)
    except FileNotFoundError as missing:
        print(f"  no padded wav: {missing}")
    else:
        print(f"  sample_id  {clip['sample_id']}")
        print(f"  audio      {clip['audio']}")


# --- Helper functions (not important for understanding usage) ---
# These only print the section rules and line up the context windows.
# Skip them if you are here to see how the loader and writer are called.

def section(title, who):
    """Print a titled rule so each demo block is easy to find in the console."""
    line = "-" * 72
    print()
    print(line)
    print(title)
    print(who)
    print(line)


def mark_target(text, target):
    """Wrap each whole-word occurrence of the target in brackets."""
    return " ".join(f"[{word}]" if word == target else word for word in text.split())


def print_windows(rows, target, align="left"):
    """One line per window.

    Before is right-aligned so the target sits toward the right edge.
    Surrounding is padded so the bracketed target is the center column
    for every width. After stays left-aligned. The width number stays
    on the left in all three.
    """
    texts = [repr(mark_target(row["text"], target)) for row in rows]
    if align == "target":
        needle = f"[{target}]"
        centers = []
        for text in texts:
            start = text.index(needle) if needle in text else 0
            centers.append(start + len(needle) // 2)
        radius = max(
            max(centers),
            max(len(text) - center for text, center in zip(texts, centers)),
        )
        for row, text, center in zip(rows, texts, centers):
            left = " " * (radius - center)
            right = " " * (radius - (len(text) - center))
            print(f"    {row['context_words']}: {left}{text}{right}")
        return
    if align != "right":
        for row, text in zip(rows, texts):
            print(f"    {row['context_words']}: {text}")
        return
    width = max(len(text) for text in texts)
    for row, text in zip(rows, texts):
        print(f"    {row['context_words']}: {text.rjust(width)}")


# The walkthrough is a function so these helpers exist before it runs.
demo()
