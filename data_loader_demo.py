"""A small walk-through of the data loader, centered on mmhmm under acknowledge.

Run from the repository root:

    python data_loader_demo.py

load_samples is not called here. It walks every conversation and stops at the
first sample that is missing its context files. Most conversations are in that
state: the target JSON and wav are present, and before, after, and surrounding
are not. A query for eye contact, familiar speakers, and the word "right"
raises FileNotFoundError on q4ec3/instance_1, which has no before/instance_1.json.

The demo word is mmhmm and the demo tag is acknowledge. download_instances and
download_all stay commented out, so running this file does not download audio.
Section 7 then writes the train, eval, and test lists for every clip already
in exports, and the next section reads those files back.
"""

import json
from pathlib import Path

from data_loader import DataLoader


def section(title):
    """Print a titled rule so each demo block is easy to find in the console."""
    line = "-" * 72
    print()
    print(line)
    print(title)
    print(line)


min_conversations = 8 # A short form is kept only when it occurs in at least this many conversations.
loader = DataLoader(min_conversations=min_conversations)

section("1. The most common short phrases, and how often each one is said")
phrases = loader.top_short_phrases(top_n=10, min_conversations=10, max_tokens=1)
print(phrases)

word = phrases[-1][0] # last word in the list: "aye"
section(f"2. Which dialogue acts use '{word}', and in how many conversations")
act_tags = tuple(
    (label, count)
    for label, count in loader.show_act_tags(word)
    if count >= loader.min_conversations
    and word in loader.select_short(label)
)
print(act_tags)

tag = act_tags[-1][0] # rarest tag that still meets min_conversations

# Uncomment the call to download. Left commented so this demo only prints.
section(f"3. Download the '{word}' clips tagged '{tag}'")
# loader.download_instances(word, tag)

# # Downloads every instance of the top short phrases. Left commented so this
# # because it takes a long time to download. Run on ASU Sol. 
section("5. Download every top short phrase. Skipped here because it takes a long time.")
print(f"loader.download_all(top_n=10, min_conversations={loader.min_conversations})")
# loader.download_all(top_n=10)

section(f"6. Find exported '{tag}' clips whose whole text is '{word}'")
instances = loader.find_instances(word, f"exports/{tag}")
print("count:", len(instances))
for item in instances[:8]:
    print(item.sample_id)
    print(" ", item.directory)
if len(instances) > 8:
    print(f"... {len(instances) - 8} more")



# Every clip under exports. Each dialogue-act tag is spread across the three splits.
section("7. Split every exported clip into train, eval, and test")
print("loader.write_instance_splits()")
written = loader.write_instance_splits()
for name in ("train", "validation", "test"):
    item = written[name]
    print(f"{name}: {item['count']} instances -> {item['path']}")

section("8. Read the train, eval, and test lists")
loader.load_splits()
for name in ("train", "eval", "test"):
    records = getattr(loader, name)
    print(f"{name}: {len(records)} instances")
    if records:
        record = records[0]
        print(" ", record["word"], record["sample_id"])
        print(" ", record["before_directory"])
        print(" ", record["after_directory"])
        print(" ", record["surrounding_directory"])

section("9. Fake training loop over the training split")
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

def mark_target(text, target):
    """Wrap each whole-word occurrence of the target in brackets."""
    return " ".join(f"[{word}]" if word == target else word for word in text.split())


def print_windows(rows, target, align="left"):
    """Print each window on its own line.

    Before right-aligns the transcript. Surrounding pads both sides of each
    transcript so the bracketed target is the center of the line, in the same
    column for every length. After stays left-aligned. Width numbers stay on
    the left in every case.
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


section("10. Context windows")
context_id = loader.train[0]["sample_id"]
sample = loader.load_sample(context_id)
target = sample["text"]
print(f"load_sample   {context_id}")
print(f"  target      {mark_target(target, target)!r}")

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
print(f"  window['sample_id']  {window['sample_id']}")
print(f"  window['text']       {window['text']}")
print(f"  window['audio']      {window['audio']}")
print(f"  directory            {Path(window['audio']).parent}")
print(f"  window['speakers']")
for speaker, words in window["speakers"].items():
    print(f"    {speaker}: {words}")

