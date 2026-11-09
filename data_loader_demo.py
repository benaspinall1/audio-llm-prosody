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
It does rewrite exports/splits for that one word and tag, then reads the files
back with load_splits.
"""

from data_loader import (SelectShort, assign_splits, download_all, download_instances,
                        find_instances, load_sample, load_splits, show_ambiguous_terms,
                        write_instance_splits)


def section(title):
    """Print a titled rule so each demo block is easy to find in the console."""
    line = "-" * 72
    print()
    print(line)
    print(title)
    print(line)


# q1ec3 is a complete export: each sample has all three context directions.
section("1. load_sample: one complete mmhmm acknowledge export")
sample = load_sample(
    "exports/acknowledge/conversations/eye_contact/familiar/q1ec3/instance_1"
)

print("sample_id:", sample.sample_id)
print("text:", sample.text)
print("start:", sample.start)
print("end:", sample.end)
print("audio:", sample.audio_path)
print("context:", ", ".join(sample.context))

one_word_before = sample.context["before"][1]
print("before, 1 word:", one_word_before["text"])
print("speakers:", one_word_before["speakers"])

# The header count is distinct conversations, not the sum of the rows.
# "mmhmm: 6 labels, 107 conversations" is the union. A conversation that uses
# the word as both reply_y and acknowledge is counted once in 107 and once
# in each of those rows, so 94 + 91 + 2 + 2 + 2 + 1 is 192, not 107.
section("2. show_ambiguous_terms: ambiguous words in that mmhmm sample, tag acknowledge")
show_ambiguous_terms(sample, "acknowledge")

section("3. SelectShort: short forms kept for acknowledge")
select_short = SelectShort()
tag = "acknowledge"
word = "mmhmm"
# A short form is kept only when it occurs in at least this many conversations.
min_conversations = 10
print("SelectShort acknowledge:", select_short(tag, min_conversations=min_conversations))

# Uncomment the call to download. Left commented so this demo only prints.
section(f"4. download_instances: {word} under {tag}")
print(f"download_instances({word!r}, {tag!r}, min_conversations={min_conversations})")
# download_instances(word, tag, min_conversations=min_conversations)

section(f"5. find_instances: exported {tag} targets whose whole text is {word}")
instances = find_instances(word, f"exports/{tag}")
print("count:", len(instances))
for item in instances[:8]:
    print(item.sample_id)
    print(" ", item.directory)
if len(instances) > 8:
    print(f"... {len(instances) - 8} more")

# Downloads every instance of the top short phrases. Left commented so this
# demo does not fetch them.
section("6. download_all: top short phrases, not run")
print(f"download_all(top_n=10, min_conversations={min_conversations})")
# download_all(top_n=10, min_conversations=min_conversations)

# download_instances must already have written the clips. assign_splits then
# places each conversation in train, validation, or test (80/10/10, seed 576).
section(f"7. write_instance_splits: {word} under {tag}")
print(f"splitter: {assign_splits.__module__}.{assign_splits.__name__}, 80/10/10, seed 576")
written = write_instance_splits(word=word, dialogue_act=tag)
for name in ("train", "validation", "test"):
    item = written[name]
    print(f"{name}: {item['count']} instances -> {item['path']}")

section("8. load_splits: read train.json, eval.json, and test.json")
loaded = load_splits()
for name in ("train", "validation", "test"):
    records = loaded[name]
    print(f"{name}: {len(records)} instances")
    if records:
        print(" ", records[0]["word"], records[0]["sample_id"])
