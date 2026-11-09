"""What one exported sample looks like, and which of its words are ambiguous.

Run from the repository root:

    python DataLoaderDemo.py

load_samples is not called here. It walks every conversation and stops at the
first sample that is missing its context files. Most conversations are in that
state: the target JSON and wav are present, and before, after, and surrounding
are not. A query for eye contact, familiar speakers, and the word "right"
raises FileNotFoundError on q4ec3/sample_1, which has no before/sample_1.json.

show_ambiguous_terms lives in data_loader. It takes any native dialogue-act
tag, prints the ambiguous words in the sample, then the select_short row for
each of those words under the tag you pass.

SelectShort, also in data_loader, is the callable form of select_short. Call it
with a tag and it returns that tag's short forms across the corpus.

download_instances takes one short form and a tag. The loop at the bottom
walks every dialogue-act tag and calls it for a word such as mmhmm wherever
that word is one of the tag's short forms. Each hit is saved with its before,
after, and surrounding context under
exports/<tag>/conversations/eye_contact or no_eye_contact. The call stays
commented out, so running this file only prints.
"""

from dialogue_data.adapters.hcrc import LABELS_FILE
from dialogue_data.labels import load_label_descriptions

from data_loader import (SelectShort, assign_splits, download_instances, find_instances,
                        load_sample, show_ambiguous_terms, top_short_phrases,
                        write_instance_splits)


def section(title):
    """Print a titled rule so each demo block is easy to find in the console."""
    line = "-" * 72
    print()
    print(line)
    print(title)
    print(line)


# q1ec3 is a complete export: each sample has all three context directions.
section("1. load_sample: one complete acknowledge export")
sample = load_sample(
    "exports/acknowledge/conversations/eye_contact/familiar/q1ec3/sample_1"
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

# Any native tag works here. This block uses reply_y on the sample above.
# The header count is distinct conversations, not the sum of the rows.
# "mmhmm: 6 labels, 107 conversations" is the union. A conversation that uses
# the word as both reply_y and acknowledge is counted once in 107 and once
# in each of those rows, so 94 + 91 + 2 + 2 + 2 + 1 is 192, not 107.
section("2. show_ambiguous_terms: ambiguous words in that sample, tag reply_y")
show_ambiguous_terms(sample, "reply_y")

section("3. SelectShort: short forms kept for reply_y")
select_short = SelectShort()
print("SelectShort reply_y:", select_short("reply_y"))

section("4. top_short_phrases: top 10 short forms across every dialogue-act tag")
top_short_phrases()

# One word, every native tag. download_instances raises unless the word is a
# short form for that tag, so tags that do not keep it are skipped.
# Uncomment the call to download. Left commented so this demo only prints.
word = "mmhmm"
# A short form is kept only when it occurs in at least this many conversations.
min_conversations = 10
section(f"5. download_instances: {word} under every dialogue-act tag that keeps it")
for tag in sorted(load_label_descriptions(LABELS_FILE)):
    if word not in select_short(tag, min_conversations=min_conversations):
        continue
    print(f"download_instances({word!r}, {tag!r}, min_conversations={min_conversations})")
    # download_instances(word, tag, min_conversations=min_conversations)

section(f"6. find_instances: exported targets whose whole text is {word}")
instances = find_instances(word)
print("count:", len(instances))
for item in instances[:8]:
    print(item.sample_id)
    print(" ", item.directory)
if len(instances) > 8:
    print(f"... {len(instances) - 8} more")

# download_instances must already have written the clips. assign_splits then
# places each conversation in train, validation, or test (80/10/10, seed 576).
section("7. write_instance_splits: top phrases, find_instances, assign_splits")
print(f"splitter: {assign_splits.__module__}.{assign_splits.__name__}, 80/10/10, seed 576")
written = write_instance_splits()
for name in ("train", "validation", "test"):
    item = written[name]
    print(f"{name}: {item['count']} instances -> {item['path']}")
