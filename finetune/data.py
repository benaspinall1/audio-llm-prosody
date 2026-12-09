"""Training items from the data loader's split files.

Prompts come from ``baselines.prompts.build_request``, so training and
evaluation see the same prompt for the same condition. True labels come from
the split records (``true_label``), joined to the examples by move id. They
are only ever placed in the training target, never in the prompt.

Counterfactual twins are the ``transplant_v1`` variants written by
``finetune.prepare``. A twin has the original clip's words, speaker and
timing, the partner clip's pitch contour, and the partner's label. Twins
are only paired within one split.
"""

import json
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from baselines.data import SPLIT_NAMES, load_examples, with_variant
from . import TRANSPLANT_VARIANT

REPO = Path(__file__).resolve().parents[1]
COUNTERFACTUAL_DIR = REPO / "exports" / "counterfactuals"
SPEAKER_STATS = REPO / "exports" / "prosody" / "speaker_stats.json"
EXCLUDED_LABELS = {"uncodable"}


def speaker_key(move):
    """``q5ec1.f.move.15`` -> ``q5ec1.f``: one speaker in one conversation."""
    parts = str(move).split(".")
    return ".".join(parts[:2]) if len(parts) >= 2 else str(move)


def move_from_sample_id(sample_id):
    """``hcrc:q5ec1:q5ec1.f.move.2`` -> ``q5ec1.f.move.2``."""
    return str(sample_id).split(":", 2)[-1]


def split_records(split, splits_dir=None):
    import data_loader
    return data_loader.load_splits(splits_dir)[SPLIT_NAMES[split]]


def all_split_records(splits_dir=None):
    """{split: records} for train, eval and test (keys as on the command line)."""
    return {name: split_records(name, splits_dir) for name in ("train", "eval", "test")}


def manifest_path(variant_id, directory=None):
    return Path(directory or COUNTERFACTUAL_DIR) / f"{variant_id}.jsonl"


def read_manifest(variant_id, directory=None, accepted_only=True):
    path = manifest_path(variant_id, directory)
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing; run python -m finetune.prepare first")
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return [row for row in rows if row.get("accepted") or not accepted_only]


def pair_partners(records, seed=576):
    """Pick one transplant partner per clip: same word, different label, same split.

    ``records`` are split records from one split. A partner from the same
    speaker is preferred, then the same conversation, then anyone in the
    split. Returns {move: (partner_record, pairing)}; clips whose word occurs
    with only one label get no partner.
    """
    rng = random.Random(seed)
    by_word = defaultdict(list)
    for record in records:
        if record.get("true_label") in EXCLUDED_LABELS:
            continue
        by_word[record["word"]].append(record)
    pairs = {}
    for word in sorted(by_word):
        group = sorted(by_word[word], key=lambda r: r["move"])
        for record in group:
            others = [r for r in group if r["true_label"] != record["true_label"]]
            if not others:
                continue
            speaker = speaker_key(record["move"])
            tiers = (("same_speaker", [r for r in others if speaker_key(r["move"]) == speaker]),
                     ("same_conversation", [r for r in others
                                            if r["conversation_id"] == record["conversation_id"]]),
                     ("same_split", others))
            pairing, pool = next((name, pool) for name, pool in tiers if pool)
            pairs[record["move"]] = (rng.choice(pool), pairing)
    return pairs


@dataclass(frozen=True)
class TrainItem:
    example: object  # baselines.data.BaselineExample; audio may point at a variant
    label: str
    word: str
    group: str  # the original clip's move; a clip and its twin share it
    kind: str  # "original" or "twin"
    other_label: str | None = None  # twin: the original's label; original: its twin's label

    @property
    def speaker(self):
        return speaker_key(self.example.target_id)


def load_items(split, config, *, splits_dir=None, twins=True, counterfactual_dir=None,
               limit=None, conversations=None, repo_root=None):
    """TrainItems for one split: every original clip, plus its accepted twin when ``twins``."""
    allowed = set(config["label_policy"]["labels"])
    # uncodable is dropped unless the config allows it (hcrc_native_seven_v1 does).
    records = [r for r in split_records(split, splits_dir)
               if r.get("true_label") in allowed or r.get("true_label") not in EXCLUDED_LABELS]
    unknown = sorted({r["true_label"] for r in records} - allowed)
    if unknown:
        raise ValueError(f"split labels not in the config's label set: {unknown}")
    if limit:
        records = sorted(records, key=lambda r: r["move"])[:limit]
    root = Path(repo_root) if repo_root is not None else REPO
    examples, _ = load_examples([root / r["directory"] for r in records],
                                context_words=config["context_policy"]["before"],
                                conversations=conversations)
    by_move = {r["move"]: r for r in records}
    twin_rows = {}
    if twins:
        twin_rows = {row["move"]: row for row in read_manifest(TRANSPLANT_VARIANT, counterfactual_dir)
                     if row["move"] in by_move}
    items = []
    for example in examples:
        record = by_move[example.target_id]
        twin = twin_rows.get(example.target_id)
        items.append(TrainItem(example, record["true_label"], record["word"], example.target_id,
                               "original", twin["twin_label"] if twin else None))
        if twin:
            items.append(TrainItem(with_variant(example, TRANSPLANT_VARIANT), twin["twin_label"],
                                   record["word"], example.target_id, "twin", record["true_label"]))
    return items


def group_tag(members):
    """The tag of a clip group: its original clip's label (a twin carries the partner's label)."""
    return next((m.label for m in members if m.kind == "original"), members[0].label)


def balance_groups(members, rng):
    """Resample one word's clip groups so each tag is equally frequent.

    The epoch keeps the word's number of groups: each of its k tags gets
    round(n / k) groups. A tag with more groups is subsampled without
    replacement (a different subset each epoch); a tag with fewer keeps all of
    them and repeats randomly chosen ones. A clip and its twin stay together.
    """
    by_tag = defaultdict(list)
    for group in members:
        by_tag[group_tag(group)].append(group)
    if len(by_tag) < 2:
        return list(members)
    per_tag = max(1, round(len(members) / len(by_tag)))
    chosen = []
    for tag in sorted(by_tag):
        pool = by_tag[tag]
        if len(pool) >= per_tag:
            chosen.extend(rng.sample(pool, per_tag))
        else:
            chosen.extend(pool + [rng.choice(pool) for _ in range(per_tag - len(pool))])
    return chosen


def make_batches(items, batch_size, *, matched=True, balanced=False, seed=0):
    """Batches for one epoch.

    A clip and its twin always share a batch. With ``matched`` every batch
    holds a single word form across intents, so the words cannot tell the
    examples apart (lexically matched batches). Without it, groups are mixed
    at random. With ``balanced`` (only together with ``matched``), each word's
    clip groups are resampled so its tags are equally frequent
    (``balance_groups``); validation and test are never resampled. Batch order
    is shuffled.
    """
    if batch_size < 2:
        raise ValueError("batch_size must be at least 2 so a clip and its twin fit together")
    if balanced and not matched:
        raise ValueError("label balancing is per word, so it needs matched batches")
    rng = random.Random(seed)
    groups = defaultdict(list)
    for item in items:
        groups[(item.word if matched else "", item.group)].append(item)
    pools = defaultdict(list)
    for (pool, _group), members in sorted(groups.items()):
        pools[pool].append(members)
    if balanced:
        pools = {pool: balance_groups(members, rng) for pool, members in sorted(pools.items())}
    batches = []
    for pool in sorted(pools):
        members = pools[pool]
        rng.shuffle(members)
        current = []
        for group in members:
            if current and len(current) + len(group) > batch_size:
                batches.append(current)
                current = []
            current.extend(group)
        if current:
            batches.append(current)
    rng.shuffle(batches)
    return batches


def load_speaker_stats(path=None):
    path = Path(path or SPEAKER_STATS)
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing; run python -m finetune.prepare first")
    return json.loads(path.read_text())
