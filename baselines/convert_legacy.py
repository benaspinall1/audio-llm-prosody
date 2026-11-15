"""Rewrite a pre-contract predictions file as shared prediction rows.

    python -m baselines.convert_legacy <old predictions.jsonl> <new predictions.jsonl>

The first full run wrote ``sample_id`` as ``corpus:conversation:move``,
``predicted_label`` as the tag string, and five statuses. This turns each row
into the one ``data_writer.append_prediction`` writes and
``DataLoader.check_predictions`` reads. The model is not rerun. Every row is
kept, in the same order.

The true label is the corpus move tag, read from the annotations. The clip
id is ``clip_sample_id(tag, move, "target", 0)``, the id the exporter gives
that move's target clip.
"""

import json
import sys
from pathlib import Path

from data_writer import append_prediction
from dialogue_data.export import clip_sample_id
from dialogue_data.labels import load_label_index

from .runner import ROW_STATUS


def _hcrc_labels(conversation_id):
    from dialogue_data.adapters.hcrc import HCRCAdapter
    return {u.id: u.label for u in HCRCAdapter().load_conversation(conversation_id).utterances}


def convert(source, destination, labels=_hcrc_labels, table=None):
    """Write ``destination`` from ``source``. Returns the number of rows written.

    ``labels`` maps a conversation id to ``{move: true tag}``. ``table`` is the
    class index, ``hcrc/label_index.json`` by default.
    """
    source, destination = Path(source), Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    table = load_label_index() if table is None else table
    cache, rows = {}, []
    for number, line in enumerate(source.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        old = json.loads(line)
        try:
            _corpus, conversation, move = old["sample_id"].split(":", 2)
        except (KeyError, ValueError, AttributeError):
            raise ValueError(f"{source}:{number} has no corpus:conversation:move sample_id") from None
        if conversation not in cache:
            cache[conversation] = labels(conversation)
        tag = cache[conversation].get(move)
        if not tag:
            raise ValueError(f"{source}:{number} names a move with no tag in the annotations")
        if old["status"] not in ROW_STATUS:
            raise ValueError(f"{source}:{number} has status {old['status']!r}")
        predicted = None
        if old["status"] == "ok":
            if old.get("predicted_label") not in table:
                raise ValueError(f"{source}:{number} has no class index for its label")
            predicted = table[old["predicted_label"]]
        rows.append((clip_sample_id(tag, move, "target", 0), tag, predicted, old["experiment_id"],
                     ROW_STATUS[old["status"]]))
    if len({(row[0], row[3]) for row in rows}) != len(rows):
        raise ValueError(f"{source} repeats a sample in one experiment")
    for sample_id, tag, predicted, experiment, status in rows:
        append_prediction(destination, sample_id, tag, predicted, experiment, status=status)
    return len(rows)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    print(f"{convert(sys.argv[1], sys.argv[2])} rows written to {sys.argv[2]}")
