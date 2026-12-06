"""Read a predictions.jsonl for scoring, in either row format.

Two formats exist:

- Shared rows, written by ``data_writer.append_prediction`` (the runner's
  format since 2026-11-13): ``sample_id`` is ``<tag>/<move>/target/0``,
  ``prediction_label`` is a class index (the run's table in ``metadata.json``,
  else ``hcrc/label_index.json``), and
  ``status`` is ok, invalid or error. The condition is part of
  ``experiment_id``.
- Legacy rows (earlier runs, e.g. ``results/initial_zero_shot/predictions.jsonl``):
  ``sample_id`` is ``hcrc:<conversation>:<move>``, ``predicted_label`` is the
  tag as text, and the row has a ``condition``.

``read_rows`` gives every row the same extra fields, so scorers never parse
``sample_id`` themselves: ``move``, ``conversation_id``, ``condition`` and
``predicted_label`` (the tag as text on an ok row, otherwise None). The
original fields are kept.
"""

import json
from pathlib import Path

from . import CONDITIONS


def move_of(sample_id):
    """The HCRC move id in either sample_id format.

    ``hcrc:q1ec1:q1ec1.f.move.11`` and ``acknowledge/q1ec1.f.move.11/target/0``
    both give ``q1ec1.f.move.11``.
    """
    sample_id = str(sample_id)
    if ":" in sample_id:
        return sample_id.split(":", 2)[-1]
    parts = sample_id.split("/")
    return parts[1] if len(parts) >= 4 else sample_id


def conversation_of(move):
    """``q1ec1.f.move.11`` -> ``q1ec1``."""
    return str(move).split(".", 1)[0]


def condition_of(row):
    """The row's condition, from its own field or from ``experiment_id``."""
    if row.get("condition"):
        return row["condition"]
    experiment = f"_{row.get('experiment_id', '')}_"
    found = [c for c in CONDITIONS if f"_{c}_" in experiment]
    return found[0] if len(found) == 1 else None


def _label_names(predictions_path, label_index=None):
    """{class index: tag} for decoding ``prediction_label``.

    ``label_index`` may be a {tag: index} dict or a label-index file. Without
    it, the run's own table is used (``metadata.json`` next to the predictions,
    ``prediction_contract.class_index``), because a config can carry its own
    table (the synthetic fixture does). Without metadata it falls back to
    ``hcrc/label_index.json``.
    """
    from dialogue_data.labels import load_label_index
    table = label_index if isinstance(label_index, dict) else None
    if table is None and label_index is None:
        metadata = Path(predictions_path).parent / "metadata.json"
        if metadata.is_file():
            contract = json.loads(metadata.read_text(encoding="utf-8")).get("prediction_contract") or {}
            table = contract.get("class_index")
    if table is None:
        table = load_label_index(label_index)
    return {index: name for name, index in table.items()}


def normalize(row, names):
    """One row with the shared extra fields added (see the module docstring)."""
    out = dict(row)
    out["move"] = move_of(row["sample_id"])
    out["conversation_id"] = conversation_of(out["move"])
    out["condition"] = condition_of(row)
    label = None
    if row.get("status") == "ok":
        if "prediction_label" in row:
            value = row["prediction_label"]
            if isinstance(value, bool) or not isinstance(value, int) or value not in names:
                raise ValueError(f"{row['sample_id']}: ok row with unknown class index {value!r}")
            label = names[value]
        else:
            label = row.get("predicted_label")
    out["predicted_label"] = label
    return out


def read_rows(path, label_index=None):
    """Every row of a predictions.jsonl, normalized."""
    names = _label_names(path, label_index)
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(normalize(json.loads(line), names))
    return rows
