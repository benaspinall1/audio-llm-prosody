"""Run the four conditions over one set of examples and write the predictions.

The output directory has to be new. Runs are not overwritten.

- ``predictions.jsonl`` has one row per ``(sample_id, experiment_id)``,
  including failures. Rows are written with ``data_writer.append_prediction``
  and are what ``DataLoader.check_predictions`` reads: sample_id,
  experiment_id, true_label, prediction_label (class index), status
  (ok, invalid, or error).
- ``diagnostics.jsonl`` has one row per prediction with the condition, the
  label as text, the reason for a failure, raw output, and audio bounds.
- ``metadata.json`` describes the run. Its ``status`` is "complete" only when
  every expected row was written. "running" or "interrupted" means it is not.

Rows are sorted by experiment, then conversation and move, so file order does
not follow the label-grouped layout of the exports.
"""

import hashlib
import json
import platform
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from data_writer import append_prediction
from dialogue_data.labels import load_label_index

from . import CONDITIONS
from .audio_input import AUDIO_POLICY, AudioInputError
from .prompts import (CONTEXT_POLICY, PROMPT_VERSION, SYSTEM_PROMPT, ConfigError, build_request,
                      prompt_template_sha256, validate_config)

# Why a row has its status. These go in diagnostics.jsonl as ``reason``.
REASONS = {
    "ok": "output parsed to exactly one allowed label",
    "invalid_output": "backend responded, but not with exactly one allowed label in the required JSON",
    "missing_audio": "audio condition, but no local target audio exists (clip and source absent)",
    "input_error": "example could not be turned into a valid request (timing, bounds, corrupt audio)",
    "inference_error": "backend raised an exception",
}
# The status ``check_predictions`` accepts for each reason.
ROW_STATUS = {"ok": "ok", "invalid_output": "invalid", "missing_audio": "error",
              "input_error": "error", "inference_error": "error"}
STATUSES = ("ok", "invalid", "error")
METADATA_VERSION = 1
RAW_LIMIT = 2000
REPO = Path(__file__).resolve().parents[1]


def _strip_fence(text):
    if not text.startswith("```"):
        return text
    lines = text.split("\n")
    if len(lines) >= 3 and lines[0].strip() in {"```", "```json"} and lines[-1].strip() == "```":
        return "\n".join(lines[1:-1]).strip()
    return text


def _no_duplicates(pairs):
    keys = [key for key, _ in pairs]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate JSON keys")
    return dict(pairs)


def parse_prediction(raw, allowed_labels):
    """Parse a model response into a label.

    The response has to be a JSON object with exactly one key, "label", whose
    value is an allowed label. Surrounding whitespace and one enclosing
    markdown code fence are accepted. Case changes, extra keys, duplicate keys,
    prose, and multiple objects are not. Returns ``(label or None, status,
    detail or None)``.
    """
    if not isinstance(raw, str) or not raw.strip():
        return None, "invalid_output", "empty output"
    text = _strip_fence(raw.strip())
    try:
        value = json.loads(text, object_pairs_hook=_no_duplicates)
    except ValueError as error:
        return None, "invalid_output", f"not a single JSON object: {str(error)[:120]}"
    if not isinstance(value, dict) or set(value) != {"label"}:
        return None, "invalid_output", 'expected exactly {"label": ...}'
    label = value["label"]
    if not isinstance(label, str) or label not in allowed_labels:
        return None, "invalid_output", "label not in allowed set"
    return label, "ok", None


def class_indices(config):
    """Class index for every label the config allows.

    The shared table is ``hcrc/label_index.json``. A config for another label
    set (the synthetic fixture) carries its own ``label_policy.class_index``.
    """
    table = config["label_policy"].get("class_index") or load_label_index()
    labels = config["label_policy"]["labels"]
    missing = [label for label in labels if label not in table]
    if missing:
        raise ConfigError(f"no class index for {', '.join(missing)}")
    if any(isinstance(table[label], bool) or not isinstance(table[label], int) for label in labels):
        raise ConfigError("class indices must be integers")
    return {label: table[label] for label in labels}


def experiment_id(prefix, condition, config):
    return f"{prefix}_{condition}_{config['prompt_version']}"


def _git_state():
    def run(*args):
        try:
            return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True,
                                  timeout=10, check=True).stdout
        except (OSError, subprocess.SubprocessError):
            return None
    head, status = run("rev-parse", "HEAD"), run("status", "--porcelain")
    return {"git_head": head.strip() if head else None,
            "git_dirty": bool(status.strip()) if status is not None else None,
            "git_dirty_entries": len(status.splitlines()) if status else 0}


def _code_hash():
    digest = hashlib.sha256()
    for path in sorted((REPO / "baselines").rglob("*.py")):
        digest.update(path.relative_to(REPO).as_posix().encode() + b"\0" + path.read_bytes())
    return digest.hexdigest()


def preflight(examples, config, conditions):
    validate_config(config)
    if not examples:
        raise ConfigError("no examples")
    if len(set(conditions)) != len(conditions) or not set(conditions) <= set(CONDITIONS):
        raise ConfigError(f"conditions must be distinct members of {CONDITIONS}")
    class_indices(config)
    ids = [e.sample_id for e in examples]
    if len(ids) != len(set(ids)):
        raise ConfigError("duplicate sample IDs")
    if any(not e.true_label for e in examples):
        raise ConfigError("examples without a true label cannot be written as prediction rows")
    wanted = config["context_policy"]["before"]
    if any(c.endswith("_context") for c in conditions):
        other = [e.sample_id for e in examples
                 if (e.provenance.get("selection", {}).get("before") or 0) != wanted]
        if other:
            raise ConfigError(f"{len(other)} examples were loaded with a context window other than "
                              f"{wanted} preceding words; reload with context_words={wanted}")


def _write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def run_experiment(examples, config, backend, output_dir, conditions=CONDITIONS,
                   inputs_provenance=None, run_notes=None):
    output_dir = Path(output_dir)
    conditions = list(conditions)
    preflight(examples, config, conditions)
    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")
    examples = sorted(examples, key=lambda e: e.key)
    indices = class_indices(config)
    prefix = backend.experiment_prefix if hasattr(backend, "experiment_prefix") else backend.name
    if config.get("fixture_only"):
        prefix = f"fixture_{prefix}"
    experiments = [(experiment_id(prefix, c, config), c) for c in conditions]
    inputs = dict(inputs_provenance or {})
    fixture = bool(config.get("fixture_only")) or inputs.get("sample_id_sources") == ["fixture"]
    blockers = []
    if fixture:
        blockers.append("synthetic fixture inputs")
    if not backend.real_model:
        blockers.append("no real model executed (fake or mocked backend)")
    if not inputs.get("benchmark_ids"):
        blockers.append("sample IDs are not the shared clip ids")
    if any("proposed" in str(part.get("status", "")).lower()
           for part in (config, config["label_policy"], config["context_policy"])):
        blockers.append("label and context policy are proposed")
    config_public = {k: v for k, v in config.items() if not k.startswith("_")}
    metadata = {
        "metadata_version": METADATA_VERSION,
        "status": "running",
        "synthetic_fixture": fixture,
        "backend_is_real_model": bool(backend.real_model),
        "research_use": ("NOT A RESEARCH RESULT: " + "; ".join(blockers)) if blockers else
                        "benchmark candidate; verify with the team evaluator before reporting",
        "benchmark_ready": not blockers,
        "benchmark_blockers": blockers,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "finished_at": None,
        "inputs": inputs,
        "config": {"config_id": config["config_id"], "sha256": config.get("_sha256"),
                   "content": config_public},
        "prompt": {"version": PROMPT_VERSION, "system_prompt": SYSTEM_PROMPT,
                   "template_sha256": prompt_template_sha256(config)},
        "policies": {"label_policy": config["label_policy"], "context_policy": CONTEXT_POLICY,
                     "context_before": config["context_policy"]["before"],
                     "audio_policy": (config.get("audio_policy") or {}).get("name") or AUDIO_POLICY,
                     "audio_conditions_receive_target_text": False},
        "backend": backend.describe(),
        "generation": dict(config.get("generation", {})),
        "runtime": {"python": sys.version.split()[0], "platform": platform.platform()},
        "code": {**_git_state(), "baselines_sha256": _code_hash()},
        "prediction_contract": {
            "writer": "data_writer.append_prediction",
            "checker": "data_loader.DataLoader.check_predictions",
            "keys": ["sample_id", "experiment_id", "true_label", "prediction_label", "status"],
            "prediction_label": "class index on an ok row, otherwise null",
            "class_index": indices, "statuses": list(STATUSES),
            "diagnostic_reasons": {reason: {"status": ROW_STATUS[reason], "meaning": meaning}
                                   for reason, meaning in REASONS.items()}},
        "run_notes": run_notes or {},
        "expected_records": len(examples) * len(experiments),
        "written_records": 0,
        "experiments": [{"experiment_id": eid, "condition": c, "attempted": 0, "status_counts": {},
                         "reason_counts": {}} for eid, c in experiments],
    }
    output_dir.mkdir(parents=True)
    meta_path = output_dir / "metadata.json"
    _write_json(meta_path, metadata)
    counters = {eid: Counter() for eid, _ in experiments}
    written = 0
    predictions = output_dir / "predictions.jsonl"
    predictions.touch()
    try:
        with open(output_dir / "diagnostics.jsonl", "w", encoding="utf-8") as diagnostics:
            for eid, condition in experiments:
                for example in examples:
                    label = raw = detail = audio = scores = None
                    started = time.perf_counter()
                    try:
                        request = build_request(example, condition, config)
                        audio = request.audio.describe() if request.audio else None
                    except AudioInputError as error:
                        status, detail = error.status, str(error)
                    except (ValueError, OSError) as error:
                        status, detail = "input_error", type(error).__name__
                    else:
                        try:
                            if getattr(backend, "label_scoring", False):
                                scores = backend.score_labels(request)
                                raw = json.dumps({"label": max(scores, key=scores.get)})
                            else:
                                raw = backend.generate(request)
                        except Exception as error:
                            status, detail = "inference_error", f"{type(error).__name__}: {str(error)[:300]}"
                        else:
                            label, status, detail = parse_prediction(raw, request.allowed_labels)
                    row = append_prediction(predictions, example.sample_id, example.true_label,
                                            indices[label] if status == "ok" else None, eid,
                                            status=ROW_STATUS[status])
                    diagnostics.write(json.dumps({
                        "sample_id": row["sample_id"], "experiment_id": eid, "condition": condition,
                        "status": row["status"], "reason": status, "predicted_label": label,
                        "prediction_label": row["prediction_label"], "detail": detail,
                        "raw_output": raw[:RAW_LIMIT] if isinstance(raw, str) else None,
                        "raw_truncated": isinstance(raw, str) and len(raw) > RAW_LIMIT,
                        "label_logprobs": scores, "audio": audio, "seconds": round(time.perf_counter() - started, 4)}) + "\n")
                    diagnostics.flush()
                    counters[eid][status] += 1
                    written += 1
        metadata["status"] = "complete" if written == metadata["expected_records"] else "incomplete"
    except BaseException:
        metadata["status"] = "interrupted"
        raise
    finally:
        metadata["finished_at"] = datetime.now(timezone.utc).isoformat()
        metadata["written_records"] = written
        for entry in metadata["experiments"]:
            reasons = counters[entry["experiment_id"]]
            statuses = Counter()
            for reason, count in reasons.items():
                statuses[ROW_STATUS[reason]] += count
            entry["status_counts"] = dict(sorted(statuses.items()))
            entry["reason_counts"] = dict(sorted(reasons.items()))
            entry["attempted"] = sum(reasons.values())
        if hasattr(backend, "runtime_info"):
            metadata["runtime"].update(backend.runtime_info())
        _write_json(meta_path, metadata)
    return metadata
