"""Zero-shot baselines: python -m baselines --help

Fixture (synthetic, fake backend; plumbing only):
  python -m baselines --backend fake --fixture --conditions all --output runs/fixture-001

Exported instances (run from the repository root, after DataLoader.download_*):
  python -m baselines --backend qwen --split test       --config baselines/configs/hcrc_native_proposed_v1.json --output runs/test-001
"""

import argparse
import hashlib
import sys
import tempfile
from pathlib import Path

from . import CONDITIONS
from .data import ManifestError, instance_directories, load_examples, split_records
from .prompts import ConfigError, load_config

CONFIGS = Path(__file__).resolve().parent / "configs"
# Forced failures for the fixture run.
FIXTURE_FORCED = {"synthetic:fixture-conv:u4": "malformed",
                  ("synthetic:fixture-conv:u8", "text_context"): "raise"}


def _conditions(value):
    if value == "all":
        return list(CONDITIONS)
    items = [v.strip() for v in value.split(",") if v.strip()]
    unknown = set(items) - set(CONDITIONS)
    if unknown or not items:
        raise argparse.ArgumentTypeError(f"choose 'all' or a comma list of {', '.join(CONDITIONS)}")
    return items


def _forced(values):
    forced = {}
    for value in values or []:
        sample, _, behaviour = value.rpartition(":")
        sample_id, _, condition = sample.partition("@")
        forced[(sample_id, condition) if condition else sample_id] = behaviour
    return forced


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backend", choices=["fake", "qwen", "finetuned"], required=True)
    parser.add_argument("--checkpoint", type=Path, help="finetuned: checkpoint directory from finetune.train")
    parser.add_argument("--audio-variant", help="use instance_N/variants/<name>.wav as the target audio, "
                                                "e.g. pitch_flat_v1 or transplant_v1")
    parser.add_argument("--output", type=Path, required=True, help="new run directory (must not exist)")
    parser.add_argument("--conditions", type=_conditions, default=list(CONDITIONS))
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--fixture", action="store_true", help="generate synthetic instances")
    source.add_argument("--split", choices=["train", "eval", "test"],
                        help="instances listed in the data loader's split file")
    source.add_argument("--exports", type=Path,
                        help="every exported instance under this directory (no split)")
    parser.add_argument("--splits-dir", type=Path, help="with --split: directory of train/eval/test.json "
                                                        "(default exports/splits)")
    parser.add_argument("--config", type=Path, help="baseline config JSON")
    parser.add_argument("--limit", type=int, help="first N examples by conversation and move (smoke tests)")
    parser.add_argument("--force-fail", action="append", metavar="SAMPLE[@CONDITION]:BEHAVIOUR",
                        help="fake backend only: malformed|unknown_label|empty|raise|duplicate_key|extra_key")
    parser.add_argument("--no-default-fixture-failures", action="store_true")
    parser.add_argument("--model-id", default=None, help="qwen: Hugging Face repo id")
    parser.add_argument("--revision", default=None, help="qwen: exact commit revision")
    parser.add_argument("--score-labels", action="store_true",
                        help="qwen: score every allowed answer by likelihood instead of generating; "
                             "per-label log-probs go to diagnostics.jsonl")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="bfloat16")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"output exists; choose a new directory: {args.output}")
    if args.force_fail and args.backend != "fake":
        parser.error("--force-fail applies only to the fake backend")
    if args.score_labels and args.backend not in ("qwen", "finetuned"):
        parser.error("--score-labels applies only to the qwen and finetuned backends")
    if (args.backend == "finetuned") != (args.checkpoint is not None):
        parser.error("--checkpoint goes with --backend finetuned, and it needs one")

    try:
        notes = {}
        with tempfile.TemporaryDirectory(prefix="baseline-fixture-") as tmp:
            if args.fixture:
                from .fixtures import build_fixture
                fixture = build_fixture(Path(tmp) / "fixture")
                config = load_config(args.config or CONFIGS / "fixture_v1.json")
                examples, inputs = load_examples(
                    fixture["directories"], context_words=config["context_policy"]["before"],
                    conversations=fixture["conversations"])
                inputs["generated_fixture"] = "baselines.fixtures.build_fixture (synthetic tones, not speech)"
                forced = {} if args.no_default_fixture_failures else dict(FIXTURE_FORCED)
            else:
                if args.config is None:
                    parser.error("--split and --exports runs require an explicit --config")
                config = load_config(args.config)
                if args.split:
                    directories = split_records(args.split, args.splits_dir)
                    inputs_source = {"source": "split", "split": args.split}
                else:
                    directories = instance_directories(args.exports)
                    inputs_source = {"source": "exports", "split": None}
                examples, inputs = load_examples(directories,
                                                 context_words=config["context_policy"]["before"])
                inputs.update(inputs_source)
                forced = {}
            forced.update(_forced(args.force_fail))
            if args.limit is not None:
                examples = sorted(examples, key=lambda e: e.key)[:args.limit]
                notes["limit"] = args.limit
                inputs["selected_example_count"] = len(examples)
                inputs["selected_sample_ids_sha256"] = hashlib.sha256(
                    "\n".join(sorted(e.sample_id for e in examples)).encode("utf-8")).hexdigest()
            if args.audio_variant:
                from .data import with_variant
                examples = [with_variant(e, args.audio_variant) for e in examples]
                notes["audio_variant"] = args.audio_variant
                inputs["audio_variant"] = args.audio_variant
            if args.backend == "fake":
                from .backends import FakeBackend
                backend = FakeBackend(forced)
            elif args.backend == "finetuned":
                from finetune.backend import FinetunedBackend
                backend = FinetunedBackend(args.checkpoint, device=args.device, dtype=args.dtype)
            else:
                from .qwen_backend import QwenBackend
                backend = QwenBackend(**{k: v for k, v in {"model_id": args.model_id, "revision": args.revision,
                                                           "device": args.device, "dtype": args.dtype}.items()
                                          if v is not None})
            if args.score_labels:
                backend.label_scoring = True
                backend.experiment_prefix = f"{backend.experiment_prefix}_scored"
                notes["label_scoring"] = True
            if args.audio_variant:
                prefix = getattr(backend, "experiment_prefix", backend.name)
                backend.experiment_prefix = f"{prefix}_{args.audio_variant}"
            from .runner import run_experiment
            metadata = run_experiment(examples, config, backend, args.output, args.conditions,
                                      inputs_provenance=inputs, run_notes=notes)
    except (ManifestError, ConfigError) as error:
        parser.exit(2, f"input rejected before inference: {error}\n")
    print(f"status: {metadata['status']}; records {metadata['written_records']}/{metadata['expected_records']}")
    for entry in metadata["experiments"]:
        print(f"  {entry['experiment_id']}: {entry['status_counts']}")
    print(f"research use: {metadata['research_use']}")
    if args.split:
        # The rows have to be the ones Member 4's preflight accepts.
        import data_loader
        try:
            accepted = data_loader.DataLoader().check_predictions(args.output / "predictions.jsonl",
                                                                  args.splits_dir)
        except ValueError as error:
            print(f"check_predictions rejected the run: {str(error)[:300]}")
            return 1
        print(f"check_predictions: {len(accepted)} rows accepted")
    return 0 if metadata["status"] == "complete" else 1


if __name__ == "__main__":
    sys.exit(main())
