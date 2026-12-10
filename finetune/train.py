"""Fine-tune Qwen2.5-Omni-3B: python -m finetune.train {sft,dpo} --help

Stage 1, SFT: real clips plus their pitch-transplant twins, in lexically
matched, label-balanced batches (each word's tags resampled to equal
frequency every epoch), with a clip and its twin in the same batch. The target is
``{"label": "<label>"}``, the same answer format the baselines parse.

Stage 2, flip-consistency DPO, starting from the best SFT checkpoint. For each
twin the chosen answer is the twin's label and the rejected one is the
original's. For the original clip it is the reverse. The answer is rewarded for
changing exactly when the intonation changes. Reference log-probabilities come
from the starting checkpoint and are computed once, before any update.

After each epoch the model answers the validation split (originals and twins)
by greedy decoding. ``best/`` is the checkpoint with the highest validation
macro-F1 on the originals, and ``last/`` is the latest. Both load with
``python -m baselines --backend finetuned --checkpoint <dir>``.
"""

import argparse
import json
import math
import random
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from baselines.audio_input import AudioInputError
from baselines.prompts import build_request, load_config
from . import TRANSPLANT_VARIANT
from .data import REPO, load_items, load_speaker_stats, make_batches
from .score import macro_f1

DEFAULT_CONFIG = REPO / "baselines" / "configs" / "hcrc_native_proposed_v1.json"


def log(run_dir, **row):
    row = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), **row}
    print(json.dumps(row), flush=True)
    with open(run_dir / "log.jsonl", "a") as handle:
        handle.write(json.dumps(row) + "\n")


def _git_head():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True,
                              timeout=10, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def with_requests(items, condition, config):
    """[(item, request)] for items whose audio is usable. Unusable items are counted and dropped."""
    kept, dropped = [], 0
    for item in items:
        try:
            kept.append((item, build_request(item.example, condition, config)))
        except (AudioInputError, ValueError, OSError):
            dropped += 1
    return kept, dropped


def evaluate(bundle, pairs, max_new_tokens):
    """Label-scored answers on validation pairs (the argmax of each allowed answer's log-prob,
    as the zero-shot --score-labels runs and the test evaluation do). Macro-F1 on originals;
    on twins, how often the twin label wins. ``max_new_tokens`` is unused (kept for the CLI)."""
    from .model import score_labels

    was_training = bundle.model.training
    bundle.model.eval()
    if bundle.adapter is not None:
        bundle.adapter.eval()
    answers = {}
    for item, request in pairs:
        scores = score_labels(bundle, request)
        answers[(item.group, item.kind)] = (item, max(scores, key=scores.get))
    originals = [(i, p) for (_, kind), (i, p) in answers.items() if kind == "original"]
    twins = [(i, p) for (_, kind), (i, p) in answers.items() if kind == "twin"]
    flips = [(p, answers[(i.group, "original")][1]) for i, p in twins if (i.group, "original") in answers]
    result = {"val_macro_f1": macro_f1([i.label for i, _ in originals], [p for _, p in originals]),
              "val_accuracy": sum(1 for i, p in originals if p == i.label) / max(1, len(originals)),
              "val_failed": sum(1 for _, p in originals if p is None),
              "val_n": len(originals),
              "val_twin_follows": sum(1 for i, p in twins if p == i.label) / max(1, len(twins)),
              "val_flip_rate": sum(1 for a, b in flips if a != b) / max(1, len(flips)),
              "val_twins": len(twins)}
    bundle.model.train(was_training)
    if bundle.adapter is not None:
        bundle.adapter.train(was_training)
    return result


def _seed(seed):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _setup(args, stage):
    if args.output.exists():
        sys.exit(f"output exists; choose a new directory: {args.output}")
    args.output.mkdir(parents=True)
    _seed(args.seed)
    log(args.output, event="start", stage=stage, args={k: str(v) for k, v in vars(args).items()})


def _data(args, config):
    started = time.time()
    train_items = load_items("train", config, splits_dir=args.splits_dir, twins=not args.no_twins,
                             limit=args.limit)
    val_items = load_items("eval", config, splits_dir=args.splits_dir, twins=True, limit=args.val_limit)
    train, train_dropped = with_requests(train_items, args.condition, config)
    val, val_dropped = with_requests(val_items, args.condition, config)
    log(args.output, event="data", train=len(train), train_dropped=train_dropped,
        train_twins=sum(1 for i, _ in train if i.kind == "twin"), val=len(val), val_dropped=val_dropped,
        seconds=round(time.time() - started, 1))
    return train, val


def _meta(args, config, bundle, stage, **extra):
    from .model import LORA_TARGETS, N_PROSODY_TOKENS
    from .prosody import FEATURE_NAMES
    return {"stage": stage, "run_name": args.output.name, "model_id": args.model_id, "revision": args.revision,
            "use_prosody": bundle.use_prosody, "n_prosody_tokens": N_PROSODY_TOKENS if bundle.use_prosody else 0,
            "prosody_features": list(FEATURE_NAMES) if bundle.use_prosody else [],
            "lora": {"rank": args.lora_rank, "alpha": args.lora_alpha, "targets": LORA_TARGETS},
            "condition": args.condition, "config_id": config["config_id"], "config_sha256": config["_sha256"],
            "labels": list(config["label_policy"]["labels"]), "seed": args.seed, "git_head": _git_head(),
            **extra}


def _save_if_best(args, bundle, config, stage, best, scores, **extra):
    from .model import save
    meta = _meta(args, config, bundle, stage, val=scores, **extra)
    save(bundle, args.output / "last", meta)
    if best is None or scores["val_macro_f1"] > best:
        save(bundle, args.output / "best", meta)
        log(args.output, event="best", **scores)
        return scores["val_macro_f1"]
    return best


def sft(args):
    import torch
    from .model import encode, load, lr_lambda, sequence_logps, trainable_parameters

    _setup(args, "sft")
    config = load_config(args.config)
    train, val = _data(args, config)
    stats = None if args.no_prosody else load_speaker_stats(args.speaker_stats)
    bundle = load(args.model_id, args.revision, use_prosody=not args.no_prosody, trainable=True,
                  lora_rank=args.lora_rank, lora_alpha=args.lora_alpha, speaker_stats=stats,
                  gradient_checkpointing=args.gradient_checkpointing)
    lora, adapter = trainable_parameters(bundle)
    log(args.output, event="model", lora_parameters=sum(p.numel() for p in lora),
        adapter_parameters=sum(p.numel() for p in adapter))
    groups = [{"params": lora, "lr": args.lr}] + ([{"params": adapter, "lr": args.adapter_lr}] if adapter else [])
    optimizer = torch.optim.AdamW(groups, weight_decay=0.0)
    items = [item for item, _ in train]
    request_of = {id(item): request for item, request in train}
    balanced = not args.no_matched and not args.no_balanced
    per_epoch = math.ceil(len(make_batches(items, args.batch_size, matched=not args.no_matched,
                                           balanced=balanced, seed=0)) / args.grad_accum)
    total = per_epoch * args.epochs
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda(int(0.03 * total), total))
    best, step = None, 0
    for epoch in range(args.epochs):
        batches = make_batches(items, args.batch_size, matched=not args.no_matched, balanced=balanced,
                               seed=args.seed * 1000 + epoch)
        log(args.output, event="epoch_data", epoch=epoch, balanced=balanced,
            items=sum(len(b) for b in batches), batches=len(batches),
            tags=dict(sorted(Counter(i.label for b in batches for i in b if i.kind == "original").items())))
        running, started = [], time.time()
        for index, batch in enumerate(batches):
            inputs, target = encode(bundle, [request_of[id(i)] for i in batch], [i.label for i in batch])
            sums, counts = sequence_logps(bundle, inputs, target)
            loss = -sums.sum() / counts.sum()
            (loss / args.grad_accum).backward()
            running.append(loss.item())
            if (index + 1) % args.grad_accum == 0 or index + 1 == len(batches):
                torch.nn.utils.clip_grad_norm_(lora + adapter, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                if step % args.log_every == 0:
                    log(args.output, event="train", epoch=epoch, step=step, of=total,
                        loss=round(sum(running) / len(running), 4), lr=scheduler.get_last_lr()[0],
                        seconds=round(time.time() - started, 1))
                    running = []
                if args.eval_every and step % args.eval_every == 0:
                    scores = evaluate(bundle, val, args.max_new_tokens)
                    log(args.output, event="eval", epoch=epoch, step=step, **scores)
                    best = _save_if_best(args, bundle, config, "sft", best, scores, epoch=epoch, step=step)
        scores = evaluate(bundle, val, args.max_new_tokens)
        log(args.output, event="eval", epoch=epoch, step=step, **scores)
        best = _save_if_best(args, bundle, config, "sft", best, scores, epoch=epoch, step=step)
    log(args.output, event="done", best_val_macro_f1=best)


def _pairs(train):
    """DPO pairs [(request, chosen, rejected)]: each clip that has a twin, in both directions."""
    return [(request, item.label, item.other_label) for item, request in train if item.other_label]


def dpo(args):
    import torch
    from .model import encode, load, lr_lambda, sequence_logps, trainable_parameters

    _setup(args, "dpo")
    init_meta = json.loads((args.init / "finetune_config.json").read_text())
    args.model_id, args.revision = init_meta["model_id"], init_meta["revision"]
    args.lora_rank, args.lora_alpha = init_meta["lora"]["rank"], init_meta["lora"]["alpha"]
    args.condition = init_meta["condition"]
    config = load_config(args.config)
    if config["_sha256"] != init_meta["config_sha256"]:
        sys.exit("the --config differs from the one the SFT checkpoint was trained with")
    args.no_twins = False
    train, val = _data(args, config)
    pairs = _pairs(train)
    if not pairs:
        sys.exit(f"no {TRANSPLANT_VARIANT} twins in the training data; run finetune.prepare")
    bundle = load(checkpoint=args.init, trainable=True)
    bundle.model.eval()  # no dropout: the policy and the reference see the same network
    lora, adapter = trainable_parameters(bundle)

    started = time.time()
    reference = []
    with torch.no_grad():
        for start in range(0, len(pairs), args.batch_size):
            chunk = pairs[start:start + args.batch_size]
            requests = [r for r, _, _ in chunk]
            inputs, target = encode(bundle, requests + requests,
                                    [c for _, c, _ in chunk] + [r for _, _, r in chunk])
            sums, _ = sequence_logps(bundle, inputs, target)
            n = len(chunk)
            reference.extend(zip(sums[:n].tolist(), sums[n:].tolist()))
    log(args.output, event="reference", pairs=len(pairs), seconds=round(time.time() - started, 1))

    # The starting point (the SFT checkpoint) is evaluated for reference only. It is not a DPO
    # candidate: DPO targets flip consistency, not macro-F1, so letting the start win would make
    # dpo/best a copy of the SFT model whenever DPO leaves macro-F1 flat.
    scores = evaluate(bundle, val, args.max_new_tokens)
    log(args.output, event="eval", epoch=-1, step=0, **scores)
    best = None

    groups = [{"params": lora, "lr": args.lr}] + ([{"params": adapter, "lr": args.lr}] if adapter else [])
    optimizer = torch.optim.AdamW(groups, weight_decay=0.0)
    per_epoch = math.ceil(math.ceil(len(pairs) / args.batch_size) / args.grad_accum)
    total = per_epoch * args.epochs
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda(int(0.1 * total), total))
    rng, step = random.Random(args.seed), 0
    for epoch in range(args.epochs):
        order = list(range(len(pairs)))
        rng.shuffle(order)
        chunks = [order[i:i + args.batch_size] for i in range(0, len(order), args.batch_size)]
        running, accuracy = [], []
        for index, chunk in enumerate(chunks):
            requests = [pairs[i][0] for i in chunk]
            inputs, target = encode(bundle, requests + requests,
                                    [pairs[i][1] for i in chunk] + [pairs[i][2] for i in chunk])
            sums, _ = sequence_logps(bundle, inputs, target)
            n = len(chunk)
            ref = torch.tensor([reference[i] for i in chunk], device=sums.device)
            margin = (sums[:n] - ref[:, 0]) - (sums[n:] - ref[:, 1])
            loss = -torch.nn.functional.logsigmoid(args.beta * margin).mean()
            (loss / args.grad_accum).backward()
            running.append(loss.item())
            accuracy.append((margin > 0).float().mean().item())
            if (index + 1) % args.grad_accum == 0 or index + 1 == len(chunks):
                torch.nn.utils.clip_grad_norm_(lora + adapter, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                if step % args.log_every == 0:
                    log(args.output, event="train", epoch=epoch, step=step, of=total,
                        loss=round(sum(running) / len(running), 4),
                        reward_accuracy=round(sum(accuracy) / len(accuracy), 3))
                    running, accuracy = [], []
        scores = evaluate(bundle, val, args.max_new_tokens)
        log(args.output, event="eval", epoch=epoch, step=step, **scores)
        best = _save_if_best(args, bundle, config, "dpo", best, scores, epoch=epoch, step=step,
                             init=str(args.init))
    log(args.output, event="done", best_val_macro_f1=best)


def main(argv=None):
    from baselines.qwen_backend import DEFAULT_MODEL_ID, DEFAULT_REVISION
    from baselines import CONDITIONS

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    stages = parser.add_subparsers(dest="stage", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--output", type=Path, required=True, help="new run directory")
    common.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="baseline config (labels, prompt)")
    common.add_argument("--splits-dir", type=Path)
    common.add_argument("--seed", type=int, default=0)
    common.add_argument("--batch-size", type=int, default=8)
    common.add_argument("--grad-accum", type=int, default=2)
    common.add_argument("--epochs", type=int)
    common.add_argument("--lr", type=float)
    common.add_argument("--limit", type=int, help="first N training clips (smoke test)")
    common.add_argument("--val-limit", type=int, help="first N validation clips")
    common.add_argument("--max-new-tokens", type=int, default=20)
    common.add_argument("--log-every", type=int, default=20)

    s = stages.add_parser("sft", parents=[common], help="stage 1")
    s.add_argument("--condition", choices=CONDITIONS, default="audio_context")
    s.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    s.add_argument("--revision", default=DEFAULT_REVISION)
    s.add_argument("--adapter-lr", type=float, default=1e-3)
    s.add_argument("--lora-rank", type=int, default=16)
    s.add_argument("--lora-alpha", type=int, default=32)
    s.add_argument("--speaker-stats", type=Path)
    s.add_argument("--eval-every", type=int, default=0, help="also evaluate every N optimizer steps")
    s.add_argument("--gradient-checkpointing", action="store_true")
    s.add_argument("--no-prosody", action="store_true", help="ablation: no prosody adapter (B3 when "
                   "combined with --no-twins --no-matched)")
    s.add_argument("--no-twins", action="store_true", help="ablation: original clips only")
    s.add_argument("--no-matched", action="store_true", help="ablation: random instead of lexically matched batches")
    s.add_argument("--no-balanced", action="store_true", help="ablation: matched batches with natural tag "
                   "frequencies (by default each word's tags are resampled to equal frequency)")

    d = stages.add_parser("dpo", parents=[common], help="stage 2")
    d.add_argument("--init", type=Path, required=True, help="SFT checkpoint directory (runs/<sft>/best)")
    d.add_argument("--beta", type=float, default=0.1)
    args = parser.parse_args(argv)
    if args.stage == "sft":
        args.epochs = args.epochs or 2
        args.lr = args.lr or 1e-4
        sft(args)
    else:
        args.epochs = args.epochs or 1
        args.lr = args.lr or 5e-6
        dpo(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
