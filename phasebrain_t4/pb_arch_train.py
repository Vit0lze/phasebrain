"""Deterministic PhaseBrain architecture training on a frozen SQLite corpus."""
from __future__ import annotations

import argparse
from contextlib import closing
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sqlite3
import sys
import time

PAD, BOS, SEP, EOS, BYTE = range(5)
VOCAB_SIZE = BYTE + 256
MIB = 2**20
CUDA_RESERVE = 1024 * MIB
MIN_ALLOCATOR = 512 * MIB


class InsufficientVram(RuntimeError):
    """The worker can defer the run until there is room on the shared GPU."""


def emit(event, **fields):
    print(json.dumps({"event": event, **fields}, ensure_ascii=False, allow_nan=False), flush=True)


def atomic_save(path, write):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        write(stream)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def save_json(path, payload):
    encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    atomic_save(path, lambda stream: stream.write(encoded.encode()))


def positive_integer(value, name, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def read_job(args):
    if args.job.lstrip().startswith("{"):
        raw = json.loads(args.job)
    else:
        raw = json.loads(Path(args.job).read_text(encoding="utf-8"))
    arch = raw.get("arch", raw)
    corpus = args.corpus or raw.get("corpus")
    if not corpus:
        raise ValueError("Specify corpus in the job or via --corpus")
    max_seq = positive_integer(arch.get("max_seq", 128), "max_seq", 8)
    seq_len = positive_integer(raw.get("seq_len", min(128, max_seq)), "seq_len", 8)
    if seq_len > max_seq:
        raise ValueError("seq_len cannot exceed max_seq")
    recipe = arch["recipe"]
    if not isinstance(recipe, str) or not recipe.strip():
        raise ValueError("recipe must be a nonempty string")
    ternary = arch.get("ternary", False)
    if type(ternary) is not bool:
        raise ValueError("ternary must be a JSON boolean")
    return {
        "id": raw.get("id"),
        "corpus": str(Path(corpus).expanduser().resolve(strict=True)),
        "width": positive_integer(arch["width"], "width"),
        "depth": positive_integer(arch["depth"], "depth"),
        "recipe": recipe,
        "ternary": ternary,
        "refinement_steps": positive_integer(arch.get("refinement_steps", 0), "refinement_steps", 0),
        "max_seq": max_seq,
        "seq_len": seq_len,
        "steps": positive_integer(args.steps if args.steps is not None else raw.get("steps", 100), "steps"),
        "seed": positive_integer(raw.get("seed", 41), "seed", 0),
        "val_every": positive_integer(raw.get("val_every", 100), "val_every"),
        "val_examples": positive_integer(raw.get("val_examples", 64), "val_examples"),
        "test_examples": positive_integer(raw.get("test_examples", 128), "test_examples"),
    }


def corpus_fingerprint(path):
    parts = {}
    for name in (path, path + "-wal"):
        candidate = Path(name)
        if candidate.exists():
            stat = candidate.stat()
            parts[candidate.name] = [stat.st_size, stat.st_mtime_ns]
    return parts


def experiment_signature(job):
    payload = {
        key: job[key] for key in (
            "corpus", "width", "depth", "recipe", "ternary", "refinement_steps",
            "max_seq", "seq_len", "seed", "val_examples"
        )
    }
    payload.update({"fingerprint": corpus_fingerprint(job["corpus"]), "tokenizer": "prefix-suffix-utf8-bytes-v1"})
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def get_corpus(job, test):
    database = sqlite3.connect(Path(job["corpus"]).as_uri() + "?mode=ro", uri=True)
    try:
        database.execute("PRAGMA query_only=ON")
        database.execute("BEGIN")
        split = "test" if test else "val"
        num_examples = job["test_examples"] if test else job["val_examples"]
        eval_ids = [row[0] for row in database.execute(
            "SELECT rowid FROM examples WHERE split=? ORDER BY rowid", (split,)
        )]
        eval_ids = random.Random(903271).sample(eval_ids, min(num_examples, len(eval_ids)))
        train_ids = [] if test else [
            row[0] for row in database.execute("SELECT rowid FROM examples WHERE split='train' ORDER BY rowid")
        ]
        if not eval_ids or (not test and not train_ids):
            raise ValueError(f"Corpus does not contain the required {split} and training records")
    except Exception:
        database.close()
        raise
    return database, train_ids, eval_ids


def example(database, row_id):
    source, question, answer = database.execute(
        "SELECT source,q,a FROM examples WHERE rowid=?", (row_id,)
    ).fetchone()
    if not all(isinstance(value, str) and value.strip() for value in (source, question, answer)):
        raise ValueError(f"Invalid corpus row {row_id}")
    return source, question, answer


def encode(question, answer, seq_len):
    """Reserve up to one third of the window for the prompt suffix."""
    prompt_budget = max(1, seq_len // 3 - 2)
    prefix = [BOS, *(BYTE + value for value in question.encode()[-prompt_budget:]), SEP]
    completion = [*(BYTE + value for value in answer.encode()[:seq_len]), EOS]
    completion = completion[:seq_len + 1 - len(prefix)]
    sequence = prefix + completion
    return sequence[:-1], [-100] * (len(prefix) - 1) + completion


class Sampler:
    def __init__(self, row_ids, seed):
        self.row_ids = row_ids
        self.seed = seed
        self.epoch = None
        self.order = []

    def at(self, position):
        epoch, cursor = divmod(position, len(self.row_ids))
        if epoch != self.epoch:
            self.order = list(self.row_ids)
            random.Random(self.seed + epoch).shuffle(self.order)
            self.epoch = epoch
        return self.order[cursor]


def configure_cuda(torch):
    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch CUDA is required")
    device = torch.device("cuda", 0)
    torch.cuda.init()
    torch.cuda.synchronize(device)
    free, total = torch.cuda.mem_get_info(device)
    cap = min(int(free * 0.70), free - CUDA_RESERVE)
    if cap < MIN_ALLOCATOR:
        raise InsufficientVram(f"Insufficient free CUDA VRAM: {free // MIB} MiB")
    torch.cuda.set_per_process_memory_fraction(cap / total, device)
    torch.cuda.reset_peak_memory_stats(device)
    return device, {
        "device": torch.cuda.get_device_name(device),
        "free_vram_mib": round(free / MIB, 2),
        "allocator_cap_mib": round(cap / MIB, 2),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
    }


def run(torch, Model, args, job, output, database, train_ids, eval_ids):
    from torch.nn.functional import cross_entropy

    signature = experiment_signature(job)
    device, runtime = configure_cuda(torch)
    torch.manual_seed(job["seed"])
    torch.cuda.manual_seed_all(job["seed"])
    start = time.monotonic()
    model = Model(
        VOCAB_SIZE, job["width"], job["depth"], job["recipe"], job["max_seq"],
        ternary=job["ternary"], refinement_steps=job["refinement_steps"],
    ).to(device)
    params = sum(parameter.numel() for parameter in model.parameters())
    emit("start", id=job["id"], signature=signature, mode="test" if args.test else "train",
         model_parameters=params, train_rows=len(train_ids), eval_rows=len(eval_ids), **runtime)

    def tensors(row_id):
        _, prompt, response = example(database, row_id)
        tokens, labels = encode(prompt, response, job["seq_len"])
        return (
            torch.tensor([tokens], dtype=torch.long, device=device),
            torch.tensor([labels], dtype=torch.long, device=device),
        )

    @torch.no_grad()
    def evaluate():
        model.eval()
        total_nll = torch.zeros((), device=device)
        total_tokens = torch.zeros((), device=device, dtype=torch.long)
        for row_id in eval_ids:
            tokens, labels = tensors(row_id)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = model(tokens)
            total_nll += cross_entropy(logits.float().flatten(0, 1), labels.flatten(), reduction="sum")
            total_tokens += (labels != -100).sum()
        count = int(total_tokens.item())
        nll = float(total_nll.item()) / count
        if not math.isfinite(nll):
            raise RuntimeError("Evaluation NLL is non-finite")
        return nll, count

    if args.test:
        saved = torch.load(output / f"{args.checkpoint}.pt", map_location="cpu", weights_only=True)
        if saved["signature"] != signature:
            raise ValueError("Test job differs from checkpoint's training configuration or corpus")
        model.load_state_dict(saved["model"])
        nll, count = evaluate()
        metrics = {
            "id": job["id"], "signature": signature, "step": saved["step"], "checkpoint": args.checkpoint,
            "test_nll": nll, "test_tokens": count, "test_examples": len(eval_ids),
            "model_parameters": params, "status": "ok",
        }
        save_json(output / "test_metrics.json", metrics)
        emit("test_complete", **metrics)
        return

    latest_path = output / "latest.pt"
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.05)
    scaler = torch.amp.GradScaler("cuda", init_scale=128.0)
    step = 0
    samples_seen = 0
    overflow_count = 0
    supervised_tokens = 0
    best_nll = None
    best_step = None
    baseline_nll = None
    if latest_path.exists():
        saved = torch.load(latest_path, map_location="cpu", weights_only=True)
        if saved["signature"] != signature:
            raise ValueError("Refusing to resume with changed architecture, corpus or selection")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        step = saved["step"]
        samples_seen = saved["samples_seen"]
        overflow_count = saved["overflow_count"]
        supervised_tokens = saved["supervised_tokens"]
        best_nll = saved["best_validation_nll"]
        best_step = saved["best_step"]
        baseline_nll = saved["baseline_validation_nll"]
        torch.set_rng_state(saved["cpu_rng"])
        torch.cuda.set_rng_state(saved["cuda_rng"], device)
        del saved
        if step > job["steps"]:
            raise ValueError("Requested cumulative step target is lower than checkpoint progress")
    if baseline_nll is None:
        baseline_nll, count = evaluate()
        emit("validation_baseline", step=0, validation_nll=baseline_nll, val_tokens=count)

    sampler = Sampler(train_ids, job["seed"])
    consecutive_overflows = 0
    current_loss = None
    while True:
        if step == job["steps"] or (step and step % job["val_every"] == 0 and current_loss is not None):
            nll, count = evaluate()
            best = best_nll is None or nll < best_nll
            if best:
                best_nll = nll
                best_step = step
            payload = {
                "signature": signature, "model": model.state_dict(), "step": step,
                "samples_seen": samples_seen, "overflow_count": overflow_count,
                "supervised_tokens": supervised_tokens, "best_validation_nll": best_nll,
                "best_step": best_step, "baseline_validation_nll": baseline_nll,
            }
            if best:
                atomic_save(output / "best.pt", lambda stream: torch.save(payload, stream))
            payload.update({
                "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                "cpu_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(device),
            })
            atomic_save(latest_path, lambda stream: torch.save(payload, stream))
            metrics = {
                "id": job["id"], "signature": signature, "step": step, "best_step": best_step,
                "status": "ok" if step == job["steps"] else "running",
                "model_parameters": params, "best_validation_nll": best_nll,
                "baseline_validation_nll": baseline_nll, "latest_validation_nll": nll,
                "val_tokens": count, "val_examples": len(eval_ids), "samples_seen": samples_seen,
                "overflow_count": overflow_count, "supervised_tokens": supervised_tokens,
                "latest_train_loss": current_loss,
                "elapsed_seconds": round(time.monotonic() - start, 3),
                "peak_reserved_mib": round(torch.cuda.max_memory_reserved(device) / MIB, 2),
            }
            save_json(output / "metrics.json", metrics)
            emit("validation", **metrics)
            if step == job["steps"]:
                return
            current_loss = None

        model.train()
        row_id = sampler.at(samples_seen)
        tokens, labels = tensors(row_id)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            logits = model(tokens)
            loss = cross_entropy(logits.float().flatten(0, 1), labels.flatten())
        loss_value = float(loss.detach().item())
        if not math.isfinite(loss_value):
            raise RuntimeError("Training loss is non-finite")
        previous_scale = scaler.get_scale()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        samples_seen += 1
        if scaler.get_scale() < previous_scale:
            overflow_count += 1
            consecutive_overflows += 1
            if consecutive_overflows >= 16:
                raise RuntimeError("16 consecutive FP16 overflow skips")
            continue
        consecutive_overflows = 0
        step += 1
        current_loss = loss_value
        supervised_tokens += int((labels != -100).sum().item())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True, help="JSON file path or inline JSON")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--corpus")
    parser.add_argument("--steps", type=int, help="Override the cumulative update target")
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--inspect", action="store_true", help="Validate the job and corpus without importing PyTorch")
    parser.add_argument("--checkpoint", choices=("best", "latest"), default="best")
    args = parser.parse_args()
    try:
        job = read_job(args)
        args.output.mkdir(parents=True, exist_ok=True)
        with (args.output / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.test and not args.inspect and not (args.output / f"{args.checkpoint}.pt").is_file():
                raise FileNotFoundError(f"Checkpoint {args.checkpoint}.pt is missing")
            database, train_ids, eval_ids = get_corpus(job, args.test)
            with closing(database):
                if args.inspect:
                    for row_id in [*train_ids[:1], *eval_ids[:1]]:
                        _, prompt, response = example(database, row_id)
                        encode(prompt, response, job["seq_len"])
                    emit("inspect_complete", signature=experiment_signature(job),
                         train_rows=len(train_ids), eval_rows=len(eval_ids), status="ok")
                    return 0
                import torch
                from pb_arch_models import Model
                run(torch, Model, args, job, args.output, database, train_ids, eval_ids)
    except Exception as error:
        emit("error", error_type=type(error).__name__, detail=str(error))
        return 75 if isinstance(error, InsufficientVram) else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
