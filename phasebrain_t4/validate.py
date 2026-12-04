"""Evaluate PhaseBrain checkpoints by generation and save replayable model traces."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import closing, nullcontext
import gzip
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import sqlite3
import sys
import time

MIB = 2**20
MILLION_CONTEXT = 1_000_001
PROJECT = Path(__file__).resolve().parent.parent
FORMAT_VERSION = 1
# A finite-window adapter has a hard input limit. A native recurrent adapter
# must propagate actual model state between all prefill calls. External memory
# is a different evaluation mode: it requires a real index/write/read interface
# and separate ingested/retrieved/direct-attention token accounting.
CONTEXT_MODES = ("finite_window", "native_recurrent_stream", "external_memory")


def emit(event, **values):
    print(json.dumps({"event": event, **values}, ensure_ascii=False, allow_nan=False), flush=True)


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(MIB), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def atomic_file(path, write):
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        write(stream)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def write_json(path, payload):
    text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
    atomic_file(path, lambda stream: stream.write((text + "\n").encode()))


def append_json(path, payload):
    text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(text + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def load_jsonl(path):
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def check_cases(cases):
    if not cases:
        raise ValueError("Questions file has no cases")
    seen = set()
    for index, case in enumerate(cases):
        for field in ("id", "difficulty", "family", "prompt", "answer"):
            if not isinstance(case.get(field), str) or not case[field].strip():
                raise ValueError(f"Question row {index + 1} has no nonempty string {field!r}")
        if case["id"] in seen:
            raise ValueError(f"Duplicate question id {case['id']!r}")
        seen.add(case["id"])


def json_arg(value):
    if value.lstrip().startswith("{"):
        return json.loads(value)
    return json.loads(Path(value).read_text(encoding="utf-8"))


def device_for(torch, name):
    if name != "cuda":
        raise ValueError("The T4 campaign requires CUDA.")
    from phasebrain_t4.pilot import preflight
    from pb_arch_train import configure_cuda

    runtime = preflight()
    device, allocator = configure_cuda(torch)
    return device, {**runtime, **allocator}


class ArchitectureAdapter:
    """Finite window with training-accurate prompt encoding."""

    architecture = "pb_arch"
    context_mode = "finite_window"

    def __init__(self, torch, device, args):
        from phasebrain_t4.pilot import load_training_checkpoint
        from pb_arch_models import Model
        from pb_arch_train import BOS, BYTE, EOS, PAD, SEP, VOCAB_SIZE

        if not args.job:
            raise ValueError("--job is required for a pb_arch .pt checkpoint")
        job = json_arg(args.job)
        config = job.get("arch", job)
        self.window = config.get("max_seq", 128)
        self.seq_len = job.get("seq_len", min(128, self.window))
        if not 8 <= self.seq_len <= self.window:
            raise ValueError("Checkpoint job has invalid max_seq/seq_len")
        self.token_info = {"bos": BOS, "byte": BYTE, "eos": EOS, "pad": PAD, "sep": SEP}
        self.stop_tokens = {EOS}
        self.invalid_tokens = (PAD, BOS, SEP)
        self.model = Model(
            VOCAB_SIZE, config["width"], config["depth"], config["recipe"], self.window,
            ternary=config.get("ternary", False), refinement_steps=config.get("refinement_steps", 0),
        )
        saved = load_training_checkpoint(args.checkpoint)
        if not isinstance(saved, dict) or "model" not in saved:
            raise ValueError("Checkpoint lacks the expected model state dictionary")
        self.model.load_state_dict(saved["model"])
        self.model.to(device).eval()
        self.metadata = {
            "recipe": config["recipe"], "width": config["width"], "depth": config["depth"],
            "max_seq": self.window, "train_seq_len": self.seq_len,
            "checkpoint_step": saved.get("step"), "signature": saved.get("signature"),
        }

    def encode(self, prompt, *, training_prompt=False):
        tokens = prompt.encode("utf-8")
        if training_prompt:
            tokens = tokens[-max(1, self.seq_len // 3 - 2):]
        return [self.token_info["bos"], *(self.token_info["byte"] + val for val in tokens), self.token_info["sep"]]

    def count(self, prompt):
        return len(prompt.encode("utf-8")) + 2

    def decode(self, tokens):
        byte = self.token_info["byte"]
        return bytes(token - byte for token in tokens if byte <= token < byte + 256).decode(
            "utf-8", errors="replace"
        )

    def forward(self, tokens, state):
        if state is not None:
            raise AssertionError("Finite-window adapter received a recurrent state")
        return self.model(tokens)[0, -1], None


class PB09Adapter:
    """PB09's GRU hidden state is carried across chunks natively, without retrieval."""

    architecture = "pb09"
    context_mode = "native_recurrent_stream"
    window = None

    def __init__(self, torch, device, args):
        if not args.pb09_source:
            raise ValueError("--pb09-source is required for a PB09 .pb checkpoint")
        source = args.pb09_source.resolve(strict=True)
        if source.is_file() and source.suffix.lower() != ".zip":
            raise ValueError("--pb09-source must be the PhaseBrain source ZIP or a source directory")
        sys.path.insert(0, str(source))
        try:
            self.runtime = importlib.import_module("phasebrain")
        finally:
            sys.path.pop(0)
        with closing(sqlite3.connect(args.checkpoint.resolve().as_uri() + "?mode=ro", uri=True)) as con:
            values = dict(con.execute(
                "SELECT k, v FROM assets WHERE k IN ('weights','codec','manifest')"
            ))
        import io
        manifest = json.loads(values["manifest"])
        if manifest.get("format") != "PB09":
            raise ValueError("Only PB09 .pb manifests are supported")
        self.codec = self.runtime.Codec(json.loads(values["codec"]))
        self.model = self.runtime.Brain(
            self.codec.n, manifest.get("reason_steps", 2), manifest.get("width", 384), manifest.get("layers", 6)
        )
        self.model.load_state_dict(torch.load(io.BytesIO(values["weights"]), map_location="cpu", weights_only=True))
        self.model.to(device).eval()
        self.stop_tokens = {self.runtime.EOS}
        self.invalid_tokens = tuple(i for i in range(self.runtime.BASE) if i != self.runtime.EOS)
        self.metadata = {
            "width": manifest.get("width", 384), "depth": manifest.get("layers", 6),
            "state_protocol": "phasebrain.Brain.forward(tokens, state) returns recurrent GRU state",
            "context_limit": "no fixed array limit; history is compressed into the recurrent state",
        }

    def encode(self, prompt, *, training_prompt=False):
        return [self.runtime.BOS, self.runtime.USR, *self.codec.encode(prompt), self.runtime.ASS]

    def count(self, prompt):
        return len(self.encode(prompt))

    def decode(self, tokens):
        return self.codec.decode(tokens)

    def forward(self, tokens, state):
        hidden, state = self.model(tokens, state=state)
        return self.model.project(hidden[:, -1])[0], state


class TraceWriter:
    """Capture named module tensors and a seekable binary stream of their original bytes."""

    def __init__(self, torch, prefix, mode, reserve_bytes, module_pattern=None, long_prefill_mode=None):
        self.torch = torch
        self.prefix = prefix
        self.mode = mode
        self.module_pattern = module_pattern
        self.long_prefill_mode = long_prefill_mode
        self.reserve_bytes = reserve_bytes
        self.phase = "prefill"
        self.step = 0
        self.records = 0
        self.module_hits = Counter()
        self.offset = 0
        self.metadata = None
        self.binary = None
        self.handles = []

    def __enter__(self):
        if self.mode == "none":
            return self
        self.check_disk()
        self.metadata = gzip.open(self.prefix.with_suffix(".jsonl.gz.tmp"), "wt", encoding="utf-8")
        if self.mode == "full":
            self.binary = self.prefix.with_suffix(".bin.tmp").open("wb")
        return self

    def __exit__(self, error_type, error, traceback):
        for handle in self.handles:
            handle.remove()
        if self.metadata is None:
            return
        self.metadata.close()
        if self.binary is not None:
            self.binary.flush()
            os.fsync(self.binary.fileno())
            self.binary.close()
        if error_type is not None:
            return
        self.prefix.with_suffix(".jsonl.gz.tmp").replace(self.prefix.with_suffix(".jsonl.gz"))
        if self.binary is not None:
            self.prefix.with_suffix(".bin.tmp").replace(self.prefix.with_suffix(".bin"))

    def check_disk(self, emitted_bytes=0):
        free = shutil.disk_usage(self.prefix.parent).free
        if free < self.reserve_bytes + emitted_bytes:
            raise OSError(
                f"Debug capture needs {emitted_bytes} bytes beyond a {self.reserve_bytes // MIB} MiB reserve; "
                f"only {free // MIB} MiB free"
            )

    def attach(self, model):
        if self.mode != "none":
            for name, module in model.named_modules():
                label = name or "$"
                if self.module_pattern is None or self.module_pattern.search(label):
                    self.handles.append(module.register_forward_hook(self.hook(label), with_kwargs=True))

    def hook(self, name):
        def observe(module, args, kwargs, output):
            record = {
                "module": name, "phase": self.phase, "step": self.step,
                "capture_mode": self.capture_mode(),
                "inputs": self.describe(args), "keyword_inputs": self.describe(kwargs),
                "outputs": self.describe(output),
            }
            self.metadata.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            self.records += 1
            self.module_hits[name] += 1
        return observe

    def capture_mode(self):
        if self.phase == "prefill" and self.mode == "full" and self.long_prefill_mode:
            return self.long_prefill_mode
        return self.mode

    def describe(self, value):
        if self.torch.is_tensor(value):
            return self.describe_tensor(value)
        if isinstance(value, (tuple, list)):
            return [self.describe(part) for part in value]
        if isinstance(value, dict):
            return {str(key): self.describe(part) for key, part in value.items()}
        if value is None or isinstance(value, (str, bool, int)):
            return value
        if isinstance(value, float):
            return value if math.isfinite(value) else None
        return {"type": type(value).__name__}

    def describe_tensor(self, tensor):
        original = tensor.detach()
        total_bytes = original.numel() * original.element_size()
        cpu = original.to("cpu").contiguous()
        flat = cpu.reshape(-1)
        descriptor = {
            "shape": list(cpu.shape), "dtype": str(cpu.dtype), "device": str(original.device),
            "numel": original.numel(), "nbytes": total_bytes,
        }
        import numpy as np
        if flat.numel():
            stats = flat.float().numpy()
            finite = stats[np.isfinite(stats)]
            descriptor.update({
                "finite": int(finite.size), "nonfinite": int(stats.size - finite.size),
                "min": float(finite.min()) if finite.size else None,
                "max": float(finite.max()) if finite.size else None,
                "mean": float(finite.mean(dtype=np.float64)) if finite.size else None,
                "std": float(finite.std(dtype=np.float64)) if finite.size else None,
            })
            if self.capture_mode() in ("sample", "full"):
                descriptor["sample"] = [float(item) if np.isfinite(item) else None for item in stats[-16:]]
        if self.capture_mode() == "full":
            self.check_disk(total_bytes + 4096)
            data = flat.view(self.torch.uint8).numpy().tobytes()
            descriptor.update({"binary_offset": self.offset, "binary_length": len(data)})
            self.binary.write(data)
            self.offset += len(data)
        return descriptor


def generate(torch, adapter, device, prompt_ids, args, trace, *, long_context=False):
    logits_rows = []
    token_ids = []
    state = None
    observed_prefill = 0
    pending = list(prompt_ids) if adapter.window is not None else None
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    started = time.monotonic()

    def forward(ids, recurrent_state, phase, step):
        trace.phase, trace.step = phase, step
        input_tensor = torch.tensor([ids], dtype=torch.long, device=device)
        autocast = torch.autocast(device_type="cuda", dtype=torch.float16) if args.fp16 else nullcontext()
        with autocast:
            return adapter.forward(input_tensor, recurrent_state)

    with torch.inference_mode():
        if adapter.window is None:
            for offset in range(0, len(prompt_ids), args.context_chunk):
                ids = prompt_ids[offset:offset + args.context_chunk]
                logits, state = forward(ids, state, "prefill", offset)
                observed_prefill += len(ids)
                if long_context and observed_prefill // 65536 > offset // 65536:
                    emit("context_progress", processed_tokens=observed_prefill, input_tokens=len(prompt_ids))
        else:
            logits, _ = forward(pending, None, "prefill", 0)
            observed_prefill = len(pending)
        stop_reason = "generation_budget"
        for step in range(args.max_new_tokens):
            values = logits.detach().float()
            if not bool(torch.isfinite(values).all().item()):
                raise RuntimeError(f"Non-finite logits at generated token {step}")
            logits_rows.append(values.cpu().clone())
            select = values.clone()
            if adapter.invalid_tokens:
                select[list(adapter.invalid_tokens)] = -torch.inf
            token = int(select.argmax().item())
            token_ids.append(token)
            if token in adapter.stop_tokens:
                stop_reason = "eos"
                break
            if step + 1 == args.max_new_tokens:
                break
            if pending is not None:
                if len(pending) == adapter.window:
                    stop_reason = "window_limit"
                    break
                pending.append(token)
                logits, _ = forward(pending, None, "decode", step + 1)
            else:
                logits, state = forward([token], state, "decode", step + 1)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    runtime = {
        "elapsed_seconds": round(time.monotonic() - started, 6),
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated(device) / MIB, 3) if device.type == "cuda" else None,
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved(device) / MIB, 3) if device.type == "cuda" else None,
        "input_tokens_processed": observed_prefill,
        "output_tokens_generated": len(token_ids),
        "stop_reason": stop_reason,
    }
    return token_ids, torch.stack(logits_rows), runtime


def render_context(adapter, spec):
    filler = spec["filler"]
    if not filler:
        raise ValueError("Context filler is empty")
    target = max(MILLION_CONTEXT, int(spec["target_tokens"]))
    inserts = sorted(spec["inserts"], key=lambda entry: entry["fraction"])
    if any(not 0 <= item["fraction"] <= 1 for item in inserts):
        raise ValueError("Context inserts require a fraction between 0 and 1")

    def build(repeats):
        parts = []
        position = 0
        for item in inserts:
            stop = int(repeats * item["fraction"])
            parts += [filler * (stop - position), "\n", item["text"], "\n"]
            position = stop
        parts += [filler * (repeats - position), "\n", spec["query"]]
        return "".join(parts)

    overhead = adapter.count(build(0))
    slope = max(1, (adapter.count(build(32)) - overhead) / 32)
    repetitions = max(1, math.ceil((target - overhead) / slope))
    for _ in range(8):
        prompt = build(repetitions)
        count = adapter.count(prompt)
        if count >= target:
            return prompt, count, target, repetitions
        repetitions += max(1, math.ceil((target - count) / slope))
    raise RuntimeError(f"Context {spec.get('id', '?')} did not reach its promised token length")


def cursor_file(number, is_context):
    return f'{"context" if is_context else "case"}-{number:06d}'


def execute_case(torch, device, adapter, args, output, case, number, *, is_context=False, prepared=None):
    prefix = cursor_file(number, is_context)
    if is_context:
        prompt, exact_count, target, repetitions = prepared
        context_details = dict(
            target_tokens=target, prepared_input_tokens=exact_count,
            filler_repetitions=repetitions, mode=adapter.context_mode,
            prepared_prompt_sha256=hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        )
        if adapter.window is not None and exact_count > adapter.window:
            return {
                "id": case["id"], "family": case.get("pattern"), "status": "unsupported",
                "reason": "input_exceeds_model_window", "window_tokens": adapter.window,
                "input_tokens_processed": 0, **context_details,
            }
        prompt_ids = adapter.encode(prompt)
        if len(prompt_ids) != exact_count:
            raise RuntimeError("Context token count changed between preparation and generation")
    else:
        prompt = case["prompt"]
        exact_count = adapter.count(prompt)
        if adapter.window is not None and exact_count > adapter.window:
            return {
                "id": case["id"], "family": case["family"], "difficulty": case["difficulty"],
                "status": "unsupported", "reason": "input_exceeds_model_window",
                "prompt_tokens_original": exact_count, "window_tokens": adapter.window,
                "input_tokens_processed": 0, "index": number,
            }
        prompt_ids = adapter.encode(prompt)
        context_details = {}
    trace_prefix = output / "activation" / prefix
    shard = output / "logits" / f"{prefix}.pt"
    long_prefill_mode = args.long_prefill_mode if is_context else None
    with TraceWriter(torch, trace_prefix, args.activation_mode, args.disk_reserve_mib * MIB,
                     args.trace_module, long_prefill_mode) as trace:
        trace.attach(adapter.model)
        token_ids, logits, runtime = generate(torch, adapter, device, prompt_ids, args, trace, long_context=is_context)
        trace.check_disk(logits.numel() * logits.element_size() + 65536)
        atomic_file(shard, lambda stream: torch.save({
            "format": FORMAT_VERSION, "id": case["id"], "token_ids": token_ids,
            "logits": logits, "axis": ["generated_token", "native_vocab_token_id"],
        }, stream))
    decoded = adapter.decode(token_ids)
    record = {
        "id": case["id"], "family": case.get("pattern") if is_context else case["family"],
        "status": "ok", "exact_match": decoded.strip() == case["answer"].strip(),
        "expected": case["answer"], "generated": decoded, "prompt_tokens_original": exact_count,
        "prompt_tokens_omitted": exact_count - len(prompt_ids), "index": number,
        "logits_shard": str(shard.relative_to(output)), "debug_mode": args.activation_mode,
        "long_prefill_mode": long_prefill_mode,
        "debug_module_records": trace.records, "debug_tensor_bytes": trace.offset,
        "debug_module_hits": dict(trace.module_hits),
        **runtime, **context_details,
    }
    if args.activation_mode != "none":
        record["activation_index"] = str(trace_prefix.with_suffix(".jsonl.gz").relative_to(output))
    if args.activation_mode == "full":
        record["activation_binary"] = str(trace_prefix.with_suffix(".bin").relative_to(output))
    if not is_context:
        record["difficulty"] = case["difficulty"]
    return record


def summarize(records, contexts, info, status):
    difficulty = defaultdict(Counter)
    family = defaultdict(Counter)
    for row in records:
        score = {
            "total": 1, "scored": int(row["status"] == "ok"),
            "exact": int(row.get("exact_match", False)),
            "unsupported": int(row["status"] == "unsupported"),
        }
        difficulty[row["difficulty"]].update(score)
        family[row["family"]].update(score)
    exact = sum(row.get("exact_match", False) for row in records)
    scored = sum(row["status"] == "ok" for row in records)
    context_scored = sum(row["status"] == "ok" for row in contexts)
    context_exact = sum(row.get("exact_match", False) for row in contexts)
    return {
        "status": status, "checkpoint": info["checkpoint"], "checkpoint_sha256": info["checkpoint_sha256"],
        "adapter": info["adapter"], "model": info["model"], "runtime": info["runtime"],
        "total": len(records), "scored": scored, "exact": exact,
        "unsupported": len(records) - scored, "exact_match_rate": exact / scored if scored else None,
        "difficulty": dict(difficulty), "family": dict(family),
        "context_statuses": dict(Counter(row["status"] for row in contexts)),
        "context_scored": context_scored, "context_exact": context_exact,
        "peak_allocated_mib": max((row.get("peak_allocated_mib") or 0.0 for row in records + contexts), default=0.0),
        "peak_reserved_mib": max((row.get("peak_reserved_mib") or 0.0 for row in records + contexts), default=0.0),
        "instrumented_elapsed_seconds": sum(row.get("elapsed_seconds", 0.0) for row in records + contexts),
        "short_prompts_truncated": sum(row.get("prompt_tokens_omitted", 0) > 0 for row in records),
        "debug_tensor_bytes": sum(row.get("debug_tensor_bytes", 0) for row in records + contexts),
    }


def model_inventory(model, args):
    def eligible(label):
        return args.activation_mode != "none" and (
            args.trace_module is None or args.trace_module.search(label) is not None
        )

    modules = []
    for name, module in model.named_modules():
        label = name or "$"
        modules.append({
            "name": label, "type": type(module).__name__, "hook_registered": eligible(label),
            "parameters_direct": sum(p.numel() for p in module.parameters(recurse=False)),
        })
    parameters = [
        {
            "name": name, "shape": list(parameter.shape), "dtype": str(parameter.dtype),
            "count": parameter.numel(), "requires_grad": parameter.requires_grad,
        }
        for name, parameter in model.named_parameters()
    ]
    return {
        "modules": modules, "parameters": parameters,
        "parameter_count": sum(item["count"] for item in parameters),
        "coverage_scope": "Registered nn.Module forward inputs and outputs, including keyword tensors",
        "not_individually_hooked": [
            "Functional Tensor/PyTorch ops inside a module",
            "Fused recurrent, attention or GPU kernel internals",
            "Checkpoint parameter gradients; this run uses inference",
        ],
    }


def save_receipts(output, records, contexts, info, inventory, status):
    hits = Counter()
    for row in records + contexts:
        hits.update(row.get("debug_module_hits", {}))
    modules = [{**module, "hit_count": hits[module["name"]]} for module in inventory["modules"]]
    coverage = {
        **inventory, "modules": modules,
        "modules_hit": sum(item["hit_count"] > 0 for item in modules),
        "modules_unhit": sum(item["hit_count"] == 0 for item in modules),
    }
    write_json(output / "module_inventory.json", coverage)
    summary = summarize(records, contexts, info, status)
    summary.update({
        "model_parameters": inventory["parameter_count"],
        "activation_modules_hit": coverage["modules_hit"],
        "activation_modules_unhit": coverage["modules_unhit"],
    })
    write_json(output / "summary.json", summary)
    write_json(output / "metrics.json", summary)
    return summary


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--job", help="Job JSON path or literal for a pb_arch .pt checkpoint")
    parser.add_argument("--pb09-source", type=Path, help="Source ZIP or directory for a PB09 .pb checkpoint")
    parser.add_argument("--questions", required=True, type=Path)
    parser.add_argument("--contexts", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    parser.add_argument("--fp16", action="store_true", help="Use CUDA float16 autocast during generation")
    parser.add_argument("--context-chunk", type=int, default=1024)
    parser.add_argument("--long-prefill-mode", choices=("stats", "full"), default="stats",
                        help="Capture statistics or raw tensors during long-context ingestion")
    parser.add_argument("--activation-mode", "--trace", choices=("full", "sample", "stats", "none"), default="full")
    parser.add_argument("--trace-module", type=re.compile, help="Optional regex to narrow instrumented module names")
    parser.add_argument("--disk-reserve-mib", type=int, default=1024)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if min(args.max_new_tokens, args.limit, args.context_chunk) < 1 or min(args.start, args.disk_reserve_mib) < 0:
        parser.error("Invalid negative start or reserve, or zero generation budget, limit or chunk size")
    if args.fp16 and args.device != "cuda":
        parser.error("--fp16 requires CUDA")
    return args


def main():
    args = parse_args()
    if str(PROJECT) not in sys.path:
        sys.path.insert(0, str(PROJECT))
    import torch

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / "activation").mkdir(exist_ok=True)
    (output / "logits").mkdir(exist_ok=True)
    import fcntl
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return run_session(torch, args, output)


def run_session(torch, args, output):
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)
    cases = load_jsonl(args.questions)
    check_cases(cases)
    selection = cases[args.start:args.start + args.limit]
    if not selection:
        raise ValueError("Question range selects no cases")
    contexts = json.loads(args.contexts.read_text(encoding="utf-8")) if args.contexts else []
    if not isinstance(contexts, list):
        raise ValueError("Contexts file must be a JSON list")
    device, runtime = device_for(torch, args.device)
    shutil.disk_usage(output)
    adapter_class = PB09Adapter if args.checkpoint.suffix.lower() == ".pb" else ArchitectureAdapter
    adapter = adapter_class(torch, device, args)
    inventory = model_inventory(adapter.model, args)
    info_path = output / "run.json"
    quality_path = output / "records.jsonl"
    contexts_path = output / "context_results.jsonl"
    identity = {
        "format": FORMAT_VERSION, "checkpoint_sha256": digest(args.checkpoint), "checkpoint": str(args.checkpoint),
        "questions_sha256": digest(args.questions), "contexts_sha256": digest(args.contexts) if args.contexts else None,
        "adapter": adapter.architecture, "model": adapter.metadata, "start": args.start, "limit": args.limit,
        "options": {"device": args.device, "fp16": args.fp16, "context_chunk": args.context_chunk,
                    "max_new_tokens": args.max_new_tokens, "activation_mode": args.activation_mode,
                    "long_prefill_mode": args.long_prefill_mode,
                    "trace_module": args.trace_module.pattern if args.trace_module else None},
    }
    if info_path.exists():
        previous = json.loads(info_path.read_text(encoding="utf-8"))
        if not args.resume or previous["identity"] != identity:
            raise ValueError("Output already contains a different run, or --resume was omitted")
    info = {**identity, "identity": identity, "runtime": runtime}
    write_json(info_path, info)
    write_json(output / "module_inventory.json", inventory)
    records = load_jsonl(quality_path)
    completed = {row["id"] for row in records}
    context_rows = load_jsonl(contexts_path)
    finished_contexts = {row["id"] for row in context_rows}
    emit("validation_start", adapter=adapter.architecture, questions=len(selection), context_cases=len(contexts),
         resumed=len(completed), activation_mode=args.activation_mode)
    try:
        for number, case in enumerate(selection, args.start):
            if case["id"] in completed:
                continue
            result = execute_case(torch, device, adapter, args, output, case, number)
            append_json(quality_path, result)
            records.append(result)
            emit("case_complete", id=result["id"], index=number, status=result["status"],
                 exact_match=result.get("exact_match"), elapsed_seconds=result.get("elapsed_seconds"),
                 total=len(records))
        for number, case in enumerate(contexts):
            if case["id"] in finished_contexts:
                continue
            prepared = render_context(adapter, case)
            result = execute_case(torch, device, adapter, args, output, case, number, is_context=True, prepared=prepared)
            append_json(contexts_path, result)
            context_rows.append(result)
            emit("context_complete", id=result["id"], status=result["status"],
                 prepared_input_tokens=result["prepared_input_tokens"], input_tokens_processed=result["input_tokens_processed"])
    except BaseException:
        save_receipts(output, records, context_rows, info, inventory, "incomplete")
        raise
    summary = save_receipts(output, records, context_rows, info, inventory, "ok")
    emit("validation_complete", **summary)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        emit("error", error_type="KeyboardInterrupt", detail="Interrupted")
        sys.exit(130)
    except Exception as error:
        emit("error", error_type=type(error).__name__, detail=str(error))
        sys.exit(75 if type(error).__name__ == "InsufficientVram" else 1)
