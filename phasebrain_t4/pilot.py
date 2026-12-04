"""T4-only measured GRU control using the PhaseBrain evaluator architecture.

This is a conventional byte-token GRU baseline. It does not add authorial
mechanisms. The corpus must be real JSONL with nonempty ``prompt`` and
``answer`` strings; only answer tokens contribute to the language-model loss.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import platform
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch
from torch.nn.functional import cross_entropy

try:
    from .pb_arch_models import Model
    from .pb_arch_train import BOS, BYTE, EOS, SEP, VOCAB_SIZE, encode
except ImportError:  # Also supports execution from inside phasebrain_t4/.
    from pb_arch_models import Model
    from pb_arch_train import BOS, BYTE, EOS, SEP, VOCAB_SIZE, encode


BASELINE_JOB = {
    "id": "gru_control",
    "width": 320,
    "depth": 3,
    "recipe": "gru",
    "ternary": False,
    "refinement_steps": 0,
    "max_seq": 1024,
    "seq_len": 128,
    "seed": 41,
}
PILOT_STEPS = 512
MIB = 1024 * 1024


def _nvidia_smi(device_index: int = 0) -> dict[str, str]:
    command = ["nvidia-smi", f"--id={device_index}", "--query-gpu=name,compute_cap,driver_version,memory.total", "--format=csv,noheader,nounits"]
    try:
        result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError("Cannot verify the host NVIDIA driver with nvidia-smi; refusing to run.") from exc
    fields = [part.strip() for part in result.stdout.strip().split(",")]
    if len(fields) != 4:
        raise RuntimeError(f"Unexpected nvidia-smi response: {result.stdout!r}")
    return dict(zip(("name", "compute_capability", "driver_version", "vram_total_mib"), fields))


def _ram_info() -> dict[str, int | None]:
    info: dict[str, int | None] = {"ram_total_mib": None, "ram_available_mib": None}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, value = line.split(":", 1)
            if key in ("MemTotal", "MemAvailable"):
                info["ram_total_mib" if key == "MemTotal" else "ram_available_mib"] = int(value.split()[0]) // 1024
    except (OSError, ValueError):
        pass
    return info


def preflight(device_index: int = 0) -> dict[str, Any]:
    """Verify CUDA T4/sm75 and expose host/runtime memory before any training."""
    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch CUDA is unavailable; this pilot has no CPU fallback.")
    if device_index < 0 or device_index >= torch.cuda.device_count():
        raise RuntimeError(f"CUDA device {device_index} is not visible.")
    device = torch.device(f"cuda:{device_index}")
    torch.cuda.set_device(device)
    torch.cuda.init()
    torch.cuda.synchronize(device)
    props = torch.cuda.get_device_properties(device)
    driver = _nvidia_smi(device_index)
    if "T4" not in props.name.upper() or (props.major, props.minor) != (7, 5):
        raise RuntimeError(f"Only an NVIDIA T4 (sm75) is allowed; found {props.name}, sm{props.major}{props.minor}.")
    if "T4" not in driver["name"].upper() or driver["compute_capability"] != "7.5":
        raise RuntimeError(f"Host driver reports a non-T4 device: {driver}.")
    if not driver["driver_version"] or driver["driver_version"].lower() == "n/a":
        raise RuntimeError("Host NVIDIA driver version is unavailable; refusing to run.")
    free, total = torch.cuda.mem_get_info(device)
    try:
        nvcc_output = subprocess.run(["nvcc", "--version"], check=True, capture_output=True, text=True, timeout=10).stdout
        nvcc_version = next((line.strip() for line in nvcc_output.splitlines() if "release " in line), None)
    except (OSError, subprocess.SubprocessError):
        nvcc_version = None
    return {
        "device": props.name,
        "device_index": device_index,
        "compute_capability": f"{props.major}.{props.minor}",
        "host_nvidia_smi": driver,
        "nvidia_smi_executable": shutil.which("nvidia-smi"),
        "nvcc_version": nvcc_version,
        "pytorch": str(torch.__version__),
        "pytorch_cuda_build": torch.version.cuda,
        "python": sys.version,
        "platform": platform.platform(),
        "vram_free_mib": round(free / MIB, 2),
        "vram_total_mib": round(total / MIB, 2),
        **_ram_info(),
    }


def load_training_checkpoint(path):
    # Older PhaseBrain checkpoints serialized torch.__version__ as TorchVersion.
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        return torch.load(path, map_location="cpu", weights_only=True)


def _read_jsonl(path_or_rows: str | Path | list[dict[str, str]]) -> tuple[list[tuple[str, str]], dict[str, Any]]:
    if isinstance(path_or_rows, list):
        rows = path_or_rows
        label = "caller-provided rows"
        raw = json.dumps(rows, ensure_ascii=False, sort_keys=True).encode("utf-8")
    else:
        path = Path(path_or_rows).expanduser().resolve(strict=True)
        raw = path.read_bytes()
        label = str(path)
        rows = [json.loads(line) for line in raw.decode("utf-8").split("\n") if line.strip()]
    examples: list[tuple[str, str]] = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or not isinstance(row.get("prompt"), str) or not isinstance(row.get("answer"), str):
            raise ValueError(f"JSONL row {index + 1} must have string prompt and answer fields.")
        if not row["prompt"].strip() or not row["answer"].strip():
            raise ValueError(f"JSONL row {index + 1} has an empty prompt or answer.")
        examples.append((row["prompt"], row["answer"]))
    if not examples:
        raise ValueError("Corpus contains no prompt/answer examples.")
    return examples, {"source": label, "sha256": hashlib.sha256(raw).hexdigest(), "examples": len(examples)}


def _batch(examples: list[tuple[str, str]], seq_len: int, device: torch.device, rng: random.Random):
    encoded = [encode(prompt, answer, seq_len) for prompt, answer in examples]
    selected = [encoded[rng.randrange(len(encoded))] for _ in range(16)]
    length = max(len(tokens) for tokens, _ in selected)
    x = torch.full((len(selected), length), 0, dtype=torch.long)
    labels = torch.full((len(selected), length), -100, dtype=torch.long)
    for row_index, (tokens, targets) in enumerate(selected):
        x[row_index, :len(tokens)] = torch.tensor(tokens, dtype=torch.long)
        labels[row_index, :len(targets)] = torch.tensor(targets, dtype=torch.long)
    return x.to(device), labels.to(device)


def _atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def run_baseline(
    corpus: str | Path | list[dict[str, str]],
    output_dir: str | Path,
    *,
    resume_from: str | Path | None = None,
    steps: int = PILOT_STEPS,
    warmup_steps: int = 12,
    profile: bool = False,
    profile_steps: int = 8,
    seed: int = 41,
    device_index: int = 0,
    deadline_monotonic: float | None = None,
) -> dict[str, Any]:
    """Run 512 measured optimizer updates after synchronized kernel warmup.

    The checkpoint is `baseline_checkpoint.pt`, with keys `model`, `optimizer`,
    `step`, `signature`, and metadata. Validator adapters can load `model` and
    reconstruct the model from `architecture`.
    """
    if steps != PILOT_STEPS:
        raise ValueError("The pilot protocol measures exactly 512 updates.")
    if warmup_steps < 1 or (profile and not 1 <= profile_steps <= steps):
        raise ValueError("Invalid warmup_steps/profile_steps.")
    runtime = preflight(device_index)
    device = torch.device(f"cuda:{device_index}")
    examples, corpus_meta = _read_jsonl(corpus)
    # Encode once: each iteration then samples true corpus examples without
    # repeatedly paying CPU tokenization costs inside the training loop.
    encoded = [encode(prompt, answer, BASELINE_JOB["seq_len"]) for prompt, answer in examples]
    signature_payload = {"architecture": BASELINE_JOB, "training_seed": seed,
                         "corpus_sha256": corpus_meta["sha256"], "tokenizer": "prefix-suffix-utf8-bytes-v1"}
    signature = hashlib.sha256(json.dumps(signature_payload, sort_keys=True).encode()).hexdigest()
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    sampler = random.Random(seed)
    model = Model(VOCAB_SIZE, BASELINE_JOB["width"], BASELINE_JOB["depth"], BASELINE_JOB["recipe"], BASELINE_JOB["max_seq"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.05)
    scaler = torch.amp.GradScaler("cuda", init_scale=128.0)
    initial_step = 0
    resume_optimizer = None
    resume_scaler = None
    resume_sampler_state = None
    resume_cpu_rng = None
    resume_cuda_rng = None
    if resume_from is not None:
        saved = load_training_checkpoint(Path(resume_from))
        if saved.get("signature") != signature:
            raise ValueError("Resume checkpoint does not match baseline architecture/corpus.")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        resume_optimizer = copy.deepcopy(optimizer.state_dict())
        if "scaler" in saved:
            scaler.load_state_dict(saved["scaler"])
            resume_scaler = copy.deepcopy(scaler.state_dict())
        initial_step = int(saved["step"])
        resume_sampler_state = saved.get("sampler_state")
        resume_cpu_rng = saved.get("cpu_rng")
        resume_cuda_rng = saved.get("cuda_rng")

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output / "baseline_checkpoint.pt"
    if initial_step >= steps:
        existing_record = output / "run_record.json"
        if not existing_record.is_file() and resume_from is not None:
            existing_record = Path(resume_from).resolve().parent / "run_record.json"
        if existing_record.is_file():
            result = json.loads(existing_record.read_text(encoding="utf-8"))
            result.update(status="ok", step=initial_step, already_complete=True)
            return result
        return {"status": "ok", "already_complete": True, "checkpoint": str(Path(resume_from).resolve()),
                "step": initial_step, "signature": signature, "architecture": BASELINE_JOB}

    pristine = {key: value.detach().clone() for key, value in model.state_dict().items()}

    def next_batch():
        selected = [encoded[sampler.randrange(len(encoded))] for _ in range(16)]
        length = max(len(tokens) for tokens, _ in selected)
        x = torch.full((len(selected), length), 0, dtype=torch.long)
        labels = torch.full((len(selected), length), -100, dtype=torch.long)
        for i, (tokens, targets) in enumerate(selected):
            x[i, :len(tokens)] = torch.tensor(tokens, dtype=torch.long)
            labels[i, :len(targets)] = torch.tensor(targets, dtype=torch.long)
        counts = (sum(len(tokens) for tokens, _ in selected), int((labels != -100).sum()))
        return x.to(device), labels.to(device), counts

    for _ in range(warmup_steps):
        x, labels, _ = next_batch()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            logits = model(x)
            loss = cross_entropy(logits.float().flatten(0, 1), labels.flatten())
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
    torch.cuda.synchronize(device)
    model.load_state_dict(pristine)
    del pristine
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.05)
    if resume_optimizer is not None:
        optimizer.load_state_dict(resume_optimizer)
    scaler = torch.amp.GradScaler("cuda", init_scale=128.0)
    if resume_scaler is not None:
        scaler.load_state_dict(resume_scaler)
    torch.cuda.reset_peak_memory_stats(device)

    if resume_sampler_state is not None:
        sampler.setstate(resume_sampler_state)
    if resume_cpu_rng is not None:
        torch.set_rng_state(resume_cpu_rng)
    if resume_cuda_rng is not None:
        torch.cuda.set_rng_state(resume_cuda_rng, device)

    def checkpoint(cumulative_step: int) -> None:
        _atomic_torch_save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                            "step": cumulative_step, "scaler": scaler.state_dict(),
                            "sampler_state": sampler.getstate(), "cpu_rng": torch.get_rng_state(),
                            "cuda_rng": torch.cuda.get_rng_state(device), "signature": signature,
                            "architecture": BASELINE_JOB, "runtime": runtime, "corpus": corpus_meta},
                           checkpoint_path)
    profiler = None
    if profile:
        profiler = torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            record_shapes=True, profile_memory=True,
        )
        profiler.__enter__()
    phase = {"batch": 0.0, "forward_loss": 0.0, "backward": 0.0, "optimizer": 0.0}
    losses: list[float] = []
    t0 = time.perf_counter()
    profiler_done = None
    consecutive_overflows = 0
    successful_steps = 0
    input_tokens = supervised_tokens = 0
    while initial_step + successful_steps < steps:
        if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
            break
        clock = time.perf_counter()
        x, labels, counts = next_batch()
        torch.cuda.synchronize(device)
        phase["batch"] += time.perf_counter() - clock
        optimizer.zero_grad(set_to_none=True)
        clock = time.perf_counter()
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            logits = model(x)
            loss = cross_entropy(logits.float().flatten(0, 1), labels.flatten())
        torch.cuda.synchronize(device)
        loss_value = float(loss.detach().item())
        if not math.isfinite(loss_value):
            raise RuntimeError("Nonfinite training loss invalidates the baseline.")
        phase["forward_loss"] += time.perf_counter() - clock
        clock = time.perf_counter()
        previous_scale = scaler.get_scale()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        torch.cuda.synchronize(device)
        phase["backward"] += time.perf_counter() - clock
        clock = time.perf_counter()
        scaler.step(optimizer)
        scaler.update()
        torch.cuda.synchronize(device)
        phase["optimizer"] += time.perf_counter() - clock
        if scaler.get_scale() < previous_scale:
            consecutive_overflows += 1
            if consecutive_overflows >= 16:
                raise RuntimeError("16 consecutive FP16 overflow skips; baseline is invalid.")
            continue
        else:
            consecutive_overflows = 0
        successful_steps += 1
        input_tokens += counts[0]
        supervised_tokens += counts[1]
        losses.append(loss_value)
        if profiler is not None and successful_steps >= profile_steps:
            profiler.__exit__(None, None, None)
            profiler_done = profiler
            profiler = None
        if successful_steps % 32 == 0:
            checkpoint(initial_step + successful_steps)
    if profiler is not None:
        profiler.__exit__(None, None, None)
        profiler_done = profiler
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0
    actual_steps = successful_steps
    if actual_steps == 0:
        checkpoint(initial_step)
        raise TimeoutError("Deadline reached before the first measured update.")
    trace = None
    if profile:
        trace = output / "cuda_trace.json"
        assert profiler_done is not None
        profiler_done.export_chrome_trace(str(trace))
    free, total = torch.cuda.mem_get_info(device)
    result: dict[str, Any] = {
        "status": "ok" if initial_step + actual_steps == steps else "partial",
        "step": initial_step + actual_steps, "baseline": "gru_control", "signature": signature,
        "architecture": BASELINE_JOB,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "protocol": {"measured_steps": actual_steps, "target_steps": steps, "warmup_steps": warmup_steps, "batch_size": 16,
                     "autocast": "float16", "optimizer": "AdamW", "learning_rate": 3e-4},
        "corpus": corpus_meta, "runtime": runtime,
        "memory": {"vram_free_after_mib": round(free / MIB, 2), "vram_total_mib": round(total / MIB, 2),
                   "peak_allocated_mib": round(torch.cuda.max_memory_allocated(device) / MIB, 2),
                   "peak_reserved_mib": round(torch.cuda.max_memory_reserved(device) / MIB, 2)},
        "timing": {"elapsed_seconds": elapsed, "steps_per_second": actual_steps / elapsed,
                   "input_tokens": input_tokens, "supervised_tokens": supervised_tokens,
                   "input_tokens_per_step": input_tokens / actual_steps,
                   "input_tokens_per_second": input_tokens / elapsed,
                   "supervised_tokens_per_second": supervised_tokens / elapsed,
                   "phase_seconds_total": phase, "phase_seconds_per_step": {key: value / actual_steps for key, value in phase.items()}},
        "loss": {"first": losses[0], "last": losses[-1], "mean": sum(losses) / actual_steps},
        "profile_trace": str(trace.resolve()) if trace else None,
    }
    checkpoint(initial_step + actual_steps)
    result["checkpoint"] = str(checkpoint_path.resolve())
    record_path = output / "run_record.json"
    temporary = record_path.with_name(record_path.name + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(record_path)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", required=True, help="JSONL with prompt and answer strings")
    parser.add_argument("--output", required=True)
    parser.add_argument("--resume")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--profile-steps", type=int, default=8)
    parser.add_argument("--warmup-steps", type=int, default=12)
    parser.add_argument("--device-index", type=int, default=0)
    args = parser.parse_args()
    print(json.dumps(run_baseline(args.corpus, args.output, resume_from=args.resume,
                                  profile=args.profile, profile_steps=args.profile_steps,
                                  warmup_steps=args.warmup_steps, device_index=args.device_index),
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
