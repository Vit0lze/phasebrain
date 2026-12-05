"""Train evidence models through the same run(job, output, deadline) contract."""
from dataclasses import asdict
import gzip
import hashlib
import inspect
import json
import os
from pathlib import Path
import time
import zipfile

import numpy as np
import torch
from torch.nn import functional as F

from phasebrain_t4.campaign_data import VERSION, VOCAB_SIZE, case, decode, encode, fingerprint, frozen_evaluation
from phasebrain_t4.workflow import publish_json


def _atomic_torch(path, state):
    temp = path.with_suffix(".tmp")
    torch.save(state, temp)
    os.replace(temp, path)


def _inputs(examples, seq, device):
    return tuple(torch.tensor([encode(getattr(row, key), seq) for row in examples], device=device)
                 for key in ("question", "claim", "evidence"))


def _args(job):
    return {
        "vocab_size": VOCAB_SIZE,
        "width": int(job.get("width", 96)),
        "depth": int(job.get("depth", 4)),
        "max_seq": int(job.get("max_seq", 128)),
    }


def _identity(model_class, job):
    hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
              for path in (Path(__file__), Path(inspect.getfile(model_class)))}
    encoded = json.dumps({"module": model_class.__module__, "code": hashes, "data": VERSION, "job": job},
                         sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def train(model_class, job, output, deadline):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (7, 5) or "T4" not in torch.cuda.get_device_name(0):
        raise RuntimeError("NVIDIA T4 SM75 requerida")
    start = time.monotonic()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    identity = _identity(model_class, job)
    count = int(job.get("steps", 512))
    batch_size = int(job.get("batch_size", 8))
    seed = int(job.get("seed", 41))
    params = _args(job)
    if count < 1 or batch_size < 1 or params["max_seq"] < 96:
        raise ValueError("invalid pilot configuration")
    device = torch.device("cuda", 0)
    torch.manual_seed(seed)
    model = model_class(**params).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(job.get("lr", 3e-4)))
    scaler = torch.amp.GradScaler("cuda", init_scale=128)
    latest = output / "latest.pt"
    step = cursor = 0
    if latest.exists():
        saved = torch.load(latest, weights_only=True, map_location="cpu")
        if saved["identity"] != identity:
            raise ValueError("checkpoint incompatível com a configuração ou código")
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        torch.set_rng_state(saved["cpu_rng"])
        torch.cuda.set_rng_state(saved["cuda_rng"])
        step, cursor = saved["step"], saved["cursor"]

    def checkpoint():
        _atomic_torch(latest, {"identity": identity, "job": job, "params": params, "step": step,
                              "cursor": cursor, "model": model.state_dict(), "optimizer": opt.state_dict(),
                              "scaler": scaler.state_dict(), "cpu_rng": torch.get_rng_state(),
                              "cuda_rng": torch.cuda.get_rng_state()})

    model.train()
    losses = []
    try:
        while step < count and time.monotonic() < deadline - 2:
            rows = [case("train", seed * 100000 + cursor + i) for i in range(batch_size)]
            inputs = _inputs(rows, params["max_seq"], device)
            targets = torch.tensor([encode(row.answer, params["max_seq"]) for row in rows], device=device)
            labels = torch.tensor([row.label for row in rows], device=device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                out = model(*inputs)
                loss = F.cross_entropy(out["logits"].transpose(1, 2).float(), targets, ignore_index=0)
                loss = loss + F.cross_entropy(out["decision"].float(), labels)
                if "aux" in out:
                    loss = loss + 0.1 * out["aux"].float().mean()
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at step {step}")
            scale = scaler.get_scale()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() < scale:
                continue
            cursor += batch_size
            step += 1
            losses.append(float(loss.detach()))
            if step % 32 == 0:
                checkpoint()
                print(f"  {job['id']}: {step}/{count}", flush=True)
    finally:
        if step and losses:
            checkpoint()
    result = {"status": "partial", "pilot_complete": step == count, "step": step, "target_steps": count,
              "model_parameters": sum(p.numel() for p in model.parameters()),
              "seconds_elapsed": time.monotonic() - start, "loss_first": losses[0] if losses else None,
              "loss_last": losses[-1] if losses else None, "data": VERSION, "evaluation_complete": False}
    publish_json(output / "pilot_metrics.json", result)
    return result


def evaluate(model_class, job, output, deadline, *, batch_size=16):
    """Score held-out synthetic evidence and retain logits/ablation in resumable shards."""
    output = Path(output)
    target = output / "eval_evidence"
    target.mkdir(parents=True, exist_ok=True)
    saved = torch.load(output / "latest.pt", weights_only=True, map_location="cpu")
    identity = _identity(model_class, job)
    if saved["identity"] != identity:
        raise ValueError("checkpoint incompatível")
    cases = frozen_evaluation()
    if saved["step"] != int(job.get("steps", 512)):
        raise ValueError("treino parcial")
    device = torch.device("cuda", 0)
    model = model_class(**saved["params"]).to(device)
    model.load_state_dict(saved["model"])
    model.eval()
    manifest = {"checkpoint": identity, "data_sha256": fingerprint(cases), "batch_size": batch_size,
                "trace_scope": "model-declared tensor states at the forward boundary"}
    manifest_path = target / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError("incompatible evaluation manifest")
    publish_json(manifest_path, manifest)
    all_rows = []
    for offset in range(0, len(cases), batch_size):
        rows = cases[offset:offset + batch_size]
        shard = target / f"{offset:04d}.zip"
        if not shard.exists():
            if time.monotonic() >= deadline - 10:
                break
            inputs = _inputs(rows, saved["params"]["max_seq"], device)
            with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16):
                result = model(*inputs)
                ablated = model(*inputs, ablate=True)
            decision = result["decision"].float()
            logits = result["logits"].float()
            if not torch.isfinite(decision).all() or not torch.isfinite(logits).all():
                raise RuntimeError(f"non-finite eval shard {offset}")
            predicted = decision.argmax(-1).tolist()
            control = ablated["decision"].argmax(-1).tolist()
            outputs = logits.argmax(-1).tolist()
            records = [{**asdict(row), "index": offset + i, "prediction": predicted[i],
                        "ablated_prediction": control[i], "emitted_text": decode(outputs[i])}
                       for i, row in enumerate(rows)]
            arrays = {"logits": logits.half().cpu().numpy(),
                      "decision": decision.half().cpu().numpy(),
                      "ablated_decision": ablated["decision"].float().half().cpu().numpy()}
            for name, tensor in result.get("trace", {}).items():
                if not torch.is_tensor(tensor):
                    raise ValueError(f"non-tensor trace {name}")
                arrays[f"trace_{name}"] = tensor.detach().float().cpu().numpy()
            import io
            buffer = io.BytesIO()
            np.savez_compressed(buffer, **arrays)
            temporary = shard.with_suffix(".tmp")
            with zipfile.ZipFile(temporary, "w") as archive:
                archive.writestr("results.json", json.dumps(records, ensure_ascii=False), compress_type=zipfile.ZIP_DEFLATED)
                archive.writestr("tensors.npz", buffer.getbuffer())
            os.replace(temporary, shard)
        with zipfile.ZipFile(shard) as archive:
            all_rows.extend(json.loads(archive.read("results.json")))
    n = len(all_rows)
    if [row["index"] for row in all_rows] != list(range(n)):
        raise ValueError("evaluation shards missing or misordered")
    summary = {"status": "partial", "questions_total": n, "evaluation_complete": n == 1000,
               "probes_complete": n == 1000, "trace_complete": False, "data_sha256": manifest["data_sha256"],
               "trace_scope": manifest["trace_scope"],
               "decision_accuracy": sum(r["label"] == r["prediction"] for r in all_rows) / n if n else None,
               "ablated_accuracy": sum(r["label"] == r["ablated_prediction"] for r in all_rows) / n if n else None,
               "text_exact_match": sum(r["answer"] == r["emitted_text"] for r in all_rows) / n if n else None}
    publish_json(target / "summary.json", summary)
    return summary
