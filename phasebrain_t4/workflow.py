"""Colab entry points for the T4 pilot and immutable campaign stages."""

import csv
import hashlib
import importlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import zipfile


BUDGET_SECONDS = 5 * 3600
DATASET_REVISION = "740312add88f781978c0658806c59bc2815b9866"


def publish_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def verify_commit(value):
    if not re.fullmatch(r"[0-9a-f]{40}", value):
        raise ValueError("Use o SHA Git completo de 40 caracteres.")
    return value


def checkout(repo, commit, destination):
    if not re.fullmatch(r"https://github\.com/[\w.-]+/[\w.-]+(?:\.git)?", repo):
        raise ValueError("Informe uma URL pública de repositório GitHub.")
    verify_commit(commit)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    git = ["git", "-C", str(destination)]
    if not (destination / ".git").is_dir():
        subprocess.run(git + ["init", "-q"], check=True)
    subprocess.run(git + ["fetch", "--depth=1", "--no-tags", repo, commit], check=True)
    subprocess.run(git + ["checkout", "--detach", "FETCH_HEAD"], check=True)
    actual = subprocess.check_output(git + ["rev-parse", "HEAD"], text=True).strip()
    if actual != commit:
        raise RuntimeError("O checkout não corresponde ao SHA publicado.")
    return destination


def corpus(path):
    """Download the pinned public training split to the GPU host."""
    path = Path(path)
    source = path.with_suffix(".provenance.json")
    if path.is_file() and source.is_file():
        record = json.loads(source.read_text())
        if record["sha256"] == file_sha(path) and record["revision"] == DATASET_REVISION:
            return record
    if importlib.util.find_spec("datasets") is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "datasets==3.6.0"], check=True)
    from datasets import load_dataset

    data = load_dataset("openai/gsm8k", "main", revision=DATASET_REVISION, split="train",
                        streaming=True, token=False)
    temporary = path.with_suffix(".jsonl.tmp")
    count = 0
    with temporary.open("w", encoding="utf-8") as handle:
        for row in data:
            handle.write(json.dumps({"prompt": row["question"], "answer": row["answer"]},
                                    ensure_ascii=False) + "\n")
            count += 1
    if count != 7473:
        raise RuntimeError(f"Esperava 7473 registros da revisão fixada, recebi {count}.")
    os.replace(temporary, path)
    record = {"repo": "openai/gsm8k", "config": "main", "split": "train",
              "revision": DATASET_REVISION, "rows": count, "sha256": file_sha(path)}
    publish_json(source, record)
    return record


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def export_stage(stage, folder):
    """Validate member CRCs and the Drive copy before exposing a download."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    filename = f"etapa_{stage:04d}.zip"
    temporary = folder / (filename + ".tmp")
    output = folder / filename
    index = []
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
        for path in sorted(folder.rglob("*")):
            if (not path.is_file() or path.name.endswith((".tmp", ".zip", ".lock"))
                    or path.name == "zip_receipt.json"):
                continue
            member = path.relative_to(folder).as_posix()
            archive.write(path, member)
            index.append({"path": member, "bytes": path.stat().st_size, "sha256": file_sha(path)})
        archive.writestr("index.json", json.dumps(index, indent=2))
    with zipfile.ZipFile(temporary) as archive:
        bad_member = archive.testzip()
        if bad_member:
            raise RuntimeError(f"Falha de CRC ao ler o ZIP no Drive: {bad_member}")
    os.replace(temporary, output)
    receipt = {"file": filename, "sha256": file_sha(output), "bytes": output.stat().st_size}
    publish_json(folder / "zip_receipt.json", receipt)
    return output


def download_in_colab(path):
    from google.colab import files
    from IPython.display import display
    import ipywidgets as widgets

    path = Path(path)
    button = widgets.Button(description="Baixar ZIP salvo")
    button.on_click(lambda _: files.download(str(path)))
    display(button)
    print(f"Cópia persistente: {path}")
    started = time.perf_counter()
    try:
        files.download(str(path))
        return {"initiated": True, "seconds": time.perf_counter() - started}
    except Exception as error:
        print(f"Disparo indisponível: {type(error).__name__}. A cópia está no Drive.")
        return {"initiated": False, "seconds": time.perf_counter() - started, "error": type(error).__name__}


def run_pilot(drive, *, budget=BUDGET_SECONDS, setup_seconds=0.0):
    from phasebrain_t4.pilot import preflight, run_baseline
    from phasebrain_t4.make_cases import make_contexts, make_questions

    started = time.monotonic()
    folder = Path(drive) / "etapa_0000"
    folder.mkdir(parents=True, exist_ok=True)
    telemetry = {"setup_seconds": setup_seconds, "budget_seconds": budget, "status": "partial",
                 "scope": "official_t4_gru_baseline",
                 "driver_track": "official", "cuda_cpp": "awaiting_optimizer_profile"}
    try:
        telemetry["runtime"] = preflight()
        data_started = time.monotonic()
        data = Path(drive) / "gsm8k-train.jsonl"
        telemetry["corpus"] = corpus(data)
        telemetry["dataset_seconds"] = time.monotonic() - data_started
        baseline = folder / "baseline"
        training_started = time.monotonic()
        checkpoint = baseline / "baseline_checkpoint.pt"
        training = run_baseline(data, baseline, resume_from=checkpoint if checkpoint.exists() else None,
                                steps=512, profile=True,
                                deadline_monotonic=started + budget - setup_seconds - 900)
        telemetry["train_and_profile_seconds"] = time.monotonic() - training_started
        telemetry["training"] = training
        if training.get("status") != "ok":
            return finish_pilot(folder, telemetry, started)
        if training.get("profile_trace"):
            from phasebrain_t4.profile_report import kernels

            publish_json(folder / "cuda_kernels.json", kernels(training["profile_trace"]))
        probe_started = time.monotonic()
        publish_json(folder / "probes.json", baseline_probes(checkpoint))
        telemetry["probe_seconds"] = time.monotonic() - probe_started
        questions = folder / "questions.jsonl"
        frozen = make_questions(20261202)
        with questions.open("w", encoding="utf-8") as handle:
            for question in frozen:
                handle.write(json.dumps(question, ensure_ascii=False) + "\n")
        publish_json(folder / "finalist_contexts.json", make_contexts(20261202))
        evaluation = folder / "evaluation"
        job = {"arch": {"recipe": "gru", "width": 320, "depth": 3, "max_seq": 1024}}
        command = [
            sys.executable, "-B", "-u", str(Path(__file__).with_name("validate.py")),
            "--checkpoint", str(checkpoint), "--job", json.dumps(job), "--questions", str(questions),
            "--output", str(evaluation), "--device", "cuda", "--fp16", "--activation-mode", "full",
            "--max-new-tokens", "32", "--disk-reserve-mib", "8192", "--resume",
        ]
        remaining = budget - setup_seconds - (time.monotonic() - started) - 900
        if remaining <= 0:
            return finish_pilot(folder, telemetry, started)
        evaluation_started = time.monotonic()
        with (folder / "evaluation.log").open("a", encoding="utf-8") as handle:
            result = subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT, timeout=remaining)
        telemetry["evaluation_seconds"] = time.monotonic() - evaluation_started
        summary_path = evaluation / "summary.json"
        if not result.returncode and summary_path.is_file():
            summary = json.loads(summary_path.read_text())
            telemetry["evaluation"] = summary
            if summary.get("status") == "ok" and summary.get("scored") == 1000:
                telemetry["status"] = "ok"
        records = evaluation / "records.jsonl"
        if records.is_file():
            csv_export([json.loads(row) for row in records.read_text(encoding="utf-8").split("\n")], folder / "answers.csv")
    except (Exception, KeyboardInterrupt) as error:
        telemetry["error_type"] = type(error).__name__
        print(f"Etapa parcial: {type(error).__name__}: {error}")
    return finish_pilot(folder, telemetry, started)


def baseline_probes(checkpoint):
    import torch
    from phasebrain_t4.pb_arch_models import Model
    from phasebrain_t4.pb_arch_train import VOCAB_SIZE
    from phasebrain_t4.pilot import BASELINE_JOB, load_training_checkpoint

    spec = BASELINE_JOB
    model = Model(VOCAB_SIZE, spec["width"], spec["depth"], spec["recipe"], spec["max_seq"])
    saved = load_training_checkpoint(checkpoint)
    if saved["step"] != 512:
        raise ValueError("As sondas exigem o checkpoint final de 512 passos.")
    model.load_state_dict(saved["model"])
    model.cuda().eval()
    ids = torch.arange(48, device="cuda").view(1, -1) + 4
    changed = ids.clone()
    changed[:, 32:] += 31
    with torch.inference_mode():
        logits = model(ids)
        alternative = model(changed)
        prefix = (logits[:, :32] - alternative[:, :32]).abs().max().item()
        changed_prefix = ids.clone()
        changed_prefix[:, 9] += 17
        effect = (logits[:, 31] - model(changed_prefix)[:, 31]).abs().max().item()
    if not math.isfinite(prefix) or not math.isfinite(effect) or prefix > 1e-5:
        raise RuntimeError("A sonda causal do checkpoint falhou.")
    return {"checkpoint_step": saved["step"], "prefix_max_abs_delta": prefix,
            "past_perturbation_logit_max_abs_delta": effect,
            "scope": "causality and sensitivity on fixed diagnostic inputs"}


def finish_pilot(folder, receipt, started):
    receipt["seconds_before_zip"] = time.monotonic() - started
    publish_json(folder / "execution_receipt.json", receipt)
    flat = {key: value for key, value in receipt.items() if not isinstance(value, (dict, list))}
    csv_export([flat], folder / "metrics.csv")
    zip_started = time.monotonic()
    path = export_stage(0, folder)
    receipt["zip_and_drive_verification_seconds"] = time.monotonic() - zip_started
    receipt["download"] = download_in_colab(path)
    receipt["end_to_end_seconds"] = receipt["setup_seconds"] + time.monotonic() - started
    publish_json(folder / "pilot_timing.json", receipt)
    return receipt


def csv_export(records, file):
    keys = sorted({key for row in records for key in row})
    with file.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(records)


def stage_manifest(path):
    document = json.loads(Path(path).read_text())
    verify_commit(document["source_commit"])
    if type(document["number"]) is not int or document["number"] < 1:
        raise ValueError("Etapas publicadas têm número inteiro positivo.")
    if not document["jobs"] or len({job["id"] for job in document["jobs"]}) != len(document["jobs"]):
        raise ValueError("O manifesto precisa de jobs com IDs únicos.")
    for job in document["jobs"]:
        if not re.fullmatch(r"[a-z][a-z0-9_]*", job["id"]):
            raise ValueError("ID de arquitetura inválido.")
        cost = float(job["measured_upper_seconds"])
        if not math.isfinite(cost) or cost <= 0 or not str(job["measurement_receipt"]).strip():
            raise ValueError("Cada job exige custo de ponta a ponta medido e recibo de origem.")
    return document


def run_stage(manifest, checkout_dir, drive, budget=BUDGET_SECONDS):
    from phasebrain_t4.pilot import preflight

    started = time.monotonic()
    manifest = stage_manifest(manifest)
    expected = manifest["source_commit"]
    actual = subprocess.check_output(["git", "-C", str(checkout_dir), "rev-parse", "HEAD"], text=True).strip()
    if actual != expected:
        raise RuntimeError("O manifesto selecionado exige outro commit.")
    preflight()
    stage = manifest["number"]
    folder = Path(drive) / f"etapa_{stage:04d}"
    folder.mkdir(parents=True, exist_ok=True)
    manifest_path = folder / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise RuntimeError("Esta pasta do Drive pertence a outro manifesto.")
    publish_json(manifest_path, manifest)
    overhead = float(manifest["measured_finalize_upper_seconds"])
    if not 0 < overhead < budget:
        raise ValueError("É necessário um custo medido para salvamento e empacotamento.")
    deadline = started + budget - overhead
    jobs = manifest["jobs"]
    failures = []
    for job in jobs:
        output = folder / job["id"]
        proof = output / "complete.json"
        if proof.exists():
            continue
        if float(job["measured_upper_seconds"]) > deadline - time.monotonic():
            continue
        output.mkdir(exist_ok=True)
        try:
            module = importlib.import_module(f"phasebrain_t4.architectures.{job['id']}")
            result = module.run(job=job, output=output, deadline=deadline)
            if (result.get("status") == "ok" and result.get("questions_total") == 1000
                    and all(result.get(field) is True for field in
                            ("evaluation_complete", "probes_complete", "trace_complete"))):
                publish_json(proof, {"id": job["id"], **result})
        except (Exception, KeyboardInterrupt) as error:
            failures.append({"id": job["id"], "error_type": type(error).__name__})
            if isinstance(error, KeyboardInterrupt):
                break
    completed = [json.loads((folder / job["id"] / "complete.json").read_text())
                 for job in jobs if (folder / job["id"] / "complete.json").exists()]
    pending = [job["id"] for job in jobs if not (folder / job["id"] / "complete.json").exists()]
    publish_json(folder / "execution_receipt.json", {"status": "partial" if pending else "ok",
                 "pending": pending, "completed": len(completed), "failures": failures,
                 "seconds_before_zip": time.monotonic() - started})
    csv_export(completed, folder / "metrics.csv")
    return export_stage(stage, folder)
