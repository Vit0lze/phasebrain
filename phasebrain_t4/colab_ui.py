"""Display the published, measured stages and run the selected stage in Colab."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from phasebrain_t4.workflow import BUDGET_SECONDS, checkout, download_in_colab, run_stage, stage_manifest


def stage_picker(source, repo, drive, *, budget=BUDGET_SECONDS, started=None):
    import ipywidgets as widgets
    from IPython.display import display

    started = time.monotonic() if started is None else started
    publish_dir = Path(source) / "manifests"
    published = {}
    for path in sorted(publish_dir.glob("etapa_*.json")):
        manifest = stage_manifest(path)
        if manifest["number"] in published:
            raise ValueError("O índice tem números de etapa duplicados.")
        published[manifest["number"]] = (path, manifest)
    if not published:
        print("Ainda não há etapas publicadas com custos medidos. Rode o piloto primeiro.")
        return
    first = min(published)
    slider = widgets.SelectionSlider(options=sorted(published), value=first, description="Etapa")
    jump = widgets.IntText(value=first, description="Ir para")
    run = widgets.Button(description="Rodar etapa", button_style="success")
    out = widgets.Output()

    def view(number):
        with out:
            out.clear_output(wait=True)
            if number not in published:
                print("Esse número ainda não foi publicado.")
                return
            _, manifest = published[number]
            folder = Path(drive) / f"etapa_{number:04d}"
            remaining = max(0.0, budget - (time.monotonic() - started)
                            - float(manifest["measured_finalize_upper_seconds"]))
            fit, complete, pending = [], [], []
            for job in manifest["jobs"]:
                if (folder / job["id"] / "complete.json").exists():
                    complete.append(job["id"])
                    continue
                pending.append(job["id"])
                cost = float(job["measured_upper_seconds"])
                if cost <= remaining:
                    fit.append(job["id"])
                    remaining -= cost
            print("Commit:", manifest["source_commit"])
            print("Concluídos:", complete)
            print("Pendentes:", pending)
            print("Cabem agora conforme as medições:", fit)
            path = folder / f"etapa_{number:04d}.zip"
            if path.is_file() and (folder / "zip_receipt.json").is_file():
                from google.colab import files
                retry = widgets.Button(description="Baixar ZIP salvo")
                retry.on_click(lambda _: files.download(str(path)))
                display(retry)

    slider.observe(lambda change: setattr(jump, "value", change["new"]), names="value")

    def changed(change):
        if change["new"] in published and slider.value != change["new"]:
            slider.value = change["new"]
        view(change["new"])

    jump.observe(changed, names="value")

    def execute(_):
        number = jump.value
        if number not in published:
            view(number)
            return
        run.disabled = True
        path, manifest = published[number]
        with out:
            try:
                commit = manifest["source_commit"]
                stage_source = checkout(repo, commit, Path("/content") / f"phasebrain-{commit[:12]}")
                remaining = budget - (time.monotonic() - started)
                subprocess.run(
                    [sys.executable, "-B", "-um", "phasebrain_t4.colab_ui", "--stage", str(path.resolve()),
                     "--source", str(stage_source), "--drive", str(drive), "--budget", str(remaining)],
                    cwd=stage_source,
                    check=True,
                )
                zip_path = Path(drive) / f"etapa_{number:04d}" / f"etapa_{number:04d}.zip"
                download_in_colab(zip_path)
            finally:
                run.disabled = False

    run.on_click(execute)
    display(widgets.HBox((slider, jump, run)), out)
    view(first)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--drive", type=Path, required=True)
    parser.add_argument("--budget", type=float, required=True)
    options = parser.parse_args()
    run_stage(options.stage, options.source, options.drive, options.budget)
