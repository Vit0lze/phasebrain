"""PhaseBrain architecture entrypoint: cce."""
from .commitment_models import run_model

def run(job, output, deadline):
    return run_model("cce", job, output, deadline)
