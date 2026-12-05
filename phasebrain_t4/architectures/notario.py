"""PhaseBrain architecture entrypoint: notario."""
from .commitment_models import run_model

def run(job, output, deadline):
    return run_model("notario", job, output, deadline)
