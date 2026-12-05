"""PhaseBrain architecture entrypoint: caucao."""
from .commitment_models import run_model

def run(job, output, deadline):
    return run_model("caucao", job, output, deadline)
