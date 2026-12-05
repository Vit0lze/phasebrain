"""Causal intervention checks for the 23–25 pilot mechanisms."""
import sys
from pathlib import Path
import pytest

torch = pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from phasebrain_t4.architectures import cantus23_train, hypotheca24, lastro25


def sample():
    return (torch.tensor([[1, 2, 0], [3, 4, 5]]),
            torch.tensor([[4, 5, 0], [6, 7, 8]]),
            torch.tensor([[9, 10, 0], [11, 12, 0]]))


def test_cantus_collapse_voices_changes_decision():
    torch.manual_seed(3)
    model = cantus23_train.Model(vocab_size=32, width=16, depth=2)
    x = sample()
    normal, cut = model(*x), model(*x, ablate=True)
    v = cut['trace']['voice_states_initial']
    assert torch.allclose(v[:, 0], v[:, 1]) and torch.allclose(v[:, 1], v[:, 2])
    assert not torch.allclose(normal['decision'], cut['decision'])
    assert normal['logits'].shape == (2, 3, 32)


def test_hypotheca_preregisters_before_claim_and_pledge_is_causal():
    torch.manual_seed(3)
    model = hypotheca24.Model(vocab_size=32, width=16)
    q, c, e = sample()
    normal = model(q, c, e)
    revised = model(q, c.roll(1, 0), e)
    cut = model(q, c, e, ablate=True)
    assert torch.allclose(normal['trace']['pledge'], revised['trace']['pledge'])
    assert torch.allclose(normal['trace']['pre_confidence'], revised['trace']['pre_confidence'])
    assert not torch.allclose(normal['decision'], cut['decision'])
    assert not torch.allclose(normal['logits'], cut['logits'])
    assert not model(q, c, torch.zeros_like(e))['trace']['can_assert'].any()


def test_lastro_removing_reserve_changes_solvency_and_output():
    torch.manual_seed(3)
    model = lastro25.Model(vocab_size=32, width=16)
    x = sample()
    normal, cut = model(*x), model(*x, ablate=True)
    assert torch.all(cut['trace']['reserves'][:, 0] == 0)
    assert torch.all(cut['trace']['solvency'] < normal['trace']['solvency'])
    assert not cut['trace']['can_assert'].any()
    assert not torch.allclose(normal['decision'], cut['decision'])
    assert not torch.allclose(normal['logits'], cut['logits'])
