"""The intervention removes each pilot's own mechanism, not its input."""
import importlib
import pytest

torch = pytest.importorskip('torch')

@pytest.mark.parametrize('name,signal', [
    ('mcl20_train', 'balance'),
    ('fiador21_train', 'challenge_risk'),
    ('ratio22_train', 'probe_conflict'),
])
def test_trainable_mechanism_and_intervention(name, signal):
    torch.manual_seed(17)
    model = importlib.import_module('phasebrain_t4.architectures.' + name).Model(vocab_size=32, width=12, depth=2)
    q = torch.tensor([[1, 2, 3, 0], [3, 2, 0, 0]])
    c = torch.tensor([[4, 5, 6, 0], [6, 7, 8, 0]])
    e = torch.tensor([[9, 10, 0, 0], [11, 12, 13, 0]])
    full = model(q, c, e)
    ablated = model(q, c, e, ablate=True)
    assert full['logits'].shape == (2, 4, 32)
    assert full['decision'].shape == (2, 3)
    assert full['trace']['assertion_gate'].dtype == torch.bool
    assert not torch.allclose(full['trace'][signal], ablated['trace'][signal])
    assert not torch.allclose(full['decision'], ablated['decision'])
    loss = full['logits'].mean() + full['decision'].square().mean() + full['aux']
    loss.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
               for p in model.parameters())
