import unittest

from phasebrain_t4.architectures import sutura_reference as s
from phasebrain_t4.architectures import escrow_reference as e
from phasebrain_t4.architectures import tensegridade_reference as t
from phasebrain_t4.architectures import contraponto_reference as c


class SuturaTests(unittest.TestCase):
    def test_supplied_tension_revises_dependency_closure_only(self):
        seams = {'a': s.Seam('old'), 'b': s.Seam('dependent', ('a',)), 'c': s.Seam('unrelated')}
        revised = s.revise(seams, {'a': .9, 'b': .1, 'c': .1}, .5,
                           lambda _, seam: s.Seam(seam.value + '!', seam.depends_on))
        self.assertEqual(revised, {'a', 'b'})
        self.assertEqual([seams[x].value for x in ('a', 'b', 'c')], ['old!', 'dependent!', 'unrelated'])
        control = {'a': s.Seam('old'), 'b': s.Seam('dependent', ('a',))}
        self.assertEqual(s.revise(control, {'a': .1}, .5, lambda _, seam: s.Seam('changed')), set())
        self.assertEqual(control['a'].value, 'old')

    def test_fixed_point_and_exhaustion(self):
        self.assertEqual(s.decide([{'a': .9}, {'a': .1}], .5, 2)[0], 'continue')
        self.assertEqual(s.decide([{'a': .1}, {'a': .1}], .5, 2)[0], 'emit')
        self.assertEqual(s.decide([{'a': .9}], .5, 2, True), ('abstain', ('a',)))


class EscrowTests(unittest.TestCase):
    def test_gate_quorum_rollback_and_attribution(self):
        ledger = e.Ledger([1, 3], {1})
        self.assertFalse(ledger.transact('x', 0, False, [True, False, False], 2))
        self.assertEqual(ledger.budgets, [1, 3])
        self.assertFalse(ledger.transact('forbidden', 1, False, [True]*3, 2))
        self.assertFalse(ledger.transact('forbidden', 0, True, [True]*3, 2))
        self.assertTrue(ledger.transact('funded', 0, False, [True, True, False], 2))
        self.assertFalse(ledger.transact('unfunded', 0, False, [True]*3, 2))
        self.assertEqual(ledger.emitted, [('funded', 0)])


class TensegridadeTests(unittest.TestCase):
    def test_weighted_gate_relaxation_and_persistent_field(self):
        field = t.Field([2, 1], [True, False], [True, True])
        self.assertEqual(field.gate([.4, .3], 1), ('unknown', (0, 1), 1.1))
        field.relax(1)
        self.assertEqual(field.gate([.4, .3], 1), ('emit', (0,), .8))
        self.assertEqual(field.gate([.6, 0], 1)[0], 'unknown')
        with self.assertRaises(ValueError):
            field.relax(0)
        # Ablate the high-weight witness while keeping the input violations fixed.
        ablated = t.Field([0, 1], [True, False], [True, False])
        self.assertEqual(ablated.gate([.6, 0], 1)[0], 'emit')


class ContrapontoTests(unittest.TestCase):
    def test_metabolism_cadence_and_exhaustion(self):
        self.assertAlmostEqual(c.advance([.8, .6], .5, .4, .2), .28)
        self.assertEqual(c.decision([[.2], [.2]], .5, 3, .01, .3, 5), 'continue')
        self.assertEqual(c.decision([[.2], [.2], [.2]], .5, 3, .01, .3, 5), 'assert')
        self.assertEqual(c.decision([[.8], [.8], [.8]], .5, 3, .01, .3, 5), 'hedge')
        self.assertEqual(c.decision([[.8], [.8], [.8]], 0, 3, .01, .3, 5), 'ask')
        self.assertEqual(c.decision([[.1], [.9], [.1]], .5, 3, .01, .3, 3), 'ask')


if __name__ == '__main__':
    unittest.main()
