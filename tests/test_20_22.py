import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from phasebrain_t4.architectures import mcl20, fiador21, ratio22

class Mechanisms(unittest.TestCase):
    def test_mcl_settlement_intervention_and_snapshot(self):
        ledger = mcl20.Ledger()
        # Prospective balance is -2 + 1 = -1; score alone cannot emit.
        self.assertEqual(ledger.transact('a', 2, 1, .9, .8, 2, 0, lambda *x: x[:2]), 'abstain')
        self.assertEqual(ledger.entries, [])
        self.assertEqual(ledger.transact('a', 2, 1, .9, .8, 2, 1, lambda c,s,b:(c+1,s)), 'defer')
        self.assertEqual(ledger.entries, [])
        self.assertEqual(ledger.transact('a', 2, 1, .9, .8, 0, 1, lambda c,s,b:(c+1,s)), 'emit')
        self.assertEqual(ledger.balance(), 0)
        self.assertEqual(mcl20.Ledger(ledger.snapshot()).snapshot(), ledger.snapshot())
        self.assertEqual(ledger.transact('b', 1, 2, .2, .8, 1, 0, lambda *x: x[:2]), 'abstain')

    def test_fiador_cascade_and_claim_tuples(self):
        court = fiador21.Court(10)
        a = court.propose(fiador21.Claim('A', 'evidence A', 's', 9, 'prove', 2))
        court.accept(a, 1, 's')
        b = court.propose(fiador21.Claim('B', 'evidence B', 's', 9, 'prove', 3, (a,)))
        court.accept(b, 1, 's')
        self.assertEqual([r[1] for r in court.render(1, 's')], ['A', 'B'])
        court.revoke(a, 'contradicted')
        self.assertEqual(court.render(1, 's'), [])
        self.assertEqual(court.credit, 5)
        self.assertEqual(court.events[-1]['previous'], court.events[-2]['hash'])

    def test_ratio_reopen_continuity_and_caution(self):
        ledger = ratio22.Ledger()
        a = ledger.mint(ratio22.Entry('A', 's', .6, .9, 'not A', 'source'))
        self.assertEqual(ledger.render()[0]['kind'], 'obligation')
        ledger.transition(a, 'settled')
        self.assertEqual(ledger.render(.5)[0]['kind'], 'assertion')
        self.assertEqual(ledger.render(.8)[0]['kind'], 'obligation')
        ledger.transition(a, 'retired')
        restored = ratio22.Ledger(json.loads(ledger.snapshot()))
        restored.transition(a, 'conflict')
        self.assertEqual(restored.render()[0]['kind'], 'obligation')
        restored.transition(a, 'open')
        self.assertEqual(restored.entries[a].status, 'open')

    def test_queue_never_marks_microreferences_complete(self):
        for module in (mcl20, fiador21, ratio22):
            result = module.run({}, '.', 0)
            self.assertEqual(result['status'], 'partial')
            self.assertFalse(result['evaluation_complete'])

if __name__ == '__main__':
    unittest.main()
