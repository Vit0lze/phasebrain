import math
import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'phasebrain_t4' / 'architectures'))
from cantus_reference import decide, js_divergence
from hypotheca_reference import Pledge, sentence
from lastro_reference import Claim, clear, challenge


class MechanismTests(unittest.TestCase):
    def test_cantus_js_and_control(self):
        agreeing = [[1, 0], [1, 0], [1, 0]]
        divided = [[1, 0], [0, 1], [0, 1]]
        self.assertAlmostEqual(js_divergence(agreeing), 0)
        expected = math.log(3) - 2 * math.log(2) / 3
        self.assertAlmostEqual(js_divergence(divided), expected)
        calls = []
        def revise(v):
            calls.append(1)
            return agreeing
        self.assertEqual(decide(divided, revise, lambda _: 0, lambda: 'ask', .1, .7, 1)['action'], 'publish')
        self.assertEqual(len(calls), 1)
        self.assertEqual(decide(divided, revise, lambda _: 0, lambda: 'ask', .1, .7, 0)['action'], 'cadence')
        self.assertEqual(decide(divided, revise, lambda _: 0, lambda: 'ask', .1, .2, 2)['loops'], 0)

    def test_hypotheca_pledge_first_rehearsal_and_gate(self):
        p = Pledge('a', 'is', 'b', True, 'document', .9)
        ledger = []
        def realize(pledge, i):
            self.assertEqual(ledger[0]['hash'], pledge.digest())
            return ('a', 'is', 'c' if i == 0 else 'b', True)
        result = sentence(p, realize, .5, 1, ledger)
        self.assertEqual([x['breach'] for x in result['trials']], [1., 0.])
        self.assertEqual(result['outcome'], 'settled')
        self.assertEqual(sentence(p, lambda *_: ('a', 'is', 'c', True), .5, 0, [])['outcome'], 'abstain')
        unknown = Pledge('a', 'is', 'b', True, 'unknown', .99)
        self.assertEqual(sentence(unknown, lambda *_: self.fail('gate did not prevent realization'), .5, 1, [])['outcome'], 'abstain')

    def test_lastro_reserve_removal_and_retraction(self):
        c = Claim('claim', .8, (.9, .9, .9, .9), True)
        self.assertEqual(clear(c), 'assert')
        self.assertEqual(challenge(c, (.9, .9, .2, .9)), 'retract')
        self.assertEqual(c.status, 'VOID')
        p = Claim('peripheral', .8, (.9, .9, .2, .9), False)
        self.assertEqual(clear(p), 'hypothesis')
        self.assertEqual(clear(Claim('central', .8, (.9, .9, .2, .9), True)), 'ask')

if __name__ == '__main__':
    unittest.main()
