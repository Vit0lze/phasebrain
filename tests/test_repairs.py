import json
import unittest
import torch
from phasebrain_t4.architectures.commitment_models import CCE, Notario, CF, Caucao, corpus_rows, encode, training_texts

class Repairs(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.ids=torch.tensor([encode('a question')])
    def test_dynamic_memory_roundtrip(self):
        for cls in (CCE, Notario, Caucao):
            with self.subTest(model=cls.__name__):
                model=cls(w=8)
                if cls is CCE: model.consolidate(torch.ones(8),0)
                elif cls is Notario: model.consolidate_precedent(torch.ones(8))
                else: model.consolidate(torch.ones(2,8),torch.tensor([0,2]))
                fresh=cls(w=8); fresh.load_state_dict(model.state_dict())
                name=cls.dynamic_buffers[0]
                self.assertTrue(torch.equal(getattr(model,name),getattr(fresh,name)))
                fresh(self.ids,max_loops=1)
    def test_notario_shape_and_empty_gate(self):
        model=Notario(w=8,n=4)
        with torch.no_grad():
            model.verify.weight.zero_(); model.verify.bias.copy_(torch.tensor([0.,0.,10.]))
        out=model(self.ids,max_loops=1)
        self.assertEqual(out['trace']['licensed'],[0])
        decoded=out['logits'].argmax(-1)[0].tolist()
        self.assertEqual(decoded,encode('UNKNOWN: falta garantia suficiente.'))
    def test_grounded_chain_and_cycle(self):
        m=Caucao(w=8,n=3)
        edges=torch.zeros(1,3,3); edges[0,1,0]=1; edges[0,2,1]=1
        self.assertEqual(m.grounded(edges,torch.zeros(1,3,dtype=torch.long)).tolist(),[[0,1,0]])
        edges[0,0,2]=1
        self.assertEqual(m.grounded(edges,torch.zeros(1,3,dtype=torch.long)).tolist(),[[2,2,2]])
    def test_cf_gradients(self):
        m=CF(w=8); out=m(self.ids,max_loops=2)
        (out['logits'].square().mean()+out['aux']).backward()
        for layer in (m.falsifier,m.falsifier_read,m.controller):
            self.assertIsNotNone(layer.weight.grad)
            self.assertGreater(layer.weight.grad.abs().sum().item(),0)
    def test_cf_inference_gate(self):
        m=CF(w=8).eval()
        with torch.no_grad():
            m.gate.weight.zero_(); m.gate.bias.copy_(torch.tensor([0.,0.,10.]))
            out=m(self.ids,max_loops=1)
        self.assertEqual(out['logits'].argmax(-1)[0].tolist(),encode('UNKNOWN: falta evidência suficiente.'))
        with torch.no_grad():
            m.gate.bias.copy_(torch.tensor([0.,10.,0.]))
            out=m(self.ids,max_loops=1)
        self.assertEqual(out['logits'].argmax(-1)[0][:9].tolist(),encode('Talvez: ')[:9])
    def test_gold_hidden_from_context_arm(self):
        a=training_texts('question','gold A','bad A',True,'context_only')
        b=training_texts('question','gold B','bad B',False,'context_only')
        self.assertEqual(a[:3],b[:3]); self.assertNotEqual(a[3],b[3])
    def test_unicode_jsonl_delimiter(self):
        records = [{'question':'a\u2028b', 'answer':'first'},
                   {'question':'second', 'answer':'x\u0085y'}]
        raw = ('\r\n'.join(json.dumps(row, ensure_ascii=False) for row in records) + '\r\n').encode()
        self.assertEqual(corpus_rows(raw), [('a\u2028b', 'first'), ('second', 'x\u0085y')])

if __name__=='__main__': unittest.main()
