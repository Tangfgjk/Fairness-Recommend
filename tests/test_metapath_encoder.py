import copy
import tempfile
import unittest

import torch

from metapath_fixture import setup
from metapath_graph.encoder import encode_path, equal_weights, StudentGate, knowledge_only_common
from metapath_graph.graph import compile_hops, PATHS

torch.set_num_threads(2)


def enumerated(h, r0, r1, hops, selectors, first, second):
    numerator = torch.zeros_like(h)
    mass = h.new_zeros(len(h))
    a = hops[selectors[0]]
    for i in range(len(a.source)):
        s, mid, rel, direction = (int(v[i]) for v in (a.source, a.target, a.relation, a.direction))
        w = first.w_forward if direction == 0 else first.w_inverse
        one = (h[s] * r0[rel]) @ w
        if len(selectors) == 1:
            numerator = numerator.index_add(0, a.target[i:i+1], (one * a.alpha[i])[None])
            mass[mid] += a.alpha[i]
        else:
            b = hops[selectors[1]]
            for j in range(len(b.source)):
                if int(b.source[j]) != mid:
                    continue
                rel2, d2 = int(b.relation[j]), int(b.direction[j])
                w2 = second.w_forward if d2 == 0 else second.w_inverse
                value = ((one + h[mid] @ first.w_loop) * r1[rel2]) @ w2
                weight = a.alpha[i] * b.alpha[j]
                numerator = numerator.index_add(0, b.target[j:j+1], (value * weight)[None])
                mass[int(b.target[j])] += weight
    return numerator / torch.where(mass > 0, mass, torch.ones_like(mass))[:, None]


class MetaPathEncoderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.model, self.factory, *_ = setup(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_enumeration_factorization_values_and_gradients_all_paths(self):
        common = self.model.layer.common.double()
        g = self.factory.build_query(2)
        hops = compile_hops(g, torch.float64)
        h = torch.randn(g.nentity, 20, dtype=torch.float64, requires_grad=True)
        r0 = torch.randn(415, 20, dtype=torch.float64, requires_grad=True)
        r1 = torch.randn(415, 20, dtype=torch.float64, requires_grad=True)
        params = (h, r0, r1, common.w_forward, common.w_inverse, common.w_loop,
                  common.second.w_forward, common.second.w_inverse)
        for group in PATHS.values():
            for selectors in group:
                actual, valid = encode_path(h, r0, r1, hops, selectors, common, common.second)
                ref = enumerated(h, r0, r1, hops, selectors, common, common.second)
                torch.testing.assert_close(actual, ref, atol=1e-10, rtol=1e-10)
                ga = torch.autograd.grad(actual.square().sum(), params, retain_graph=True, allow_unused=True)
                gr = torch.autograd.grad(ref.square().sum(), params, retain_graph=True, allow_unused=True)
                for p, a, b in zip(params, ga, gr):
                    a = torch.zeros_like(p) if a is None else a
                    b = torch.zeros_like(p) if b is None else b
                    torch.testing.assert_close(a, b, atol=1e-8, rtol=1e-9)
                self.assertTrue((actual[~valid] == 0).all())

    def test_intermediate_features_are_retained(self):
        enc = self.model.layer
        g = self.factory.build_query(2)
        hops = compile_hops(g, torch.float32)
        h = torch.randn(g.nentity, 20)
        r = torch.randn(415, 20)
        a, _ = encode_path(h, r, r, hops, PATHS["student"][0], enc.common, enc.common.second)
        changed = h.clone()
        changed[self.factory.entity_kinds == 2] += 2
        b, _ = encode_path(changed, r, r, hops, PATHS["student"][0], enc.common, enc.common.second)
        self.assertGreater(float((a-b).detach().abs().max()), .01)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_cuda_float32_enumeration_values_and_gradients(self):
        common=self.model.layer.common.cuda()
        g=self.factory.build_query(2).to('cuda')
        hops=compile_hops(g,torch.float32)
        h=torch.randn(g.nentity,20,device='cuda',requires_grad=True)
        r0=torch.randn(415,20,device='cuda',requires_grad=True)
        r1=torch.randn(415,20,device='cuda',requires_grad=True)
        for group in PATHS.values():
            for selectors in group:
                actual,_=encode_path(h,r0,r1,hops,selectors,common,common.second)
                ref=enumerated(h,r0,r1,hops,selectors,common,common.second)
                torch.testing.assert_close(actual,ref,atol=2e-5,rtol=2e-5)
                params=(h,r0,r1,common.w_forward,common.second.w_inverse)
                a=torch.autograd.grad(actual.square().sum(),params,retain_graph=True,allow_unused=True)
                b=torch.autograd.grad(ref.square().sum(),params,retain_graph=True,allow_unused=True)
                for parameter,x,y in zip(params,a,b):
                    x=torch.zeros_like(parameter) if x is None else x
                    y=torch.zeros_like(parameter) if y is None else y
                    torch.testing.assert_close(x,y,atol=5e-4,rtol=2e-4)

    def test_gate_uniform_initialization_and_empty_paths(self):
        gate = StudentGate(4)
        h = torch.randn(3, 4)
        c = torch.randn(3, 4, 4)
        valid = torch.tensor([[1,0,1,0],[0,0,0,0],[0,1,0,0]], dtype=torch.bool)
        torch.testing.assert_close(gate(h, c, valid), equal_weights(valid, h.dtype))
        gate(h, c, valid).square().sum().backward()
        self.assertTrue(torch.isfinite(gate.output.weight.grad).all())

    def test_mp0_regression_and_all_path_mask_fallback(self):
        model, f, *_ = setup(self.tmp.name, "MP0")
        g = f.build_query(2)
        model.eval()
        initial = model.semantic_initials()
        actual = model.encode_graph(g, initial=initial)
        self.assertIsNone(model.layer._compiled)
        expected = model.layer.common(initial.entities, initial.relations, g, model.inverse_original_ids)
        torch.testing.assert_close(actual.entities, expected.entities, rtol=0, atol=0)
        self.model.eval()
        initial = self.model.semantic_initials()
        g = self.factory.build_query(2)
        with self.model.layer.mask_paths(range(4)):
            encoded = self.model.encode_graph(g, initial=initial)
        ids = torch.where(self.factory.entity_kinds != 2)[0]
        torch.testing.assert_close(encoded.entities[ids], initial.entities[ids], rtol=0, atol=0)
        self.assertEqual(self.model.layer._disabled, ())
        with self.assertRaises(RuntimeError):
            with self.model.layer.mask_paths([0]):
                raise RuntimeError("probe")
        self.assertEqual(self.model.layer._disabled, ())

    def test_selective_KC_branch_matches_full_outputs_and_gradients(self):
        common=self.model.layer.common.double()
        g=self.factory.build_query(2)
        h=torch.randn(g.nentity,20,dtype=torch.float64,requires_grad=True)
        r=torch.randn(203,20,dtype=torch.float64,requires_grad=True)
        kc=torch.where(self.factory.entity_kinds==2)[0]
        full=common(h,r,g,self.model.inverse_original_ids)
        selected=knowledge_only_common(common,h,r,g,self.model.inverse_original_ids,kc)
        torch.testing.assert_close(full.entities[kc],selected.entities[kc],atol=1e-12,rtol=1e-12)
        torch.testing.assert_close(full.relations,selected.relations,atol=0,rtol=0)
        params=(h,r,*common.parameters())
        a=torch.autograd.grad(full.entities[kc].square().sum()+full.relations.square().sum(),params,retain_graph=True,allow_unused=True)
        b=torch.autograd.grad(selected.entities[kc].square().sum()+selected.relations.square().sum(),params,allow_unused=True)
        for parameter,x,y in zip(params,a,b):
            x=torch.zeros_like(parameter) if x is None else x
            y=torch.zeros_like(parameter) if y is None else y
            torch.testing.assert_close(x,y,atol=1e-9,rtol=1e-9)

    def test_numeric_relation_encoder_receives_path_only_gradient(self):
        import sys
        for shared in (False,True):
            with self.subTest(shared_text=shared):
                model,factory,*_=setup(self.tmp.name)
                if shared:
                    original=sys.modules[type(model.base).__module__]
                    model.base.shared_text_encoder=original.SharedTextBiGRU(7,4,4)
                    model.base.relation_text_token_ids=torch.tensor([[1,2],[3,4],[5,6]])
                model.base.relation_strengths.requires_grad_(True)
                model.eval()
                encoded=model.encode_graph(factory.build_query(2))
                uid=factory.entity2id['uid2']
                # Only a student path output contributes, excluding KC auxiliary
                # outputs and the decoder's direct supervised relation input.
                loss=(encoded.entities[uid]*torch.arange(1,21)).sum()
                params=(model.base.relation_strengths,)
                if shared:params+=tuple(model.base.strength_projector.parameters())
                gradients=torch.autograd.grad(loss,params,allow_unused=True)
                self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in gradients))
                self.assertGreater(sum(float(g.detach().abs().sum()) for g in gradients),0.)

    def test_mp1_mp2_initial_outputs_match(self):
        one, f1, *_ = setup(self.tmp.name, "MP1")
        two, f2, *_ = setup(self.tmp.name, "MP2")
        one.eval(); two.eval()
        a = one.encode_graph(f1.build_query(2))
        b = two.encode_graph(f2.build_query(2))
        torch.testing.assert_close(a.entities, b.entities, rtol=0, atol=0)
        torch.testing.assert_close(a.relations, b.relations, rtol=0, atol=0)
