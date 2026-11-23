import unittest
from types import SimpleNamespace
import tempfile
from pathlib import Path
import numpy as np
import torch
from rich_graph import projected_pairs, GraphExpansion, RichLayer
from maed_v2.graph_protocol import MessageGraph

class RichGraphTests(unittest.TestCase):
    def test_projection(self):
        q=np.array([[1,0],[1,0],[1,1],[0,1]])
        self.assertEqual(projected_pairs(q,1),[(0,1)])
        self.assertEqual(projected_pairs(np.eye(3),1),[])
        pairs=projected_pairs(q,0,1)
        self.assertTrue(all(i<j for i,j in pairs))
        self.assertEqual(len(pairs),len(set(pairs)))

    def test_query_isolation_and_gradient(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp,'interactions_all.csv').write_text('entity_id,question,response,split\nuid0,0,1,train\nuid0,0,1,train\nuid1,1,0,test\nuid2,0,1,test\n',encoding='utf-8')
            ctx=SimpleNamespace(q=np.array([[1],[1]]),train=np.array([0]),test=np.array([1,2]),raw=Path(tmp),fingerprint='x')
            bundle=SimpleNamespace(entity2id={'uid0':0,'uid1':1,'uid2':2,'ex0':3,'ex1':4,'kc0':5})
            model=SimpleNamespace(base=SimpleNamespace(nrelation=2),inverse_original_ids=(0,))
            expansion=GraphExpansion(ctx,bundle,'R5')
            self.assertEqual(len(expansion.training_history),1)
            z=torch.empty(0,dtype=torch.long)
            g=MessageGraph(z,z,z,z,z,torch.zeros(6,dtype=torch.long),'g','g')
            train=expansion(g,model)
            self.assertNotIn(1,train.source.tolist());self.assertNotIn(2,train.source.tolist())
            from dataclasses import replace
            query=expansion(replace(g,protocol='B',query_uid=1,query_entity=1),model)
            self.assertIn(1,query.source.tolist());self.assertNotIn(2,query.source.tolist())
            self.assertEqual(query.degree.tolist(),torch.bincount(query.source,minlength=6).tolist())
            layer=RichLayer(4,8);h=torch.randn(6,4,requires_grad=True);r=torch.randn(2,4,requires_grad=True)
            out=layer(h,r,query,(0,));out.entities.square().sum().backward()
            self.assertTrue(torch.isfinite(h.grad).all())
            self.assertGreater(float(layer.extra.grad.abs().sum()),0)
            self.assertGreater(float(layer.second.extra.grad.abs().sum()),0)

if __name__=='__main__':unittest.main()
