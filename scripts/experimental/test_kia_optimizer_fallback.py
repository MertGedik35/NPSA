import torch
from kia_optimizer_fallback import coordinate_replay, equal_tree

def test_exact_nested_values():
    a={"x":[torch.tensor([1.,2.])],"y":1}
    assert equal_tree(a,{"x":[torch.tensor([1.,2.])],"y":1})
    assert not equal_tree(a,{"x":[torch.tensor([1.,2.00001])],"y":1})
    assert not equal_tree(a,{"x":[torch.tensor([1.,2.],dtype=torch.float64)],"y":1})

def test_failed_coordinate_and_adam_prediction():
    initial={"x":torch.tensor([0.,0.])}
    lr,eps=0.001,1e-8
    vals={}
    for mode,grad in (("reference",1e-10),("context",2e-10),("rank",1e-10),("deferred",3e-10)):
        updated=-lr*grad/(abs(grad)+eps)
        vals[mode]={"grads":{"x":torch.tensor([0.,grad])},"weights":{"x":torch.tensor([0.,updated])}}
    rows=coordinate_replay(initial,vals,lr=lr,weight_decay=0.01,eps=eps,betas=(.9,.999))
    assert len(rows)==1 and rows[0]["coordinate"]==[1]
    assert all(abs(v["prediction_residual"])<1e-11 for v in rows[0]["arms"].values())
