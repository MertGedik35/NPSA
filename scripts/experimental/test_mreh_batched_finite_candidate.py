import copy
from unittest.mock import patch
import pytest
import torch
from npsa.experiments.model_factory import build_reference, proposed_wikitext_reference
from npsa.mreh.reference import DenseMREHReference
from mreh_batched_finite_candidate import mreh_scope, _eligible
import mreh_batched_finite_candidate as candidate

DEVICES=["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))]

def fixture(device, dtype):
    m = build_reference(proposed_wikitext_reference(),seed=42).mreh.to(device=device,dtype=dtype)
    torch.manual_seed(43)
    initial={n.name:torch.randn(2,3,n.state_dim,device=device,dtype=dtype,requires_grad=True) for n in m.graph.nodes}
    cues={n.name:torch.randn(2,3,n.cue_dim,device=device,dtype=dtype,requires_grad=True) for n in m.graph.nodes}
    return m, initial, cues

@pytest.mark.parametrize("device",DEVICES)
@pytest.mark.parametrize("dtype",[torch.float32,torch.float64])
@pytest.mark.parametrize("sparsity",[0.,0.1])
def test_exact_trajectory_and_gradients(device,dtype,sparsity):
    m,initial,cues=fixture(device,dtype)
    m.sparsity=sparsity
    assert _eligible(m,initial,cues)
    params=tuple(m.parameters())+tuple(initial.values())+tuple(cues.values())
    def run():
        output,trajectory=m(initial,cues,return_trajectory=True)
        grads=torch.autograd.grad(sum(x.square().sum() for x in output.values()),params,create_graph=True)
        second=torch.autograd.grad(sum(x.square().sum() for x in grads),params,allow_unused=True)
        return tuple(x for row in trajectory for x in row.values()),grads,second
    expected=run()
    with mreh_scope(),patch.object(candidate,"_ORIGINAL_FORWARD",side_effect=AssertionError("unexpected fallback")):
        actual=run()
    for group1,group2 in zip(expected,actual):
        for a,b in zip(group1,group2):
            if a is None or b is None: assert a is b
            else: assert torch.equal(a,b)

@pytest.mark.parametrize("device",DEVICES)
@pytest.mark.parametrize("kind",["input","cue","map","overflow"])
def test_nonfinite_is_rejected_as_reference(device,kind):
    m,i,c=fixture(device,torch.float32)
    with torch.no_grad():
        if kind=="input": i["root"][0,0,0]=float("nan")
        elif kind=="cue": c["root"][0,0,0]=float("inf")
        elif kind=="map": m.graph.edge_predictors[0].weight[0,0]=float("nan")
        else: i["root"].fill_(1e30)
    with pytest.raises(FloatingPointError) as expected: m(i,c)
    with mreh_scope(),pytest.raises(FloatingPointError) as actual: m(i,c)
    assert str(actual.value)==str(expected.value)

@pytest.mark.parametrize("device",DEVICES)
def test_inference_and_hooks_fall_back(device):
    m,i,c=fixture(device,torch.float32)
    with torch.no_grad():
        expected=m(i,c)
        with mreh_scope():
            actual=m(i,c)
    assert all(torch.equal(expected[k],actual[k]) for k in expected)
    calls=[]
    handle=m.graph.edge_predictors[0].register_forward_hook(lambda *args:calls.append(1))
    try:
        with mreh_scope(): m(i,c)
        assert len(calls)==m.rounds
    finally: handle.remove()
