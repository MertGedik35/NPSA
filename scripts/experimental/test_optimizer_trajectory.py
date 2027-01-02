import torch
from optimizer_trajectory import Comparison, order, compare

def test_elementwise_tolerance_and_exact():
    c=Comparison()
    c.value("weights","ok",torch.tensor([1.,0.]),torch.tensor([1.000005,0.0000005]))
    assert c.result()["pass"]
    c.value("weights","bad",torch.tensor([0.,1.]),torch.tensor([0.00001,1.]))
    assert not c.result()["pass"]
    assert c.result()["groups"]["weights"]["failing_elements"]==1
    c.value("routes","discrete",torch.tensor([1]),torch.tensor([2]))
    assert c.result()["structural_failures"]==["routes/discrete"]

def test_contract_failure():
    c=Comparison()
    c.value("weights","nonfinite",torch.tensor([1.]),torch.tensor([float("nan")]))
    c.value("grads","absent",None,torch.tensor([0.]))
    assert not c.result()["pass"]
    assert len(c.result()["structural_failures"])==2

def test_registered_order():
    batches=order(113813,123,2,5)
    assert batches[0]==[22423,82824]
    assert len(set(sum(batches,[])))==10
    assert batches==order(113813,123,2,5)
