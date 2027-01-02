"""Direct recurrence outputs, gradients, causal prefix and boundary checks."""
import pytest
import torch
from npsa.core.memory import delta_memory_sequential
from npsa.core.scan import sequential_affine_scan, parallel_affine_scan
from parallel_recurrence_candidate import delta_associative, recurrence_scope
from npsa.model import stage

@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))])
@pytest.mark.parametrize("length", [1, 8, 13])
def test_delta_and_scan(device,length):
    torch.manual_seed(145)
    dtype=torch.float64 if device=="cpu" else torch.float32
    def tensor(*shape):
        return (torch.randn(*shape,device=device,dtype=dtype)*.15).requires_grad_()
    M,k,v,q,b=tensor(5,4),tensor(length,4),tensor(length,5),tensor(length,4),tensor(length)
    beta=b.sigmoid()
    A,B,S=tensor(length,6,3),tensor(length,6,2),tensor(6,2)
    args=(M,k,v,beta,q)
    inputs=(M,k,v,b,q)
    tol=dict(rtol=1e-5,atol=1e-6) if dtype==torch.float32 else dict(rtol=1e-10,atol=1e-11)
    for ref,cand,inp,gradinp in ((delta_memory_sequential,delta_associative,args,inputs),(sequential_affine_scan,parallel_affine_scan,(A,B,S),(A,B,S))):
        a=ref(*inp); z=cand(*inp)
        aa=a if isinstance(a,tuple) else (a,)
        zz=z if isinstance(z,tuple) else (z,)
        for x,y in zip(aa,zz): torch.testing.assert_close(x,y,**tol)
        ga=torch.autograd.grad(sum(x.square().sum() for x in aa),gradinp,retain_graph=True)
        gb=torch.autograd.grad(sum(x.square().sum() for x in zz),gradinp,retain_graph=True)
        for x,y in zip(ga,gb): torch.testing.assert_close(x,y,**tol)
    if length>1:
        n=length//2
        r,_=delta_associative(*args)
        rprefix,_=delta_associative(M,k[:n],v[:n],beta[:n],q[:n])
        torch.testing.assert_close(r[:n],rprefix,**tol)
        actual=parallel_affine_scan(A,B,S)
        torch.testing.assert_close(actual[:n],parallel_affine_scan(A[:n],B[:n],S),**tol)
        g=torch.autograd.grad(r[0].sum(),(k,v,b),allow_unused=True,retain_graph=True)
        for x in g:
            if x is not None: assert torch.count_nonzero(x)==0

def test_scope_restores_functions():
    before=(stage.delta_memory_sequential,stage.sequential_affine_scan)
    with recurrence_scope("both"):
        assert stage.delta_memory_sequential is delta_associative
        assert stage.sequential_affine_scan is parallel_affine_scan
    assert before==(stage.delta_memory_sequential,stage.sequential_affine_scan)
