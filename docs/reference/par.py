import warnings, logging, torch, numpy as np, scipy, botorch
from unittest import mock
torch.set_default_dtype(torch.double)
from botorch.models import SingleTaskGP
from botorch.acquisition.logei import qLogExpectedImprovement
from botorch.sampling.normal import SobolQMCNormalSampler
from botorch.optim import optimize_acqf
import botorch.generation.gen as gen
print("scipy", scipy.__version__, "botorch", botorch.__version__)
X=torch.rand(20,5); Y=-(X-.3).pow(2).sum(-1,keepdim=True)
gp=SingleTaskGP(X,Y); acq=qLogExpectedImprovement(gp,best_f=Y.max(),sampler=SobolQMCNormalSampler(torch.Size([256]),seed=0))
calls={"parallel":0,"coupled":0}
fp=getattr(gen,"fmin_l_bfgs_b_batched",None); fc=gen.minimize_with_timeout
def p(*a,**k): calls["parallel"]+=1; return fp(*a,**k)
def c(*a,**k):
    calls["coupled"]+=1
    x0=k.get("x0", a[1] if len(a)>1 else None); print("coupled x0 size", np.size(x0)); return fc(*a,**k)
with mock.patch.object(gen,"fmin_l_bfgs_b_batched",p,create=True), mock.patch.object(gen,"minimize_with_timeout",c), warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    try: optimize_acqf(acq,torch.stack([torch.zeros(5),torch.ones(5)]),q=1,num_restarts=10,raw_samples=512)
    except Exception as e: print("ERR",type(e),e)
print(calls); print({str(x.message)[:300] for x in w})
