import json, numpy as np, cma, statistics as st
def rosen(x): return float(sum(100*(x[i+1]-x[i]**2)**2+(1-x[i])**2 for i in range(len(x)-1)))
lo,hi=np.full(4,-2.),np.full(4,2.); N=50
def lhs(n,rng):
    cut=np.linspace(0,1,n+1);U=np.zeros((n,4))
    for j in range(4):
        u=rng.uniform(cut[:-1],cut[1:]);rng.shuffle(u);U[:,j]=u
    return lo+U*(hi-lo)
def p2(seed):
    ys=[]; o=cma.CMAOptions(); o['bounds']=[lo.tolist(),hi.tolist()];o['maxfevals']=N;o['verbose']=-9;o['seed']=seed+1
    def f(x): ys.append(rosen(x)); return ys[-1]
    cma.CMAEvolutionStrategy([0.]*4,1.0,o).optimize(f); return min(ys[:N])
def p3(seed,start='lhs',sig=0.2):
    ys=[]; rng=np.random.RandomState(seed); X=lhs(5,rng); y0=[rosen(x) for x in X]; ys+=y0
    z=(X[int(np.argmin(y0))]-lo)/(hi-lo) if start=='lhs' else np.full(4,.5)
    o=cma.CMAOptions();o['bounds']=[[0.]*4,[1.]*4];o['maxfevals']=45;o['verbose']=-9;o['verb_disp']=0;o['verb_log']=0;o['seed']=seed+1
    def f(z): ys.append(rosen(lo+np.clip(z,0,1)*(hi-lo))); return ys[-1]
    cma.fmin(f,z.tolist(),sig,options=o,restarts=3,incpopsize=1,bipop=False); return min(ys[:N])
S='/tmp/claude-1000/s/130912539057/scratchpad/'
a=json.load(open(S+'p2_synth.json'))['CMA-ES']['Rosenbrock-4D']; b=json.load(open('../GA-BO-TR/results_gabotr/main_synthetic.json'))['CMA-ES']['Rosenbrock-4D']
r2=[p2(s) for s in range(15)]; r3=[p3(s) for s in range(15)]
print('P2 stored med',st.median(r['best_values'][-1] for r in a),'rerun',st.median(r2),'bitwise',[x==y['best_values'][-1] for x,y in zip(r2,a)].count(True))
print('P3 stored med',st.median(r['best_values'][-1] for r in b),'rerun',st.median(r3),'bitwise',[x==y['best_values'][-1] for x,y in zip(r3,b)].count(True))
print('P3 wrapper, centre start, sigma .2 :',st.median(p3(s,'mid') for s in range(15)))
print('P3 wrapper, centre start, sigma .25:',st.median(p3(s,'mid',.25) for s in range(15)))
print('P3 wrapper, lhs start, sigma .25   :',st.median(p3(s,'lhs',.25) for s in range(15)))
print('f(centre)=',rosen(np.zeros(4)))
