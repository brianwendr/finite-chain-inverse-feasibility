"""Multiseed and negative-control audit. Imports and reruns queue_case."""
import csv
import numpy as np
import scipy
from scipy.optimize import linprog
from queue_case import N,K,beta,P,h,e,F,pi,lo,hi,out,audit
ns=(N+1)*K
states=np.arange(ns); m=states%K; q=states//K; act=pi.ravel()
T=np.zeros((ns,ns)); B=np.zeros((ns,1+K*K))
for i in states:
    T[i,act[i]::K]=P[act[i],q[i]]
B[:,0]=h[q]+e[act]; B[states,1+m*K+act]=1
# Exact fixed-policy evaluation, affine in S; all action gaps must be nonnegative.
W=np.linalg.solve(np.eye(ns)-beta*T,B)
G=np.empty((ns,K,1+K*K))
for i in states:
    for a in range(K):
        G[i,a]=beta*P[a,q[i]]@W[a::K]-W[i]
        G[i,a,0]+=h[q[i]]+e[a]; G[i,a,1+m[i]*K+a]+=1
M=G.reshape(ns*K,-1)
def classify(s):
    z=np.column_stack([np.ones(len(s)),s.reshape(-1,K*K)])
    return np.min(z@M.T,axis=1)>=-1e-8

def anchored(x):
    z=np.concatenate([np.zeros((len(x),K,1)),np.cumsum(x,axis=2)],axis=2)
    return z-z[:,np.arange(K),np.arange(K)][:,:,None]

x=np.array([r[1:7] for r in audit]).reshape(-1,K,K-1)
assert np.array_equal(classify(anchored(x)),np.array([r[-2]==0 for r in audit]))
counts=[]
for seed in range(100):
    rng=np.random.Generator(np.random.PCG64(seed)); accepted=[]; proposals=0; n=0
    while n<1200:
        x=rng.uniform(lo,hi,size=(2048,K,K-1)); s=anchored(x)
        ok=np.flatnonzero((s>=0).all(axis=(1,2)) & (x>lo).all(axis=(1,2)))
        if len(ok)>=1200-n:
            ok=ok[:1200-n]; proposals+=int(ok[-1])+1
        else: proposals+=len(x)
        accepted.append(s[ok]); n+=len(ok)
    s=np.concatenate(accepted); fixed=F[None,:,None,:]+s[:,None,:,:]
    assert np.max(np.take_along_axis(fixed,pi[None,:,:,None],axis=3)[...,0]-fixed.min(axis=3))<1e-8
    counts.append((seed,proposals,n,int(classify(s).sum())))
with (out/'queue_multiseed_audit.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['seed','proposals','accepted','retained']);w.writerows(counts)
n=sum(r[2] for r in counts); k=sum(r[3] for r in counts); p=k/n; z=1.959963984540054
center=(p+z*z/(2*n))/(1+z*z/n); radius=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
print('MULTISEED',n,k,p,center-radius,center+radius,'NumPy',np.__version__,'SciPy',scipy.__version__)

def conditional(policy):
    for m in range(K):
        d=np.full((K,K),np.inf);np.fill_diagonal(d,0.);d[:,m]=np.minimum(d[:,m],0.)
        for q in range(N+1):
            i=policy[q,m]
            for j in range(K):d[j,i]=min(d[j,i],F[q,j]-F[q,i])
        for k in range(K):d=np.minimum(d,d[:,k,None]+d[k,None,:])
        if np.min(np.diag(d)) < -1e-9:return False
    return True

def structural(policy):
    A=[]; b=[]; E=[]; rhs=[]
    for q in range(N+1):
        for m in range(K):
            for a in range(K):
                r=np.zeros(ns+K*K);r[q*K+m]=1;r[a:ns:K]-=beta*P[a,q];r[ns+m*K+a]=-1
                if a==policy[q,m]:E.append(r);rhs.append(h[q]+e[a])
                else:A.append(r);b.append(h[q]+e[a])
    bounds=[(None,None)]*ns+[(0,0) if m==a else (0,None) for m in range(K) for a in range(K)]
    res=linprog(np.zeros(ns+K*K),A_ub=A,b_ub=b,A_eq=E,b_eq=rhs,bounds=bounds,method='highs')
    assert res.status in (0,2),res.message
    if res.success:
        assert max(np.max(np.abs(np.array(E)@res.x-rhs)),np.max(np.array(A)@res.x-b))<1e-7
    return res.success

records=[]
for q in range(N+1):
    for m in range(K):
        for a in range(K):
            if a==pi[q,m]:continue
            pol=pi.copy();pol[q,m]=a
            records.append((q,m+1,int(pi[q,m])+1,a+1,int(conditional(pol)),int(structural(pol))))
with (out/'queue_negative_controls.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['q','previous_mode','original_action','replacement_action','conditional_feasible','structural_feasible']);w.writerows(records)
print('NEGATIVE',[(i,j,sum(r[-2:]==(i,j) for r in records)) for i in (0,1) for j in (0,1)])
print('DISAGREEMENTS',[r for r in records if r[-2]!=r[-1]])
pol=np.repeat(np.where(np.arange(N+1)<2,0,np.where(np.arange(N+1)<5,1,2))[:,None],K,axis=1)
print('MEMORYLESS',conditional(pol),structural(pol))
