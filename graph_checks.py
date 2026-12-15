"""Deterministic tests for selected-action bounds and strict/weak cycles."""
import numpy as np
from scipy.optimize import linprog

def shortest_paths(n,edges):
    d=np.full((n,n),np.inf);np.fill_diagonal(d,0.)
    for i,j,w in edges: d[i,j]=min(d[i,j],w)
    for k in range(n): d=np.minimum(d,d[:,k,None]+d[k,None,:])
    return d

def strict_feasible(n,edges):
    # Maximize a common strict slack, capped at one, with one potential fixed.
    A=[];b=[]
    for i,j,w,strict in edges:
        r=np.zeros(n+1);r[j]+=1;r[i]-=1;r[-1]=int(strict);A.append(r);b.append(w)
    result=linprog([0]*n+[-1],A_ub=A,b_ub=b,bounds=[(0,0)]+[(None,None)]*(n-1)+[(0,1)],method='highs')
    return result.success and result.x[-1]>1e-9

# q=0 selects action 1; q=1 selects action 3; action 2 never selected.
G=np.array([[0,1,2],[0,-1,-2]])
pi=[0,2];edges=[(j,i,float(G[q,j]-G[q,i])) for q,i in enumerate(pi) for j in range(3) if j!=i]
d=shortest_paths(3,edges)
assert np.min(np.diag(d))>=0
for x,expected in [(np.array([0,0,0]),[1,1]),(np.array([0,2,0]),[2,0])]:
    assert np.array_equal(np.argmin(G+x,axis=1),pi)
    D=np.diff(G+x,axis=1);t=[next((q for q in range(2) if D[q,a]<=0),2) for a in range(2)]
    assert t==expected
# weak zero cycle feasible; introducing strictness makes it infeasible.
assert strict_feasible(2,[(0,1,1,False),(1,0,-1,False)])
assert not strict_feasible(2,[(0,1,1,True),(1,0,-1,False)])
assert strict_feasible(2,[(0,1,1,True),(1,0,0,False)])
assert np.min(np.diag(shortest_paths(2,[(0,1,1),(1,0,-2)])))<0
# graph bounds equal LP marginal extrema, including unbounded cases.
A=[];b=[]
for i,j,w in edges:
    r=np.zeros(3);r[j]+=1;r[i]-=1;A.append(r);b.append(w)
for i in range(3):
    for j in range(3):
        if i==j: continue
        obj=np.zeros(3);obj[i]=1;obj[j]=-1
        ans=linprog(obj,A_ub=A,b_ub=b,bounds=[(0,0),(None,None),(None,None)],method='highs')
        if np.isfinite(d[i,j]): assert ans.success and abs(-ans.fun-d[i,j])<1e-8
        else: assert ans.status==3
print('Graph, skipped-action, sharp-bound and mixed-cycle checks passed.')
