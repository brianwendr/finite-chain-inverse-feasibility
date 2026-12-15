import numpy as np
from scipy.optimize import linprog
import csv
from pathlib import Path
N=20; K=3; beta=.95; arrival=75.; service=50.; uniform_rate=225.
e=np.array([0.,1.5,4.]); S=np.array([[0.,1.,2.],[1.,0.,1.],[2.,1.,0.]])
P=np.zeros((K,N+1,N+1))
for a in range(K):
 for q in range(N+1):
  birth=arrival/uniform_rate if q<N else 0.
  death=min(q,a+1)*service/uniform_rate
  P[a,q,q]=1-birth-death
  if q<N: P[a,q,q+1]=birth
  if q>0: P[a,q,q-1]=death
h=.15*np.arange(N+1)**2
V=np.zeros((N+1,K))
def Qval(V,S):
 F=e+beta*np.column_stack([P[a]@V[:,a] for a in range(K)])
 return h[:,None,None]+S[None,:,:]+F[:,None,:], F
for i in range(10000):
 Q,F=Qval(V,S); W=Q.min(axis=2)
 if np.max(abs(W-V))<1e-12: V=W; break
 V=W
Q,F=Qval(V,S); C=np.diff(F,axis=1); D=np.diff(Q,axis=2); pi=Q.argmin(axis=2); sig=np.diff(S,axis=1)
print('residual',np.max(abs(Q.min(axis=2)-V)), 'max C increments',np.diff(C,axis=0).max(axis=0))
rows=[]
for m in range(K):
 print('mode',m+1,'policy',pi[:,m]+1)
 for a in range(K-1):
  ix=np.flatnonzero(D[:,m,a]<=0); t=int(ix[0]) if len(ix) else N+1
  lo=float(np.max(-C[:t,a])) if t>0 else -np.inf; hi=float(np.min(-C[t:,a])) if t<=N else np.inf
  rows.append([m+1,a+1,t,lo,hi,sig[m,a]])
  print(rows[-1])
  assert lo<sig[m,a]<=hi
# fixed-policy inverse LP: V and nonnegative off-diagonal costs, diagonal zero.
ns=(N+1)*K; n=ns+K*K
A=[]; b=[]; E=[]; rhs=[]
for q in range(N+1):
 for m in range(K):
  for a in range(K):
   r=np.zeros(n); r[q*K+m]=1; r[a:ns:K]-=beta*P[a,q]; r[ns+m*K+a]=-1
   if a==pi[q,m]: E.append(r); rhs.append(h[q]+e[a])
   else: A.append(r); b.append(h[q]+e[a])
bounds=[(None,None)]*ns+[(0,0) if m==a else (0,None) for m in range(K) for a in range(K)]
print('LP feasible',linprog(np.zeros(n),A_ub=A,b_ub=b,A_eq=E,b_eq=rhs,bounds=bounds,method='highs').success)
out=Path(__file__).resolve().parent/'results'; out.mkdir(exist_ok=True)
with (out/'queue_thresholds.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['previous_mode','lower_action','threshold','open_lower','closed_upper','true_difference']);w.writerows(rows)
with (out/'queue_policy.csv').open('w',newline='') as f:
 w=csv.writer(f); w.writerow(['q','mode1','mode2','mode3']);w.writerows([[q,*list(pi[q]+1)] for q in range(N+1)])
# Conditional selected-action graph (physical costs: x_m=0, x_j>=0).
# Each edge u->v imposes x_v-x_u <= weight.
G=np.empty((K,K,K))
for m in range(K):
 d=np.full((K,K),np.inf); np.fill_diagonal(d,0.)
 d[:,m]=np.minimum(d[:,m],0.)
 for q in range(N+1):
  i=pi[q,m]
  for j in range(K): d[j,i]=min(d[j,i],F[q,j]-F[q,i])
 for k in range(K): d=np.minimum(d,d[:,k,None]+d[k,None,:])
 assert np.min(np.diag(d))>=-1e-9
 G[m]=d
comparison=[]
for m,a,t,lo,hi,true in rows:
 m-=1; a-=1
 obj=np.zeros(n); obj[ns+m*K+a+1]=1; obj[ns+m*K+a]=-1
 l=linprog(obj,A_ub=A,b_ub=b,A_eq=E,b_eq=rhs,bounds=bounds,method='highs')
 u=linprog(-obj,A_ub=A,b_ub=b,A_eq=E,b_eq=rhs,bounds=bounds,method='highs')
 assert l.success and u.success
 lower=-G[m,a+1,a]; upper=G[m,a,a+1]
 assert lower-1e-8<=true<=upper+1e-8 and l.fun-1e-8<=true<=-u.fun+1e-8
 comparison.append([m+1,a+1,lo,hi,lower,upper,l.fun,-u.fun])
with (out/'queue_observation_bounds.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['previous_mode','lower_action','pairwise_lower_open','pairwise_upper_closed','policy_conditional_lower','policy_conditional_upper','policy_structural_lower','policy_structural_upper']);w.writerows(comparison)
print('Pairwise, conditional policy, and structural policy bounds:')
for row in comparison: print(row)

# Sparse record: keep q=0,4,...,20, with the same physical restrictions.
sparse=[]
for m in range(K):
 d=np.full((K,K),np.inf); np.fill_diagonal(d,0.)
 d[:,m]=np.minimum(d[:,m],0.)
 for q in range(0,N+1,4):
  i=pi[q,m]
  for j in range(K): d[j,i]=min(d[j,i],F[q,j]-F[q,i])
 for k in range(K): d=np.minimum(d,d[:,k,None]+d[k,None,:])
 assert np.min(np.diag(d))>=-1e-9
 for a in range(K-1): sparse.append([m+1,a+1,-d[a+1,a],d[a,a+1]])
with (out/'queue_sparse_bounds.csv').open('w',newline='') as f:
 w=csv.writer(f); w.writerow(['previous_mode','lower_action','lower','upper']); w.writerows(sparse)
# Uniform rejection sampling of the pairwise box intersected with physical costs.
# Diagonal anchoring is unique; adjacent differences -> S is linear.
from itertools import combinations, product
lo=np.array([r[3] for r in rows]).reshape(K,K-1)
hi=np.array([r[4] for r in rows]).reshape(K,K-1)
def anchored(x):
 z=np.column_stack([np.zeros(K),np.cumsum(x,axis=1)])
 return z-np.diag(z)[:,None]
def reopt(s):
 # warm start from baseline; no frozen continuation in this check
 v=V.copy()
 for _ in range(10000):
  qq,_=Qval(v,s); w=qq.min(axis=2)
  if np.max(abs(w-v))<1e-11: v=w; break
  v=w
 else: raise RuntimeError('value iteration did not converge')
 qq,_=Qval(v,s)
 gap=np.take_along_axis(qq,pi[:,:,None],axis=2)[:,:,0]-qq.min(axis=2)
 # weak optimality, not arbitrary tie-breaking, with numerical tolerance
 return int(np.count_nonzero(gap>1e-8)),float(gap.max())
rng=np.random.default_rng(260451); audit=[]; draws=0
while len(audit)<1200:
 x=rng.uniform(lo,hi); draws+=1; s=anchored(x)
 if np.min(s)<0 or np.any(x<=lo): continue
 fixed=F[:,None,:]+s[None,:,:]
 assert np.max(np.take_along_axis(fixed,pi[:,:,None],axis=2)[:,:,0]-fixed.min(axis=2))<1e-8
 changed,gap=reopt(s)
 audit.append([len(audit)+1,*x.ravel(),changed,gap])
# Vertices of the closure, not necessarily members of the half-open box.
vertices=[]
for m in range(K):
 H=np.array([[1,0],[-1,0],[0,1],[0,-1]],float); b0=np.array([hi[m,0],-lo[m,0],hi[m,1],-lo[m,1]])
 for j in range(K):
  if j==m: continue
  basis=np.array([int(j>k)-int(m>k) for k in range(K-1)])
  H=np.vstack([H,-basis]); b0=np.append(b0,0.)
 vs=[]
 for i,j in combinations(range(len(H)),2):
  M=H[[i,j]]
  if abs(np.linalg.det(M))<1e-12: continue
  z=np.linalg.solve(M,b0[[i,j]])
  if np.all(H@z<=b0+1e-9) and not any(np.allclose(z,v,atol=1e-9,rtol=0) for v in vs): vs.append(z)
 vertices.append(vs)
va=[]
for x in product(*vertices):
 x=np.array(x); changed,gap=reopt(anchored(x)); va.append([len(va)+1,*x.ravel(),changed,gap,int(np.all(x>lo+1e-9))])
header=['id']+[f'sigma_{m+1}_{a+1}' for m in range(K) for a in range(K-1)]+['violated_policy_states','max_optimality_gap']
for name,data,cols in [('queue_endogenous_samples.csv',audit,header),('queue_closure_vertices.csv',va,header+['strict_lower_interior'])]:
 with (out/name).open('w',newline='') as f:
  w=csv.writer(f); w.writerow(cols);w.writerows(data)
counts=np.array([r[-2] for r in audit]); fail=counts[counts>0]
print('AUDIT',draws,len(audit),sum(counts==0),np.median(fail),max(fail),'vertices',len(va),sum(r[-3]==0 for r in va),'sparse',sparse)
