"""Paired runs on evaluation demand. Keep trajectories out of aggregate results."""
import json,pickle,os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from scipy.stats import ks_2samp,wasserstein_distance
from artic_gap.marl.env import Approach,ACC,DIM
from artic_gap.marl.train import net
from artic_gap.data.events import extract,CENTERS
from artic_gap.vehicles.artic import unit,box,FR
from artic_gap.metrics.geometry import ttc,drac
from artic_gap.metrics.replay import bootstrap
from artic_gap.marl.clone import observation

def load_policy(mode,seed):
 if mode in ('default','calibrated'):return None
 m=net(DIM,7)
 m.load_state_dict(torch.load(f'data/models/{mode}-{seed}.pt',map_location='cpu',weights_only=True))
 return m.eval()

def distribution(x,y):
 if not len(x) or not len(y):return None
 rng=np.random.default_rng(13)
 return dict(real=len(x),sim=len(y),w1=float(wasserstein_distance(x,y)),ks=float(ks_2samp(x,y,method='asymp').statistic),ci=np.percentile([wasserstein_distance(rng.choice(x,len(x)),rng.choice(y,len(y))) for _ in range(200)],[2.5,97.5]).tolist())

def min_ttc(tr,rows):
 out=[]
 for e in rows:
  g=tr[e['id']]
  vals=[5.]
  for k in np.flatnonzero((g['t']>=e['t']-2)&(g['t']<=e['t']+.5))[::max(1,round(.2/np.median(np.diff(g['t']))))]:
   p=g['p'][k]
   for q in tr.values():
    if q is g or q['t'][0]>g['t'][k] or q['t'][-1]<g['t'][k]:continue
    j=np.searchsorted(q['t'],g['t'][k])
    if np.linalg.norm(p-q['p'][j])>30:continue
    def body(a,k):return box(a['p'][k],a['h'][k],a['L'],a['W']),unit(a['h'][k])*a['v'][k]
    vals.append(ttc(*body(g,k),*body(q,j)))
  out.append(min(vals))
 return out

def rollout(params):
 split,mode,seed,flow,count,auto=params
 torch.set_num_threads(1)
 site='inD' if split=='transfer' else 'rounD'
 real,demand=json.load(open('data/'+split+'.json'))
 model=load_policy(mode,seed)
 extras=[dict(id=900+i,arm=0,exit=2,start=(20+4*i)*flow,kind='truck') for i in range(count)]
 seconds=150 if count else demand[-1]['time']+35
 env=Approach(split,mode,flow,seconds,{} if mode=='default' else None,extras)
 env.reset(seed)
 traces={}
 lost=set()
 stalled=set()
 collisions=set()
 wait={}
 queue=[]
 off=[]
 roll=[]
 apron=[]
 exits={}
 danger={}
 gap_min=[]
 decel=[]
 delays=[[] for _ in range(4)]
 entry_time={}
 starts={}
 passed=set()
 while not env.done:
  actions={}
  if model is not None and env.agents:
   data=torch.from_numpy(np.stack(list(env.obs.values())))
   with torch.no_grad():actions=dict(zip(env.agents,model(data).argmax(1).tolist()))
  collisions.update(env.sim.simulation.getCollidingVehiclesIDList())
  queue.append(sum(v[2]<.5 and v[3].startswith('i') for v in env.state_map.values()))
  for i,(p,h,v,edge,l,d,b) in env.state_map.items():
   starts.setdefault(i,env.t)
   g=traces.setdefault(int(i),[])
   if edge.startswith('o'):passed.add(i)
   if edge.startswith('i') and v<.1:
    wait[i]=wait.get(i,0)+.2
    if wait[i]>30:stalled.add(i)
   else:wait[i]=0
   if not edge:lost.add(i)
   if not edge.startswith('i') and i not in entry_time:
    entry_time[i]=env.t
    if g:delays[int(g[0][4][-1])].append(max(0.,env.t-starts[i]-3.))
   if count and int(i)>=900:
    if g:
     yaw=np.arctan2(np.sin(h-g[-1][2]),np.cos(h-g[-1][2]))/.2
     roll.append(abs(yaw*v)/(.35*9.81))
    else:yaw=0.
    tractor,trailer=env.polygons(i)
    axle=p-FR*unit(h)+.575*unit(h)-7.7*unit(b)
    if edge.startswith('r') or edge.startswith(':'):
     off.append(abs(np.linalg.norm(p-1.605*unit(h))-np.linalg.norm(axle)))
     apron.append(float(np.min(np.linalg.norm(np.array(trailer.exterior.coords),axis=1))<7.9))
    if edge.startswith('o'):exits.setdefault(i,[env.t-starts[i],abs(np.rad2deg(np.arctan2(np.sin(h-b),np.cos(h-b))))])
    stop=False
    for j,q in env.state_map.items():
     if j==i or np.linalg.norm(p-q[0])>32:continue
     z=env.risk(i,j)
     key=tuple(sorted((i,j)))
     danger[key]=min(z,danger.get(key,5))
     sep=min(a.distance(c) for a in (tractor,trailer) for c in env.polygons(j))
     gap_min.append(sep)
     if sep>.1:decel.append(drac(max(0,v-q[2]),sep))
     if z<3.5 and q[3]!=edge:stop=True
    if auto:
     target=min(8.,(.7*.35*9.81*max(v,1)/max(.01,abs(yaw)))**.5)
     if edge.startswith('i') and d<15 and stop:target=0.
     env.sim.vehicle.setSpeed(i,max(0.,min(v+.3,max(v-.8,target))))
   g.append((env.t,p-l/2*unit(h)+CENTERS[site],h,v,edge,l))
  env.step(actions)
 env.close()
 def mean(x):return float(np.mean(x)) if len(x) else None
 metrics=dict(collisions=len(collisions),stalls=len(stalled),offroad=len(lost),vehicles=len(traces),queue=mean(queue),queue95=float(np.percentile(queue,95)),throughput=len(passed)*3600/env.t,delay=[mean(x) for x in delays])
 if count:
  metrics.update(ttc_conflicts=sum(t<=1.5 for t in danger.values()),min_sep=min(gap_min,default=None),max_drac=max(decel,default=None),offtracking=max(off,default=None),roll=max(roll,default=None),apron_s=sum(apron)*.2,apron_events=int(np.sum(np.diff([0]+apron)>0)),journey=mean([v[0] for v in exits.values()]),angle=mean([v[1] for v in exits.values()]),completed=len(exits))
  return metrics
 sim={}
 for i,g in traces.items():
  if len(g)<5:continue
  ts,p,h,v,edge,length=zip(*g)
  if not edge[0].startswith('i') or not edge[-1].startswith('o'):continue
  sim[i]=dict(i=i,t=np.array(ts)+({'test':18126/25,'transfer':0}[split]),p=np.array(p),v=np.array(v),h=np.array(h),L=length[0],W=2.5 if length[0]>10 else 1.8,a=int(edge[0][1]),b=int(edge[-1][1]),kind='truck' if length[0]>10 else 'car')
 rows,_=extract(site,sim,split)
 tr=pickle.load(open('data/'+site+'.pkl','rb'))
 for key in ['gap','entry','circ','forced']:
  metrics[key]=distribution([e[key] for e in real],[e[key] for e in rows])
 metrics['ttc']=distribution(min_ttc(tr,real),min_ttc(sim,rows))
 # Compare complete observed and simulated paths from the same upstream station.
 ade=[]
 fde=[]
 for e in real:
  i=e['id']
  if i not in sim:continue
  g=tr[i]
  q=sim[i]
  k=np.searchsorted(g['t'],e['t']-2.)
  j=np.argmin(np.linalg.norm(q['p']-g['p'][k],axis=1))
  if k+75>=len(g['t']) or j+15>=len(q['t']):continue
  err=np.linalg.norm(g['p'][k:k+76:5]-q['p'][j:j+16],axis=1)
  ade.append(float(err.mean()))
  fde.append(float(err[-1]))
 metrics.update(ade=bootstrap(ade),fde=bootstrap(fde))
 return metrics
if __name__=='__main__':
 torch.set_num_threads(1)
 jobs=[(s,m,k,1,0,False) for s in ('test','transfer') for m in ('default','calibrated','clone','self','svo') for k in (13,29,71)]
 jobs.extend([('test','svo',k,f,n,a) for f in (.8,2.) for n in (1,3) for a in (False,True) for k in (13,29,71)])
 with ProcessPoolExecutor(int(os.getenv('WORKERS','12'))) as pool:
  out=[]
  for args,r in zip(jobs,pool.map(rollout,jobs)):
   out.append(dict(args=args,metrics=r))
   print(args,r['vehicles'],flush=True)
   Path('results/evaluation.json').write_text(json.dumps(out,indent=1))
