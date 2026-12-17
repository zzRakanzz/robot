"""Propagate time savings on a fleet of fixed axis paths.

An arc i -> j of weight w means advance[j] <= advance[i] + w.
All weights are nonnegative, so the source distances give the greatest
simultaneously attainable advances for this set of precedence constraints.
"""
from bisect import bisect_right
from math import isfinite

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from .fleet_export import execution_summary
from .fleet_repair import _sample_peers, check_peers
from .insertions import _check_clock
from .wait_moves import _overlap


def _allowance(robot, path, duration):
    _check_clock(path)
    times=path['time_s']
    q=path['q7']
    index={t:i for i,t in enumerate(times)}
    result=np.zeros(len(times)-1)
    for event in path['events']:
        i,j=index[event['start']],index[event['end']]
        if event['phase']=='wait' and event.get('task') is None:
            if any(tuple(x)!=tuple(q[i]) for x in q[i+1:j+1]):
                raise ValueError('Wait changes axis positions')
            if j==i+1:
                result[i]=max(0.,times[j]-times[i]-.005)
        elif event['phase'] in ('air','exit','enter'):
            for k in range(i,j):
                old=times[k+1]-times[k]
                new=duration(robot,event['tool'],q[k],q[k+1],old)
                if not 0<new<=old:
                    raise ValueError('Invalid dry motion duration')
                result[k]=old-new
    return result


class AdvanceGraph:
    def __init__(self,paths,duration):
        self.paths=paths
        self.first={}
        self.nodes=1
        self.edges={}
        for r,p in paths.items():
            slack=_allowance(r,p,duration)
            self.first[r]=self.nodes
            self.edges[0,self.nodes]=0.
            for k,value in enumerate(slack,self.nodes):
                self.edges[k,k+1]=value
                self.edges[k+1,k]=0.
            self.nodes+=len(p['time_s'])
        # Motion inside every uninterrupted glue stroke has zero slack.
        # One equality inside each existing common window preserves the
        # relative times of all strokes that produced that window.
        for start,end in _overlap(p['events'] for p in paths.values()):
            middle=(start+end)/2
            ids=[self.first[r]+bisect_right(p['time_s'],middle)-1 for r,p in paths.items()]
            for node in ids[1:]:
                self.edges[ids[0],node]=self.edges[node,ids[0]]=0.

    def solve(self,limits):
        edges=self.edges.copy()
        for link,w in limits.items():
            edges[link]=min(w,edges.get(link,float('inf')))
        i,j=zip(*edges)
        matrix=csr_matrix((list(edges.values()),(i,j)),shape=(self.nodes,self.nodes))
        advance=dijkstra(matrix,indices=0)
        out={}
        for r,p in self.paths.items():
            t=p['time_s']
            first=self.first[r]
            times=(np.asarray(t)-advance[first:first+len(t)]).tolist()
            clock=dict(zip(t,times))
            out[r]=dict(p,time_s=times,events=[
                dict(e,start=clock[e['start']],end=clock[e['end']]) for e in p['events']])
        return out

    def conflict(self,trial,pair,when):
        # Locate both colliding poses on their original clocks. Constrain
        # the outside endpoints so the new bound covers both interpolants.
        states=[]
        for r in pair:
            t=trial[r]['time_s']
            original=self.paths[r]['time_s']
            k=bisect_right(t,when)-1
            h=min(len(t)-1,k+1)
            if k==h:
                local=original[k]+(when-t[k])
            else:
                fraction=(when-t[k])/(t[h]-t[k])
                local=original[k]+fraction*(original[h]-original[k])
            states.append((local,self.first[r]+k,self.first[r]+h,r))
        (a,i,_,r),(b,_,j,s)=sorted(states)
        return (i,j),(r,s),(a,b)


def _arrival(trial,graph,r,t):
    old=graph.paths[r]['time_s']
    return float(np.interp(t,old,trial[r]['time_s'])+max(0.,t-old[-1]))


def choose_bound(graph,limits,link,pair,local,forecast):
    gap=local[1]-local[0]
    options=[]
    for fraction in ((.75,.5,.25,0.) if gap>.05 else (0.,)):
        bound=fraction*gap
        candidate=graph.solve({**limits,link:bound})
        finish=max(p['time_s'][-1] for p in candidate.values())
        risk=0.
        if forecast is not None:
            u,v=(_arrival(candidate,graph,r,t) for r,t in zip(pair,local))
            for t in (u,(u+v)/2,v):
                value=forecast(candidate,pair,t)
                if value is not None:
                    if not isfinite(value) or not 0<=value<=1:
                        raise ValueError('Invalid temporal risk score')
                    risk=max(risk,value)
        options.append(dict(bound_s=bound,finish_s=finish,risk=risk,score_s=finish+gap*risk))
    return min(options,key=lambda row:row['score_s']),options


def _review(trial,pose,distance,witnesses,finish):
    for pair,times in witnesses.items():
        probe=_sample_peers({r:trial[r] for r in pair},pose,distance,.007,times[-40:])
        if not probe['passed']:
            return probe
    probe=_sample_peers(trial,pose,distance,.007,np.arange(0.,finish,.25),dense=True)
    if not probe['passed']:
        return probe
    proof=check_peers(trial,pose,distance,step=.05)
    if not proof['passed']:
        return proof
    return check_peers(trial,pose,distance,step=.005)


def advance_fleet(fleet,duration,pose,distance,*,forecast=None,limit=40,progress=None):
    """Tighten the clock only. No robot, route, station or rail identifiers."""
    if limit<=0 or fleet['pending'] or not fleet['report']['passed'] or len(fleet['paths'])<2:
        return fleet
    graph=AdvanceGraph(fleet['paths'],duration)
    limits={}
    witnesses={}
    history=[]
    old_end=max(p['time_s'][-1] for p in fleet['paths'].values())
    for attempt in range(limit):
        trial=graph.solve(limits)
        finish=max(p['time_s'][-1] for p in trial.values())
        if finish>=old_end-1.e-6:
            break
        proof=_review(trial,pose,distance,witnesses,finish)
        if proof['passed']:
            evidence=dict(saved_s=old_end-finish,repairs=history,step_s=.005)
            return dict(fleet,paths=trial,report=proof,advance_graph=evidence,
                        **execution_summary(trial))
        t=proof['time_s']
        pair=tuple(proof['pair'])
        witnesses.setdefault(pair,[]).extend([t,max(0.,t-.125),t+.125])
        link,order,local=graph.conflict(trial,pair,t)
        if limits.get(link,float('inf'))<=1.e-8:
            break
        choice,options=choose_bound(graph,limits,link,order,local,forecast)
        limits[link]=choice['bound_s']
        history.append(dict(pair=order,conflict_s=t,source_s=local,link=link,
                            bound_s=limits[link],alternatives=options))
        if progress:
            progress(dict(stage='fleet_precedence',trial=attempt+1,pair=order,
                          message=f'调整 {order[0]} 与 {order[1]} 的进出次序'))
    return fleet

