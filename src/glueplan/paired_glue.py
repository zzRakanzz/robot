"""Joint clock proposals preserving already shared dispensing intervals."""
from itertools import combinations
from .align_glue import intersections,shifted
from .fleet_repair import check_peers,_sample_peers
import numpy as np


def pairs(paths):
    old=list(intersections(paths))
    span=max(p['time_s'][-1] for p in paths.values())
    def blocks(p):
        events=p['events']
        holds=[i for i,e in enumerate(events) if e['phase']=='wait']
        for i,j in zip(holds,holds[1:]+[len(events)]):
            a=events[i]['end']
            b=events[j-1]['end']
            if any(x<b and y>a for x,y in old):
                continue
            high=(span-b if j==len(events) else events[j]['end']-events[j]['start']-.002)
            low=events[i]['start']-a+.002
            if low>0 or high<0:
                continue
            for e in events[i+1:j]:
                if e['phase']=='glue':
                    yield i,j,e['start'],e['end'],low,high
    groups={r:list(blocks(p))for r,p in paths.items()}
    for r,s in combinations(paths,2):
        others={k:p for k,p in paths.items() if k not in (r,s)}
        if not others:
            continue
        for a,b in intersections(others):
            if any(x<b and y>a for x,y in old):
                continue
            for i,j,u,v,l,h in groups[r]:
                if u+l>=b or v+h<=a:
                    continue
                for m,n,x,y,f,g in groups[s]:
                    left=max(a,u+l,x+f)
                    right=min(b,v+h,y+g)
                    length=min(v-u,y-x,right-left)
                    if length<.01:
                        continue
                    for start in {left,right-length,(left+right-length)/2}:
                        def offset(p,q,low,high):
                            return min(min(start-p,high),max(start+length-q,low,0.))
                        dr,ds=offset(u,v,l,h),offset(x,y,f,g)
                        if min(abs(dr),abs(ds))<1e-6:
                            continue
                        yield dict(length=length,time=start+length/2,changes={
                            r:dict(left=i,right=j,shift_s=dr),s:dict(left=m,right=n,shift_s=ds)})


def synchronize(paths,pose,distance,*,predict=None,limit=12,progress=None):
    old=sum(b-a for a,b in intersections(paths))
    def cost(c):
        return -round(c['length'],6),sum(abs(x['shift_s']) for x in c['changes'].values())
    seen=set()
    pool=[]
    for c in sorted(pairs(paths),key=cost):
        changes=c['changes']
        key=tuple((r,x['left'],round(x['shift_s'],3)) for r,x in changes.items())
        if key in seen:continue
        seen.add(key)
        test=dict(paths)
        for r,x in changes.items():
            test[r]=shifted(paths[r],x)
        c['gain_s']=sum(b-a for a,b in intersections(test))-old
        if c['gain_s']<=1e-6:continue
        report=_sample_peers(test,pose,distance,.007,[c['time']])
        if not report['passed']:
            if progress:progress(dict(c,stage='core',conflict=report))
            continue
        risks=[]
        if predict:
            for pair in combinations(paths,2):
                if changes.keys().isdisjoint(pair):continue
                z=predict(test,pair,c['time'])
                if z is not None:risks.append(z)
        c['risk']=max(risks,default=None)
        pool.append((c,test))
        if len(pool)>=limit:break
    for c,test in sorted(pool,key=lambda row:-row[0]['gain_s']*(1-(row[0]['risk'] or 0.))):
        changes=c['changes']
        start=min(paths[r]['events'][x['left']]['start']for r,x in changes.items())
        stop=max(max(test[r]['events'][x['right']-1]['end'],paths[r]['events'][x['right']-1]['end'])for r,x in changes.items())
        report=_sample_peers(test,pose,distance,.007,np.arange(start,stop,.2))
        if report['passed']:
            report=check_peers(test,pose,distance)
        if progress:progress(dict(c,stage='joint',result=report))
        if report['passed']:
            return dict(paths=test,report=report,alignment=c)
    return None
