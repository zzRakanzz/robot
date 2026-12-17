"""Separate the contribution of visit order to endpoint gaps from motion time."""
from pathlib import Path
import csv
import json
import math
import sys

import glueplan
sys.path.insert(0, str(Path(glueplan.__file__).resolve().parent / "_training"))
from transfers import circuit


def data(file):
    return json.loads(Path(file).read_bytes())


def orders(source,clock):
    tasks={v['segment_id']:v for v in source['segments']}
    seq={r:[e['task'] for e in p['events'] if e['phase']=='glue']for r,p in clock['paths'].items()}
    if sorted(k for v in seq.values()for k in v)!=sorted(tasks):
        raise ValueError('Need every task exactly once on the common clock')
    human={r:[v['segment_id']for v in sorted(tasks.values(),key=lambda z:z['line_start'])
              if v['source_robot_id']==r]for r in seq}
    if sorted(k for v in human.values()for k in v)!=sorted(tasks):raise ValueError('Different arm set')

    def gap(i,j):
        return math.dist(tasks[i]['nodes'][-1]['xyz_m'],tasks[j]['nodes'][0]['xyz_m'])

    def free(items):
        # Identity order only determines indexing, never a solver hint.
        names=[None,*sorted(items)]
        w={(i,j):gap(x,y) if i and j else 0. for i,x in enumerate(names)
           for j,y in enumerate(names) if i!=j}
        if len(items)<=1:return list(items)
        order=circuit(w)
        if order is None:raise RuntimeError('No order returned')
        return [names[i]for i in order[1:-1]]

    result=[]
    common={k for r in seq for k in set(seq[r])&set(human[r])}
    for label,keep in [('all',set(tasks)),('unchanged_owner',common)]:
        for group,plan in [('source_order',human),('reviewed_order',seq),
                           ('source_arms_reordered',human),('reviewed_arms_reordered',seq)]:
            for r,names in plan.items():
                subset=[k for k in names if k in keep]
                if group.endswith('_reordered'):subset=free(subset)
                for i,k in enumerate(subset):
                    result.append([label,group,r,i+1,k,gap(subset[i-1],k)if i else 0.])
    return result


if __name__=='__main__':
    result=orders(data(sys.argv[1]),data(sys.argv[2]))
    with Path(sys.argv[3]).open('w',encoding='utf-8-sig',newline='')as f:
        out=csv.writer(f)
        out.writerow(['subset','order','arm','position','task','incoming_endpoint_gap_m'])
        out.writerows(result)
    for key in sorted({tuple(row[:2])for row in result}):
        part=[v for v in result if tuple(v[:2])==key]
        print(key,len(part),sum(v[-1]for v in part))
