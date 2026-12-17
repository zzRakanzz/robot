"""Automatic reallocation of idle time at native gun-off nodes."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

import glueplan

B = Path(glueplan.__file__).parent/'_engine/workspace/abb_planner_release/backend'
with patch.object(sys, 'path', [str(B), *sys.path]):
    import sdk_split_windows as split
    from compose_current_execution import compose_execution
    from sdk_exchange_search import _order_events, _concurrency
    from sdk_tail_evidence import _events


def example(names=('a','b','c','d'),scale=1.):
    stations={r:dict(source_initial_tool_symbol='jet') for r in names}
    profile=SimpleNamespace(profile_id='sample',to_dict=lambda:dict(robots=stations),
                            initial_q7=lambda r:[float(names.index(r))]+[0.]*6)
    starts={r:scale for r in names}
    waits={}
    components=dict(robot_chains={},final_exits=[],assignment_id='source',run_id='sample')
    for j,r in enumerate(names):
        line=components['robot_chains'][r]=[]
        t=1.
        q=profile.initial_q7(r)
        seq=([(3,4),(7,11),(20,21)] if j==0 else
             [(4,5),(9,13),(21,22)] if j==1 else [(9,13)])
        for i,(left,right) in enumerate(seq):
            delay=0.
            task=f'{r}_{i}'
            if j<2 and i==2:
                delay=4.
                waits[r]={f'air:{r}:{task}':{'1':scale*delay}}
            dt=scale*(left-t-delay)
            tip=[q[0],.01*(i+1),*q[2:]]
            air=dict(q7=[q,tip,q],time_s=[0.,dt/2,dt],tool_symbol='jet')
            line.append(dict(task_id=task,tool_symbol='jet',mode_id=task,incoming_air_path=air,
                             process=dict(q7=[q,q],time_s=[0.,scale*(right-left)])))
            t=right
        components['final_exits'].append(dict(robot_id=r,path=dict(q7=[q,q],time_s=[0.,scale],tool_symbol='jet')))
    raw=compose_execution(components,[],profile,events_only=True,start_delays_s=starts,air_node_waits_s=waits)
    spans,ends,_,_=_order_events(raw)
    nodes=_events(dict(original_events=raw['original_events']),names)
    return nodes,spans,starts,waits,components,profile,ends


def motion(events):
    return [(x['seam_id'],x['q7'],x['event_code'],x['tool_symbol'],x['glue_on']) for x in events
            if x['event_code'] in ('PATH_SAMPLE','DISPENSE_ON','DISPENSE_OFF','EXECUTION_END')]


class SplitWindowTests(unittest.TestCase):
    def test_command_history_across_rosters_and_time_scales(self):
        for names,scale in [(('x','p','t'),.8),(('a','b','c','d'),1.),
                            (('far','up','E','D','other'),1.25)]:
            with self.subTest(size=len(names)),patch.object(sys,'path',[str(B),*sys.path]):
                nodes,spans,starts,waits,components,profile,ends=example(names,scale)
                original=deepcopy((nodes,spans,starts,waits))
                proposals,sites=split.split_proposals(nodes,spans,starts,waits)
                self.assertTrue(proposals)
                p=proposals[0]
                self.assertAlmostEqual(p['processing_overlap'][len(names)],4*scale)
                ctrl,add=split.controls_for(p,sites,starts,waits)
                self.assertTrue(add)
                for where in split.locations(add):
                    edited=split.variant(ctrl,add,where)
                    raw=compose_execution(components,[],profile,events_only=True,**edited)
                    current,finish,_,_=_order_events(raw)
                    history=_events(dict(original_events=raw['original_events']),names)
                    for r in names:
                        self.assertAlmostEqual(finish[r],ends[r])
                        self.assertEqual(motion(nodes[r]),motion(history[r]))
                    for k,seconds in _concurrency(current,{}).items():
                        self.assertAlmostEqual(seconds,p['processing_overlap'][k])
                self.assertEqual((nodes,spans,starts,waits),original)

    def test_protected_order_or_empty_chain(self):
        nodes,spans,starts,waits,*_=example()
        offers,_=split.split_proposals(nodes,spans,starts,waits,precedences=[('a_2','a_1')])
        self.assertFalse(offers)
        more=split.split_proposals(dict(nodes,extra=[]),dict(spans,extra=[]),starts,waits)[0]
        self.assertTrue(more)
        self.assertNotIn('extra',more[0]['offsets'])
        self.assertFalse(split.split_proposals(nodes,spans,starts,waits,precedences=[('absent','b_1')])[0])
        self.assertFalse(split.split_proposals(nodes,spans,starts,waits,deadline_s=0.)[0])

    def test_establish_first_overlap(self):
        for n in (3,4,5):
            spans={'west':[(.5,3.5),(20.,21.)],'east':[(6.5,9.5),(22.,23.)]}
            spans.update({str(i):[(2.,8.)] for i in range(n-2)})
            nodes={}
            waits={}
            for r,times in spans.items():
                nodes[r]=[]
                for i,(start,end) in enumerate(times):
                    owner=f'air:{r}:{i}'
                    task=f'{r}_{i}'
                    nodes[r].extend([dict(event_code='PATH_SAMPLE',operation_index=i,robot_id=r,glue_on=False,
                        time_s=start-.1,air_source_node_index=0,air_owner_id=owner),
                        dict(event_code='DISPENSE_START',operation_index=i,seam_id=task,time_s=start),
                        dict(event_code='DISPENSE_END',operation_index=i,seam_id=task,time_s=end)])
                    if i==1:
                        waits[r]={owner:{'0':4.}}
            self.assertEqual(_concurrency(spans,{})[n],0.)
            plans,sites=split.split_proposals(nodes,spans,{'east':4.},waits)
            self.assertTrue(plans)
            self.assertEqual(plans[0]['processing_overlap'][n],3.)
            self.assertIsNotNone(split.controls_for(plans[0],sites,{'east':4.},waits))

    def test_no_later_credit_or_missing_air_node(self):
        nodes,spans,starts,waits,*_=example()
        self.assertFalse(split.split_proposals(nodes,spans,starts,{})[0])
        plans,sites=split.split_proposals(nodes,spans,starts,waits)
        sites['a'][1]=[]
        self.assertIsNone(split.controls_for(plans[0],sites,starts,waits))
        bad=dict(offsets=dict(a=[0.,100.,0.]))
        self.assertIsNone(split.controls_for(bad,sites,starts,waits))

    def test_forecast_cannot_bypass_contact_and_budget(self):
        nodes,spans,starts,waits,comp,profile,_=example()
        plans,sites=split.split_proposals(nodes,spans,starts,waits)
        ranking=SimpleNamespace(windows=0,proposals=0,ranking_wall_s=0.,describe=None,
            model=SimpleNamespace(forecast_horizon_s=.3,predict=lambda *args,**kwargs:dict(collision_risk_score=.01)),
            _normalizer=lambda *args:{})
        def oracle(a,pose,b,other):
            return dict(status='conflict' if pose['air_source_node_index']==1 else 'clear',lower_bound_m=0.)
        args=(plans[0],sites,starts,waits,comp,profile,ranking,oracle)
        with patch.object(sys,'path',[str(B),*sys.path]):
            self.assertIsNone(split.select_split_site(*args,0.))
            revised,log=split.select_split_site(*args,float('inf'))
        self.assertGreater(ranking.windows,0)
        self.assertIn('witness',log[0]['options'][0])
        self.assertNotEqual(log[0]['selected'],0)
        self.assertNotIn('1',revised['air_node_waits_s']['a']['air:a:a_1'])


if __name__=='__main__':
    unittest.main()

