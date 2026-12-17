import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
from glueplan.receiver_balance import _opportunities, _retain_dwell, _review, share_work


def path(ts,q,phases):
    return dict(time_s=ts,q7=[[x]for x in q],
                events=[dict(phase=phase,task=job,tool='tool',start=a,end=b)
                        for (phase,job),a,b in zip(phases,ts,ts[1:])])


class ReceiverBalance(unittest.TestCase):
    def setUp(self):
        self.donor=path([0.,2.,4.,8.],[0.,1.,2.,0.],
                        [('air','a'),('glue','a'),('exit','a')])
        self.other=path([0.,1.,2.],[10.,11.,10.],[('air','b'),('glue','b')])
        self.paths={'back':self.donor,'front':self.other}
        self.trip=path([0.,.5,1.,1.5],[10.,9.,8.,10.],
                       [('air','a'),('glue','a'),('exit','a')])
        self.skip=dict(path=path([0.,6.],[0.,0.],[('air',None)]),saved_s=2.,min_bound_m=.005)
        self.receive=dict(trip=self.trip,anchor=0,samples=70)
    def test_target_x_does_not_exclude_reaching_past_rail_split(self):
        def arm(x,y):
            m=np.eye(4);m[:2,3]=x,y
            return SimpleNamespace(base_zero=m)
        arms={('front','tool'):arm(-2,2),('back','tool'):arm(2,2)}
        with patch('glueplan.receiver_balance.local_entry_pools',return_value={'a':[{'score':.1,'index':0}]}) as pool:
            def options():
                return list(_opportunities(self.paths,{'a':[[1.,-1.,.1],[2.,-1.,.1]]},arms,0.,[1.]))
            self.assertEqual(options()[0][:3],('back','front','a'))
            arms['front','tool']=arm(-2,-2)
            self.assertEqual(options(),[])
            self.assertEqual(pool.call_count,1)
    def test_protect_next_overlap_without_pruning_the_busy_seed(self):
        donor=path([0.,2.,4.,6.,8.],[0.,1.,2.,3.,0.],
                   [('air','X'),('glue','X'),('air','Y'),('glue','Y')])
        other=path([0.,1.,2.,4.,5.],[10.,10.,11.,12.,10.],
                   [('air','Z'),('air','Z'),('glue','Z'),('exit','Z')])
        base=np.eye(4)
        base[1,3]=1.
        arms={(r,'tool'):SimpleNamespace(base_zero=base) for r in ('a','b')}
        pool={'X':[{'score':.01,'index':1}],'Y':[{'score':.1,'index':3}]}
        with patch('glueplan.receiver_balance.local_entry_pools',return_value=pool):
            moves=list(_opportunities({'a':donor,'b':other},{'X':[],'Y':[]},arms,0.,[1.]))
        self.assertEqual([row[2] for row in moves],['Y','X'])

    def test_dwell_preserves_path_and_dry_time(self):
        out=_retain_dwell(self.trip,2.)
        self.assertEqual(out['q7'],self.trip['q7'])
        self.assertEqual(out['time_s'],[0.,.5,2.5,3.])
        self.assertEqual(self.trip['time_s'],[0.,.5,1.,1.5])
        self.assertIs(_retain_dwell(self.trip,.2),self.trip)
    def test_accept_complete_and_reject_conflict_or_late_finish(self):
        def run(gap):
            return _review(self.paths,'back','front','a',self.skip,self.receive,
                           lambda r,q:q[0],gap)
        out,proof,change=run(lambda a,b:abs(a-b))
        self.assertEqual(proof['makespan_s'],6.)
        self.assertEqual(change['saved_s'],2.)
        self.assertEqual(change['added_s'],3.)
        self.assertEqual([e['task'] for e in out['front']['events'] if e['phase']=='glue'],['a','b'])
        self.assertIsNone(run(lambda a,b:.001))
        self.other['time_s'][-1]=7.
        self.other['events'][-1]['end']=7.
        self.assertIsNone(run(lambda a,b:abs(a-b)))
    def test_receiver_can_hold_next_reservation(self):
        ready=path([0.,1.,4.,5.],[10.,10.,10.,11.],
                   [('air','b'),('wait',None),('glue','b')])
        out,_,row=_review(dict(self.paths,front=ready),'back','front','a',self.skip,
                           self.receive,lambda r,q:q[0],lambda a,b:abs(a-b))
        self.assertEqual(out['front']['time_s'][-1],5.)
        self.assertEqual(row['wait_used_s'],3.)
        self.assertEqual(row['added_s'],3.)
        self.assertEqual(out['front']['events'][-1]['start'],4.)
        self.assertEqual(row['saved_s'],2.)
        self.assertEqual(ready['time_s'],[0.,1.,4.,5.])

    def test_prior_and_later_optional_holds_only(self):
        from glueplan.receiver_balance import _placements
        ready=path([0.,1.,2.,3.,4.],[10.,10.,10.,10.,11.],
                   [('wait',None),('air','b'),('wait',None),('glue','b')])
        plans=list(_placements(ready,self.trip,2))
        self.assertEqual(min(plan['time_s'][-1] for plan,_ in plans),4.)
        self.assertEqual(max(advance for _,advance in plans),1.)
        ready['events'][0]['task']='required'
        ready['events'][2]['phase']='hold'
        plans=list(_placements(ready,self.trip,2))
        self.assertEqual(len(plans),1)
        self.assertEqual(plans[0][0]['time_s'][-1],5.5)

    def test_choose_later_identical_visit_after_a_peer_leaves(self):
        front=path([0.,1.,2.],[10.,11.,10.],[('air','b'),('exit','b')])
        peer=path([0.,.5,1.],[7.,9.,7.],[('air','c'),('exit','c')])
        initial=dict(self.paths,front=front,peer=peer)
        out,proof,move=_review(initial,'back','front','a',self.skip,self.receive,
                               lambda r,q:q[0],lambda a,b:abs(a-b))
        self.assertTrue(proof['passed'])
        self.assertEqual(move['original_anchor_s'],0.)
        self.assertEqual(move['anchor_s'],2.)
        self.assertEqual(out['front']['time_s'][-1],5.)
        self.assertEqual(out['front']['q7'][:3],front['q7'])
        self.assertEqual(out['front']['q7'][2:],self.trip['q7'])

    def test_no_pose_tolerance_or_mid_bead_splice(self):
        from glueplan.receiver_balance import _visits
        p=path([0.,1.,2.,3.,4.],[10.,10.+1e-10,10.,11.,10.],
               [('air','a'),('glue','a'),('glue','a'),('exit','a')])
        self.assertEqual(list(_visits(p,0)),[0,4])

    def test_folded_dry_motion_moves_wait_without_moving_next_bead(self):
        from glueplan.receiver_balance import _window_legs
        carrier=path([0.,1.,4.,5.,6.,8.,9.,11.,12.],
                     [10.5,10.1,10.2,12.,12.,12.,11.8,10.3,10.4],
                     [('air','a')]*8)
        carrier['events']=[dict(phase=ph,task=k,tool='tool',start=a,end=b)
                           for ph,k,a,b in [('air','b',0.,6.),('wait',None,6.,8.),
                                            ('air','b',8.,11.),('glue','b',11.,12.)]]
        for leg in (carrier,self.trip):
            leg['q7']=[q+[0.]*6 for q in leg['q7']]
        def options(gap):
            return list(_window_legs(carrier,self.trip,lambda *args:.2,gap))
        moves=options(lambda *args:.01)
        self.assertTrue(moves)
        for leg,info in moves:
            self.assertEqual(leg['events'][-1],carrier['events'][-1])
            self.assertEqual(leg['time_s'][-1],12.)
            self.assertEqual([e['task'] for e in leg['events'] if e['phase']=='glue'],['a','b'])
            self.assertTrue(info['connection_bound_m']>=.001)
        self.assertFalse(options(lambda t,q:0. if 10.6<q[0]<11.4 else .01))
        carrier['events'][1]['task']='locked'
        self.assertFalse(options(lambda *args:.01))

    def test_no_window_without_a_rail_return(self):
        from glueplan.receiver_balance import _dry_windows
        p=path([0.,1.,2.,3.,4.,5.],[0.,1.,2.,2.,3.,4.],
               [('air','b'),('air','b'),('wait',None),('air','b'),('air','b')])
        p['events']=[dict(p['events'][0],end=2.),p['events'][2],dict(p['events'][3],end=5.)]
        self.assertFalse(list(_dry_windows(p,self.trip)))

    def test_pending_coverage_is_prioritized(self):
        data=dict(pending=['missing'])
        self.assertIs(share_work(data,{},None,None,None,None,None,None,centre_y=0.,
                                 speeds=None,limit=1,progress=None),data)

