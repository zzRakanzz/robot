import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
from glueplan.receiver_balance import (_idle_slots, _wrap_trip, _move_wait, _tail_options, fill_idle)
from glueplan.fleet_repair import check_peers


def leg(t,q,phases):
    return dict(time_s=t,q7=[[v] for v in q],events=[
        dict(start=a,end=b,phase=kind,tool='tip',task=job)
        for a,b,(kind,job) in zip(t,t[1:],phases)])


def arm(offset,axis,low,high):
    base=np.eye(4)
    base[:2,3]=offset
    return SimpleNamespace(base_zero=base,axis_bounds=[[low,high]],
                           point_and_jacobian=lambda q:(None,None,np.array([[axis],[0],[0]])))


class IdleTransferTest(unittest.TestCase):
    def setUp(self):
        self.front=leg([0.,1.,5.,6.,7.],[10.,11.,11.,12.,10.],
                       [('air',None),('wait',None),('glue','b'),('exit','b')])
        self.rear=leg([0.,8.,9.,12.],[0.,1.,2.,0.],[('air','a'),('glue','a'),('exit','a')])
        self.trip=leg([0.,.5,1.5,2.],[11.,12.,13.,11.],[('air','a'),('glue','a'),('exit','a')])
        self.paths={'rear':self.rear,'front':self.front}
        self.arms={('front','tip'):arm((1.,1.),-1,0,3),('rear','tip'):arm((0.,1.),1,0,3)}
        self.geometry=(lambda r,q:q[0],lambda x,y:abs(x-y))

    def test_only_free_stationary_holds_are_spent(self):
        self.assertEqual(list(_idle_slots(self.front,self.trip,np.array([1.]))),[(1,1,4.)])
        self.front['events'][1]['task']='b'
        self.assertFalse(list(_idle_slots(self.front,self.trip,np.array([1.]))))

    def test_new_anchor_must_qualify_both_directions(self):
        self.trip["q7"]=[v+[0.]*6 for v in self.trip["q7"]]
        dry=lambda t,x,y: .2 if x[0]>y[0] else None
        clear=lambda t,x:.02
        self.assertIsNone(_wrap_trip(self.trip,[11.1]+[0.]*6,4.,dry,clear)[0])
        joined,checks=_wrap_trip(self.trip,[11.1]+[0.]*6,4.,lambda *args:.2,clear)
        self.assertEqual(len(checks),2)
        self.assertEqual(joined['q7'][0],joined['q7'][-1])
        self.assertAlmostEqual(joined['time_s'][-1],2.4)
        self.assertEqual(joined['events'][1]['start'],.7)
        self.assertEqual(self.trip['events'][1]['start'],.5)

    def test_move_peer_wait_keeps_both_glue_clocks(self):
        p=leg([0.,2.,6.,7.,8.],[1.,0.,0.,1.,2.],
              [('air',None),('wait',None),('air',None),('glue','b')])
        q=leg([0.,3.,4.,5.,8.],[-1.,-1.,0.,-1.,-1.],
              [('air',None),('glue','a'),('exit','a'),('wait',None)])
        paths={'a':q,'b':p}
        proof=check_peers(paths,*self.geometry)
        self.assertFalse(proof['passed'])
        calls=[]
        def score(test,pair,t):
            calls.append(t)
            return .1
        moved,row=next(_move_wait(paths,proof,'a',*self.geometry,score))
        self.assertTrue(calls)
        self.assertEqual(row['robot'],'b')
        self.assertTrue(check_peers(moved,*self.geometry,step=.005)['passed'])
        self.assertEqual(moved['b']['events'][-1],p['events'][-1])
        self.assertEqual(moved['a'],q)
        self.assertEqual(p['time_s'][2],6.)
        p['events'][1]['task']='b'
        self.assertFalse(list(_move_wait(paths,proof,'a',*self.geometry,score)))

    def test_opposite_bank_policy_survives_reassignment(self):
        with patch('glueplan.receiver_balance.local_entry_pools',return_value={'a':[1]}):
            def run():return list(_tail_options(self.paths,{'a':[]},self.arms,0.,[1.],1))
            self.assertEqual(run()[0][:2],('rear','front'))
            self.arms['front','tip'].base_zero[1,3]=-1
            self.assertEqual(run(),[])

    def test_dense_rejection_retains_full_original(self):
        data=dict(paths=self.paths,pending=[],report={'passed':True})
        recovered=dict(stage='static_pass',trip=self.trip,samples=45,anchor=1)
        cut=dict(path=leg([0.,10.],[0.,0.],[('air',None)]),saved_s=2.,min_bound_m=.02)
        args=(data,{'a':[],'b':[]},self.arms,None,None,None,*self.geometry)
        def solve():return fill_idle(*args,centre_y=0.,speeds=np.array([1.]),limit=2,progress=lambda d:None)
        with patch('glueplan.receiver_balance.local_entry_pools',return_value={'a':[{'tool':'tip'}]}), \
             patch('glueplan.receiver_balance.recover_trip',return_value=recovered), \
             patch('glueplan.receiver_balance.bypass_stroke',return_value=cut):
            with patch('glueplan.receiver_balance.check_peers',return_value={'passed':False}) as full:
                self.assertIs(solve(),data)
                self.assertEqual(full.call_args.kwargs['step'],.005)
            out=solve()
            self.assertEqual(out['receiver_transfers'][0]['task'],'a')
            self.assertEqual(out['paths']['front']['time_s'][-1],7.)
            self.assertEqual(out['execution_metrics']['makespan_s'],10.)
            self.assertEqual(self.rear['time_s'][-1],12.)
