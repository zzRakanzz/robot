import unittest
from glueplan.fleet_chains import candidate_chains


class Chains(unittest.TestCase):
    def setUp(self):
        op=dict(task_id='x',mode_id='m',transfer=dict(path_id='in'))
        self.master=dict(robot_chains={'A':[op],'B':[]},
                         pending_final_exits=[dict(robot_id='A',path_id='out')])
        self.initial={'A':[0],'B':[10]}
        self.modes=[dict(robot_id='A',task_id='x',mode_id='m',current_numeric_pass=True,
                         body_self_verified=True,tool_symbol='v',
                         process=dict(q7=[[2],[3]],time_s=[0,1]))]
        inbound=dict(robot_id='A',q7=[[0],[1],[2]],time_s=[0,1,2],proposal_id='in',
            tool_symbols=['u','v','v'],glue_on=[False]*3,current_connection_verified=False,
            nozzle_selection_events=[dict(time_s=1,gun_on=False,q7=[1],from_tool='u',to_tool='v')])
        self.air=[inbound,dict(inbound,q7=[[3],[2],[0]],proposal_id='out',current_connection_verified=True)]
        self.air[1]['nozzle_selection_events']=[dict(time_s=1,gun_on=False,q7=[2],from_tool='u',to_tool='v')]

    def build(self):
        return candidate_chains(self.master,self.modes,self.air,self.initial)

    def test_initial_hold_is_only_an_anchor_not_coverage(self):
        master=dict(robot_chains={'A':[],'B':[]},pending_final_exits=[])
        for horizon in (None,0.,float('nan')):
            with self.assertRaises(ValueError):
                candidate_chains(master,[],[],self.initial,idle_horizon=horizon)
        chains=candidate_chains(master,[],[],self.initial,idle_horizon=.3)
        self.assertFalse(chains['joint_verified'])
        for r,p in chains['paths'].items():
            self.assertEqual(p['q7'],[self.initial[r]]*2)
            self.assertEqual(p['events'],[dict(task=None,phase='hold',tool=None,start=0.,end=.3)])
        with self.assertRaises(ValueError):
            candidate_chains(master,[],self.air,self.initial,idle_horizon=.3)

    def test_align(self):
        x=self.build()
        self.assertEqual(x['pending_connections'],['in'])
        self.assertFalse(x['joint_verified'])
        self.assertEqual([e['time_s']for e in x['source_selections']],[1,4])
        self.assertEqual(x['paths']['B']['time_s'],[0,5])
        self.assertEqual(x['paths']['A']['q7'],[[0],[1],[2],[3],[2],[0]])

    def test_discontinuity(self):
        self.modes[0]['process']['q7'][0]=[7]
        with self.assertRaises(ValueError):
            self.build()

    def test_wrong_gun_state(self):
        self.air[0]['nozzle_selection_events'][0]['gun_on']=True
        with self.assertRaises(ValueError):
            self.build()
