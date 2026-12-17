import unittest
from types import SimpleNamespace
from glueplan.station_fleet import simplify_air_ports
from glueplan.fleet_export import transitions


class AirPorts(unittest.TestCase):
    def setUp(self):
        self.arms={('robot',p):SimpleNamespace(mount=[[1]]) for p in 'abc'}
        self.transfer=dict(robot_id='robot',source_tool_symbol='a',tool_symbol='c',
            tool_symbols=list('abac'),time_s=[0.,1.,2.,3.],q7=[[0],[1],[2],[3]],
            glue_on=[False]*4,proposal_id='path',current_connection_verified=True,
            nozzle_selection_events=[{}, {}, {}])

    def test_identical_rigid_mount_and_speed_check(self):
        calls=[]
        def speed(*args):
            calls.append(args)
            return True
        paths,stats=simplify_air_ports([self.transfer],self.arms,speed)
        self.assertEqual(stats[0]['after'],1)
        self.assertFalse(paths[0]['current_connection_verified'])
        self.assertEqual(self.transfer['tool_symbols'],list('abac'))
        self.assertEqual(paths[0]['tool_symbols'],list('aaac'))
        self.assertIn(('robot','a',[1],[2],1.),calls)
        self.assertEqual(paths[0]['q7'],self.transfer['q7'])
        self.assertEqual(paths[0]['time_s'],self.transfer['time_s'])

    def test_do_not_change_when_velocity_or_assembly_disallows(self):
        self.assertEqual(simplify_air_ports([self.transfer],self.arms,lambda *a:False)[1],[])
        self.arms['robot','b'].mount=[[2]]
        self.assertEqual(simplify_air_ports([self.transfer],self.arms,lambda *a:True)[1],[])

    def test_terminal_selection_is_separate_event_with_gun_off(self):
        p=dict(time_s=[0.,2.,3.],q7=[[0],[1],[0]],events=[
            dict(start=0.,end=2.,phase='glue',tool='a',task='job'),
            dict(start=2.,end=3.,phase='exit',tool='a',task='job')])
        events=transitions('robot',p,'a','c')
        self.assertEqual([e['event_code'] for e in events[-3:]],
                         ['TASK_COMPLETE','NOZZLE_SELECT','EXECUTION_END'])
        self.assertTrue(all(e['time_s']==3. and not e['glue_on'] for e in events[-3:]))
        self.assertEqual(events[-1]['tool_symbol'],'c')
        self.assertFalse(any(e['event_code']=='NOZZLE_SELECT' for e in transitions('robot',p,'a','a')))
