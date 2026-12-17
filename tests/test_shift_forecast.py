from unittest import TestCase
from unittest.mock import patch
from types import SimpleNamespace
from glueplan.shift_forecast import command_at, forecast_shift, reservation_forecast


class Forecast(TestCase):
    def setUp(self):
        self.path=dict(time_s=[0,1,2],q7=[[0.],[2.],[0.]],events=[
            dict(start=0,end=1,phase='air',tool='a'),
            dict(start=1,end=2,phase='glue',tool='b')])
        self.fleet={'x':self.path,'y':self.path}
    def test_states(self):
        self.assertEqual(command_at(self.path,.5)['q7'][0],1.)
        self.assertTrue(command_at(self.path,1.)['glue_on'])
        self.assertEqual(command_at(self.path,1.)['tool'],'b')
        self.assertFalse(command_at(self.path,2.)['glue_on'])
    def test_no_future_history(self):
        self.assertIsNone(forecast_shift(self.fleet,('x','y'),.1,
            SimpleNamespace(model=SimpleNamespace(forecast_horizon_s=.3))))
    def test_cutoff_and_registered_tool_for_idle_arm(self):
        ranker=SimpleNamespace(model=SimpleNamespace(forecast_horizon_s=.25),
            disabled_reason=None, initial_tools={'x':'park-x','y':'park-y'},
            score_commands=lambda rows:rows)
        self.fleet['y']=dict(time_s=[0,2],q7=[[1.],[1.]],
                             events=[dict(start=0,end=2,phase='hold',tool=None)])
        self.assertIsNone(forecast_shift(self.fleet,('x','y'),.125,ranker))
        first=forecast_shift(self.fleet,('x','y'),.25,ranker)
        self.assertEqual([row['time_s'] for row in first],[0.])
        rows=forecast_shift(self.fleet,('x','y'),1.25,ranker,sample_s=.125)
        self.assertEqual([row['time_s'] for row in rows],[i/8 for i in range(1,9)])
        self.assertEqual([row['state_a']['tool_symbol'] for row in rows],['a']*7+['b'])
        self.assertEqual([row['state_a']['glue_on'] for row in rows],[False]*7+[True])
        self.assertTrue(all(row['state_b']['tool_symbol']=='park-y' for row in rows))
        self.assertTrue(all(row['state_b']['phase']=='hold' for row in rows))
        self.assertIsNone(self.fleet['y']['events'][0]['tool'])

    def test_peak_not_just_failure_time(self):
        fn=reservation_forecast(None,before_s=.5,after_s=.5)
        with patch('glueplan.shift_forecast.forecast_shift',
                   side_effect=lambda p,pair,t,*a,**kw:dict(collision_risk_score=1-abs(t-1.25))):
            self.assertEqual(fn(self.fleet,('x','y'),1.)['peak_time_s'],1.25)
