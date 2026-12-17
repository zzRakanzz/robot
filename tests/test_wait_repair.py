import unittest
from glueplan.wait_repair import repair_waits


def path(delay, axis):
    q=[-1.,0.] if axis==0 else [0.,-1.]
    return dict(time_s=[0.,delay,delay+1.],q7=[q,q,[-v for v in q]],
                events=[dict(start=0.,end=delay,phase='wait'),
                        dict(start=delay,end=delay+1.,phase='glue')])


class Repair(unittest.TestCase):
    def test_preserve_shared_interval_and_advance_support(self):
        from glueplan.wait_repair import release_after_overlap
        def plan(x,label):
            return dict(time_s=[0.,1.,2.,5.,6.],q7=[[x],[x+.1],[x],[x],[x+.1]],
                        events=[dict(phase=p,start=a,end=b,task=k,tool='t')for p,a,b,k in [
                            ('glue',0.,1.,label),('air',1.,2.,label),('wait',2.,5.,None),
                            ('glue',5.,6.,label+'2')]])
        a,b=plan(0.,'a'),plan(10.,'b')
        b['events'][3]['phase']='exit'
        b['events'][2]['task']='reserved'
        data=dict(paths={'left':a,'right':b},report=dict(passed=True),pending=[])
        answer=release_after_overlap(data,lambda r,x:x[0],lambda x,y:abs(x-y),
                                     forecast=None,limit=6)
        self.assertAlmostEqual(answer['paths']['left']['time_s'][-1],3.03)
        self.assertEqual(answer['paths']['right'],b)
        self.assertEqual(answer['paths']['left']['events'][0],a['events'][0])
        self.assertEqual(a['time_s'][-1],6.)
        self.assertEqual(answer['execution_metrics']['simultaneous_all_s'],1.)

    def test_rejected_release_cannot_replace_verified_schedule(self):
        from glueplan.wait_repair import release_after_overlap
        a=dict(time_s=[0.,1.,3.,4.],q7=[[0.],[0.],[0.],[1.]],
               events=[dict(start=0.,end=1.,phase='glue'),dict(start=1.,end=3.,phase='wait'),
                       dict(start=3.,end=4.,phase='exit')])
        b=dict(time_s=[0.,1.,3.,4.],q7=[[1.],[1.],[1.],[2.]],
               events=[dict(start=0.,end=1.,phase='glue'),dict(start=1.,end=3.,phase='hold'),
                       dict(start=3.,end=4.,phase='exit')])
        calls=[]
        data=dict(paths={'a':a,'b':b},report=dict(passed=True),pending=[])
        answer=release_after_overlap(data,lambda r,x:x[0],lambda x,y:abs(x-y),
                                     forecast=lambda *args:calls.append(1),limit=3)
        self.assertIs(answer,data)
        self.assertGreater(len(calls),0)

    def test_recurring_pose_windows(self):
        from glueplan.wait_repair import witness_times
        import numpy as np
        p=path(3.,0)
        changes=np.array([-2.,0.,1.])
        start,end=witness_times(p,0,-1.,1.5,changes)
        self.assertEqual(start,0)
        np.testing.assert_array_equal(end,[1.,3.,4.])
        start,end=witness_times(p,0,-1.,2.5,changes)
        np.testing.assert_array_equal(start,[1.5,3.5,4.5])
        np.testing.assert_array_equal(start,end)
        start,end=witness_times(p,0,-1.,3.,changes)
        np.testing.assert_array_equal(start,[2.,4.,5.])
        self.assertEqual(end,np.inf)
        self.assertEqual(witness_times(p,None,0.,.5,changes),(.5,.5))

    def test_critical_shortening_requires_speed_and_preserves_process(self):
        import numpy as np
        from glueplan.wait_repair import compress_critical
        class Arm:
            def point_and_jacobian(self,x):
                return None,None,np.eye(2)
        p=path(2.,0)
        p['events'][0].update(phase='air',tool='t')
        p['q7'][0]=[-1.1,0.]
        args=({'A':p},{('A','t'):Arm()},1.,[1.],1.)
        self.assertIsNone(compress_critical(*args,lambda *args:False,lambda r,q:q,None))
        v=compress_critical(*args,lambda *args:True,lambda r,q:q,None)
        t=v['paths']['A']['time_s']
        self.assertLess(t[1],2.)
        self.assertAlmostEqual(t[2]-t[1],1.)
        self.assertEqual(v['paths']['A']['q7'],p['q7'])

    def test_conflict_rejected_and_duration_preserved(self):
        p={'one':path(3.,0),'two':path(.03,1)}
        logs=[]
        estimate=[]
        def score(test,pair,t):
            estimate.append(t)
            return .4
        result=repair_waits(p,{'one':0,'two':0},lambda r,q:q,
                            lambda a,b:float(sum((a-b)**2)**.5),
                            tick=.5,margin=.1,progress=logs.append,forecast=score)
        self.assertTrue(result['report']['passed'])
        self.assertTrue(any(not x['passed'] for x in logs))
        self.assertTrue(estimate)
        self.assertLess(result['report']['makespan_s'],4.)
        for r,q in result['paths'].items():
            self.assertEqual(q['q7'],p[r]['q7'])
            self.assertAlmostEqual(q['time_s'][2]-q['time_s'][1],1.)
        self.assertEqual(p['one']['time_s'],[0.,3.,4.])

    def test_cannot_modify_nonstationary_pause(self):
        p=path(2.,0)
        p['q7'][1]=[.1,0.]
        with self.assertRaises(ValueError):
            repair_waits({'r':p},{'r':0},None,None)

    def test_no_point_sample_only_acceptance(self):
        a=path(2.,0)
        b=path(.03,1)
        self.assertIsNone(repair_waits({'a':a,'b':b},{'a':0},
                           lambda r,q:q,lambda x,y:0.,tick=.5))
