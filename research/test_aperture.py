import unittest
from types import SimpleNamespace
import numpy as np
from aperture import side_openings, window_entry, shorten, Portal


def robot(side=1):
    base = np.eye(4)
    base[:3, 3] = [1.5, side * 1.5, -.5]
    return SimpleNamespace(
        base_zero=base, mount=np.eye(4), physical_tip=np.array([1.5, 0., .1]),
        pivots=np.array([[0.,0.,0.], [.1,0.,.3], [.1,0.,1.2],
                         [.8,0.,1.4], [1.1,0.,1.4]]),
        axis_bounds=np.array([[-1.,1.]] + [[-3.,3.]] * 6), rail_sign=-1)


class WindowTests(unittest.TestCase):
    def test_different_sides(self):
        x,z=np.meshgrid(np.arange(0,3,.007),np.arange(0,1.8,.007))
        def wall(y,center):
            used = (x-center)**2 + (z-1.4)**2 > .17**2
            return np.column_stack([x[used], np.full(used.sum(),y), z[used]])
        samples=[wall(-1.,1.),wall(1.,2.)]
        for side,center in [(-1,1.), (1,2.)]:
            openings,plane=side_openings(robot(side),samples)
            self.assertEqual(len(openings),1)
            np.testing.assert_allclose(openings[0],[center,1.4,.17],atol=.02)
            self.assertAlmostEqual(plane,.8*side)

    def test_retain_bend(self):
        path=np.array([[0.,0.],[.1,.08],[.2,0.]])
        points=shorten(path,lambda q: q[1]>.02 or abs(q[0]-.1)>.03)
        np.testing.assert_equal(points,path)
        self.assertIsNone(shorten(path,lambda q:False))

    def test_no_rail_extension(self):
        calls=[]
        p=Portal(robot(),[1.,1.,.1],.8,lambda q:calls.append(q) or True)
        self.assertFalse(p.allowed(np.array([1.001]+[0.]*6)))
        self.assertEqual(calls,[])
        self.assertTrue(p.allowed(np.array([1.]+[0.]*6)))

    def test_charge_static_checks_and_distinguish_wait(self):
        calls=[]
        home=dict(time_s=[0.,1.], q7=[[0.]*7]*2,
                  events=[dict(start=0.,end=1.,phase='hold',task=None,tool=None)])
        modes=[dict(robot='A',tool='N',task='curve')]
        options=dict(arm=robot(),clearance=lambda q:calls.append(1) or -1.,
                     weights=None,budget=3)
        solver=window_entry((1.3,1.,.13),.8)
        hit=solver(home,modes,**options)
        self.assertFalse(hit['joined'])
        self.assertEqual(hit['calls'],3)
        self.assertEqual(len(calls),3)
        home['events'][0]['phase']='wait'
        self.assertIsNone(solver(home,modes,**options))
        self.assertEqual(len(calls),3)

    def test_one_tool_group(self):
        path=dict(time_s=[0.,1.], q7=[[0.]*7]*2,
                  events=[dict(start=0.,end=1.,phase='air')])
        with self.assertRaises(ValueError):
            window_entry([1.,1.,.1],.8)(path,[dict(robot='A',tool=t)for t in ('N','M')],
                                        arm=robot(),budget=12,clearance=None,weights=None)


if __name__=='__main__':
    unittest.main()
