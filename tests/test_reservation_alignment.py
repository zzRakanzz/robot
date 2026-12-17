import unittest
from itertools import combinations_with_replacement
import numpy as np
from glueplan.reservation_alignment import align, active, propose, align_motion_group
from glueplan.clock_realization import realize, realize_clock
from test_clock_margin import make_arm
from glueplan.reservation_alignment import refine_chain, idle_excursions, reservation_ranges


class PeerMotionTest(unittest.TestCase):
    def test_peer_enters_between_local_knots(self):
        from glueplan.reservation_alignment import first_reserved_conflict, fit_idle_slot
        def separation(t):
            return .0065 + abs(t-1.012)
        def check(start):
            return first_reserved_conflict(start, [0., .025],
                {'peer':[0.,1.012,2.]}, lambda key,t,abs_t:separation(abs_t),
                clearance_m=.007)
        self.assertTrue(all(separation(t)>=.007 for t in (1.,1.025)))
        plan = fit_idle_slot([1.,1.0001,1.055], check,
            lambda start,peer,local:separation(start+local)<.007)
        self.assertEqual(plan['start'],1.055)
        self.assertEqual(len(plan['skipped']),1)
        self.assertAlmostEqual(plan['conflicts'][0][1],.012)

    def test_first_hit_across_peers_and_hold(self):
        from glueplan.reservation_alignment import first_reserved_conflict
        def gaps(peer,t,absolute):
            self.assertLessEqual(np.diff(absolute).max(),.05000001)
            return np.where(t >= {'a':.3,'b':.08}[peer],0.,.007)
        hit=first_reserved_conflict(0.,[0.,1.],{'a':[0.,.08],'b':[0.]},gaps,
                                    clearance_m=.007)
        self.assertEqual(hit,('b',.08))

    def test_bad_gap_is_not_a_pass(self):
        from glueplan.reservation_alignment import first_reserved_conflict
        for bad in ([np.nan],np.nan,[]):
            with self.assertRaises(ValueError):
                first_reserved_conflict(0.,[0.,.01],{'a':[0.]},lambda *a:bad,
                                        clearance_m=.007)


class ReservationRangesTest(unittest.TestCase):
    def test_derive_from_motion_without_template_identifiers(self):
        fleet={0:dict(vehicle_side='L',rail_region=9), 1:dict(vehicle_side='R',rail_region=9),
               2:dict(vehicle_side='R',rail_region=10)}
        windows={0:(1,10),1:(4,12),2:(4,12)}
        runs={0:[('a',2,3),('b',6,7),('c',8,9)],
              1:[('d',5,7.5),('e',8,8.5),('f',11,12)],2:[('g',5,9)]}
        got=reservation_ranges(fleet,windows,runs)
        self.assertEqual(len(got),1)
        self.assertEqual(got[0]['motion_s'],(4,10))
        self.assertEqual(got[0]['active_s'],[(6,7),(8,8.5)])
        self.assertEqual(got[0]['anchors'],{0:('a','c'),1:('d','f')})
        fleet[1]['vehicle_side']='L'
        self.assertEqual(reservation_ranges(fleet,windows,runs),[])

    def test_no_simultaneous_process_or_bad_clock(self):
        fleet={k:dict(vehicle_side=k,rail_region='A')for k in ('l','r')}
        windows={'l':(0,3),'r':(0,4)}
        runs={'l':[('x',0,1)],'r':[('y',1,3)]}
        self.assertEqual(reservation_ranges(fleet,windows,runs),[])
        runs['l'].append(('z',.5,2))
        with self.assertRaises(ValueError):reservation_ranges(fleet,windows,runs)


class ChainRepairTest(unittest.TestCase):
    def test_repair_forbidden_directed_edge(self):
        graph={('p','b'):(2,.4),('b','a'):(1,.05),('a','q'):(1,.2)}
        got=refine_chain('p',['a','b'],'q',graph)
        self.assertEqual(got['sequence'],['b','a'])
        self.assertEqual(got['air_s'],4.)
        self.assertAlmostEqual(got['rail_m'],.65)
        self.assertFalse(got['accepted'] or got['joint_verified'])
        self.assertIsNone(refine_chain('q',['a','b'],'p',graph))

    def test_weight_selects_less_rail_without_dropping_tasks(self):
        graph={(0,1):(2,1),(1,2):(2,1),(2,0):(2,1),
               (0,2):(2,.1),(2,1):(3,.1),(1,0):(2,.1)}
        self.assertEqual(refine_chain(0,[2,1],0,graph)['sequence'],[1,2])
        self.assertEqual(refine_chain(0,[1,2],0,graph,rail_s_per_m=1.)['sequence'],[2,1])

    def test_reject_duplicate_tasks_or_nonfinite_cost(self):
        with self.assertRaises(ValueError):refine_chain(1,[2,2],3,{})
        with self.assertRaises(ValueError):refine_chain(1,[2],3,{(1,2):(float('nan'),1.)})

    def test_holds_preserve_process_and_tool_changes(self):
        axes=[[4.,0.],[4.,1.],[4.,0.],[5.,2.],[4.,0.]]
        opts=idle_excursions(axes,[0,0,1,0,0],['a']*5,rail_index=1)
        self.assertEqual(opts,[(0,2,2.)])
        self.assertEqual(idle_excursions(axes,[0]*5,['a','b','a','c','a'],rail_index=1),[])
        self.assertEqual(idle_excursions(axes,[0]*5,['a']*5,rail_index=1)[0],(0,4,6.))

    def test_near_return_is_not_identical(self):
        self.assertEqual(idle_excursions([[0,1],[1,2],[0,1.00001]],[0]*3,[0]*3),[])
        with self.assertRaises(ValueError):idle_excursions([[0],[1]],[0],[0,0])


class GroupShiftTest(unittest.TestCase):
    def setUp(self):
        self.windows = dict(x=(-6, 6), y=(-3, 4), z=(-2, 5))
        self.process = dict(x=[(-1, 1)], y=[(1, 3)], z=[(1, 3)])

    def test_shift_two_together(self):
        r = align_motion_group(self.windows, self.process, ['y', 'z'])
        self.assertEqual(r['shifts_s'], dict(x=0, y=-2, z=-2))
        self.assertEqual(r['overlap_s'][3], 2)
        self.assertEqual(r['finish_s'], 6)
        self.assertFalse(r['joint_verified'])
        self.assertFalse(r['accepted'])

    def test_geometry_feedback_removes_peak(self):
        r = align_motion_group(self.windows, self.process, ['y', 'z'],
                               forbidden=[(-2.5, -1.5)])
        self.assertEqual(r['overlap_s'][3], 1.5)
        self.assertIn(r['shifts_s']['z'], (-2.5, -1.5))
        self.assertIsNone(align_motion_group(self.windows, self.process, ['y', 'z'],
                                            forbidden=[(-4., 2.)]))

    def test_idle_tie_stays(self):
        p = dict(self.process, y=[], z=[])
        self.assertFalse(any(align_motion_group(self.windows, p, ['y', 'z'])['shifts_s'].values()))

    def test_no_crossing_horizon(self):
        w = dict(self.windows, y=(-3.5, 4))
        r = align_motion_group(w, self.process, ['y', 'z'], forbidden=[(-3., -1.)])
        self.assertGreaterEqual(r['shifts_s']['y'], -2.5)
        self.assertLessEqual(r['finish_s'], 6)

    def test_invalid_group_or_processing(self):
        for group in ([], ['unknown'], list(self.windows)):
            with self.assertRaises(ValueError):
                align_motion_group(self.windows, self.process, group)
        with self.assertRaises(ValueError):
            align_motion_group(self.windows, dict(self.process, y=[(3, 5)]), ['y'])


class ReservationAlignmentTest(unittest.TestCase):
    def test_front_and_rear(self):
        free={'C':[(1,2),(3,4)],'D':[(1,2),(3,4)]}
        peers={'A':[(2,3),(7,8)],'B':[(2,3),(7,8)]}
        s=propose(free,peers,[0,2.5],motion_end=4,deadline=8,min_dwell=0.)
        self.assertEqual(s['dwell_s'],[1,3])
        self.assertEqual(s['overlap_s'][4],2)
        self.assertFalse(s['accepted'] or s['joint_verified'])

    def test_geometry_feedback(self):
        y=propose({'x':[(1,2)]},{'y':[(2,3)]},[0],motion_end=2,deadline=5,
                  forbidden={0:[(0.5,1.4)]})
        self.assertAlmostEqual(y['group_return_s'],3.4)
        self.assertIsNone(align({'x':[(1,2)]},{'y':[(2,3)]},[0],3,forbidden={0:[(-1,4)]}))

    def test_protect_whole_processes(self):
        for times in ([(1,4)],[(2,3),(1,2)],[(1,2.5),(2,3)]):
            with self.assertRaises(ValueError):
                align({'X':times},{'Y':[(0,1)]},[0,2],6)
        with self.assertRaises(ValueError):
            align({'X':[(0,1)]},{'X':[(1,2)]},[0],6)

    def test_random_integer_oracle(self):
        rng=np.random.default_rng(877)
        for n in (2,3,4,6):
            for _ in range(12):
                free={j:[(v,v+1)for v in [int(a+rng.integers(0,2))for a in (0,3,6)]]for j in range(n-1)}
                peers={'fixed':[(v,v+2)for v in [int(a+rng.integers(0,2))for a in (1,5,9)]]}
                def score(delays):
                    spans={k:[(a+x,b+x)for x,(a,b)in zip(delays,rows)]for k,rows in free.items()}
                    runs=list(active({**peers,**spans}))
                    return tuple(sum(b-a for a,b,c in runs if c>=h)for h in range(n,1,-1))
                choice=align(free,peers,[0,3,6],4,floor=0)
                self.assertEqual(score(choice),max(score(row)for row in combinations_with_replacement(range(5),3)))

    def test_ulp_recovery(self):
        t=np.array([0.,200.,200.001,200.1])
        dt=np.diff(t);dt[1]=np.nextafter(dt[1],np.inf)
        with self.assertRaises(ValueError):realize(t,dt,max_extension_s=0.)
        u=realize(t,dt,max_extension_s=1e-10)
        self.assertGreater(u[2],t[2])
        self.assertTrue(np.all(np.diff(u)>=dt))
        self.assertGreater(u[-1],t[-1])
        dt[-1]-=.01
        self.assertEqual(realize(t,dt,max_extension_s=1.e-10)[-1],t[-1])

    def test_reject_true_overspeed(self):
        t=np.array([0.,1.,2.])
        q=np.array([[0.,0.,0.],[.1,0.,0.],[.7,0.,0.]])
        args=(t,{'r':q},{'r':[0,0,0]},{'r':[False,True,False]},{'r':{0:make_arm()}},
              {'r':dict(axis_speeds=[1.,1.,1.],air_m_s=1.,dispense_m_s=.3)})
        with self.assertRaises(ValueError):realize_clock(*args,max_extension_s=1.e-8)
        q[-1,0]=.39
        np.testing.assert_array_equal(realize_clock(*args,max_extension_s=1.e-8),t)

