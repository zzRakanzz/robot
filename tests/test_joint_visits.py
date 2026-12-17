import itertools
import unittest
from glueplan.loop_exchange import (
    _joint_choices, _compatible_offsets, _Launch, _choose_launch, launch_choices, reserve_choices,
)
from glueplan.fleet_launch import delayed


def motion(where, delay=0.):
    events=[dict(start=0.,end=1.,phase='air',tool='s',task=where),
            dict(start=1.,end=2.,phase='glue',tool='s',task=where),
            dict(start=2.,end=3.,phase='exit',tool='s',task=where)]
    return delayed(dict(events=events,time_s=[0.,1.,2.,3.],q7=[[0.],[where],[where+1.],[0.]]),delay)


class JointModes(unittest.TestCase):
    def test_asymmetric_pair_delays_against_exact_short_grid(self):
        for n in (2,3,4,5):
            arms=list(range(n))
            room={r:1+r%3 for r in arms}
            profiles={r:[motion(r),motion(100+r)] if r%2==0 else [motion(r)]for r in arms}
            relations={}
            for a,b in itertools.combinations(arms,2):
                for i,j in itertools.product(range(len(profiles[a])),range(len(profiles[b]))):
                    relations[a,i,b,j]=sum(1<<(d+room[a]) for d in range(-room[a],room[b]+1)
                                            if (a+2*b+3*i+j+d)%5!=0)
            expected=set()
            for values in itertools.product(*[list(itertools.product(range(len(profiles[r])),range(room[r]+1)))for r in arms]):
                if all(t>0 for _,t in values):continue
                if all(relations[a,values[a][0],b,values[b][0]] & (1<<(room[a]+values[b][1]-values[a][1]))
                       for a,b in itertools.combinations(arms,2)):
                    expected.add(values)
            got=[tuple(o.values()) for o in _joint_choices(arms,profiles,1.,room,relations,0.,5000)]
            self.assertEqual(len(got),len(expected))
            self.assertEqual(set(got),expected)

    def test_two_arms_must_change_together(self):
        arms=['slow','front','other']
        variants={r:[motion(1),motion(4)]for r in arms}
        rel={(a,i,b,j):int((i,j)==(1,1) if b=='front' else j==0)
             for a,b in itertools.combinations(arms,2) for i in range(2)for j in range(2)}
        got=list(_joint_choices(arms,variants,.5,dict.fromkeys(arms,0),rel,1.,12))
        self.assertEqual(got,[dict(slow=(1,0.),front=(1,0.),other=(0,0.))])

    def test_modes_can_have_no_compatible_delay(self):
        a,b='rear','front'
        paths={a:[motion(1)],b:[motion(2)]}
        self.assertEqual(list(_joint_choices([a,b],paths,1.,{a:2,b:0},{(a,0,b,0):0},0.,8)),[])

    def test_different_visit_duration_is_rejected(self):
        p={'r':motion(1),'s':motion(2)}
        with self.assertRaises(ValueError):
            launch_choices(p,{'r':(motion(1,1.),[1])},.5,6.,0.,8,None,None,None)

    def test_rejected_relative_offset_keeps_observation_time(self):
        trace={}
        mask=_compatible_offsets([2.,1.,4.,6.],[0.,1.,5.],1,1,
                                 lambda x,y:abs(x-y),None,None,trace)
        self.assertEqual(mask,5)
        self.assertEqual(trace,{0:1})

    def test_forecast_ranks_overlap_only_at_equal_cycle(self):
        def c(gain,end=5.):return _Launch(end,gain,4.,{'x':0.,'y':1.},{}, {},((('x','y'),2.),))
        a,b,late=c(1.),c(.97),c(2.,5.01)
        best,n=_choose_launch([a,b,late],lambda p:p,lambda p,*_: .9 if p is a else .1,[],.5)
        self.assertIs(best,b)
        self.assertEqual(n,2)
        self.assertIs(_choose_launch([b,a],lambda p:p,None,[],.5)[0],a)
        self.assertIs(_choose_launch([b,a],lambda p:p,lambda *_:None,[],.5)[0],a)
        with self.assertRaises(ValueError):
            _choose_launch([b,a],lambda p:p,lambda *_:float('nan'),[],.5)

    def test_conflict_does_not_propagate_between_orders_of_same_pair(self):
        x,y=motion(1),motion(3)
        pair=('x','y')
        def c(blocks,start):
            return _Launch(4.,1.,1.,{'x':start,'y':start},{'x':x,'y':y},blocks,())
        bad=c({'x':[1]},0.)
        self.assertEqual(c({'x':[1],'z':[3]},.5).lag(pair),bad.lag(pair))
        self.assertNotEqual(c({'x':[1],'y':[2]},0.).lag(pair),bad.lag(pair))

    def test_neural_prediction_never_approves_unverified_movement(self):
        variants={'x':motion(1),'y':motion(5)}
        offer=_Launch(3.,1.,4.,{'x':0.,'y':0.},variants,{},((('x','y'),1.),))
        fleet={'paths':variants}
        result=reserve_choices(fleet,lambda rejected: [] if rejected else [offer],lambda r,q:q[0],lambda *_:0.,4.,0.,.5,12,lambda *_:0.,None)
        self.assertIs(result,fleet)


    def test_domain_reopens_without_new_geometry_queries(self):
        paths={'a':motion(1),'b':motion(4)}
        samples=[]
        search=launch_choices(paths,{},.5,4.,0.,1,
                              lambda r,q:samples.append(r),lambda *_:1.,None)
        count=len(samples)
        self.assertEqual([p.starts for p in search(set())],[{'a':0.,'b':0.}])
        # A reverse-oriented contact must only exclude that signed lag.
        cuts={(('a','b'),False,False,0.),(('b','a'),False,False,.5)}
        later=list(search(cuts))
        self.assertTrue(later)
        self.assertTrue(all(p.starts=={'a':0.,'b':.5} for p in later))
        self.assertEqual(len(samples),count)

    def test_duration_horizon_can_have_no_reachable_launch(self):
        search=launch_choices({'a':motion(1),'b':motion(2)},{},.5,2.,0.,1,None,None,None)
        self.assertEqual(list(search(set())),[])

    def test_joint_beam_keeps_each_individual_change_at_width_one(self):
        arms=['a','b','c']
        poses={r:[motion(1),motion(2)] for r in arms}
        masks={(a,i,b,j):1 for a,b in itertools.combinations(arms,2)
               for i,j in itertools.product(range(2),repeat=2)}
        choices=list(_joint_choices(arms,poses,.5,dict.fromkeys(arms,0),masks,0.,1))
        groups=[tuple(a for a,(i,t) in row.items() if i) for row in choices]
        self.assertEqual(len(set(groups)),len(groups))
        for a in arms:self.assertIn((a,),groups)
        self.assertIn(tuple(arms),groups)
