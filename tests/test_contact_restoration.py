"""A corrected point is a proposal; it must re-enter the full geometry check."""
from unittest import TestCase
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
from scipy.optimize import minimize
from glueplan._engine.workspace.abb_planner_release.backend import nonlinear_contact_step as search


class ContactRestorationTest(TestCase):
    def solve(self, constrained):
        # Reproduce a stopped first solve just beyond 0.5 mm. Only the
        # secondary constrained projection is solved by SciPy in this test.
        q=np.array([.0005004,0.,0.,.001])
        def solve(*args,**kwargs):
            if len(args[1])==5:
                return SimpleNamespace(x=np.r_[q,0.],nit=48,success=False,status=9,message='limit')
            return minimize(*args,**kwargs)
        def tip(x):return x[:3],np.eye(3,4)
        row=[1.,0.,0.,0.] if constrained else [0.,0.,0.,1.]
        with patch.object(search,'minimize',solve):
            return search.nonlinear_contact_step(tip,np.zeros(3),np.zeros(4),np.ones(4),q,
                -np.ones(4),np.ones(4),[row],[.0005004 if constrained else .001])

    def test_projection_preserves_contact_and_does_not_accept_physical_state(self):
        r=self.solve(False)
        self.assertTrue(r['contact_projection']['applied'])
        self.assertLess(r['position_error_m'],.0005)
        self.assertGreaterEqual(r['model_constraint_margin_m'],-1e-8)
        self.assertFalse(r['physical_state_accepted'])
        self.assertTrue(r['real_geometry_check_required'])

    def test_conflicting_contact_cannot_be_relaxed_by_projection(self):
        r=self.solve(True)
        self.assertFalse(r['contact_projection']['applied'])
        self.assertEqual(r['status'],'local_nonlinear_contact_step_unsolved')
        self.assertEqual(r['model_slack_after_m'],0.)

