import sys
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import glueplan
import numpy as np

backend=Path(glueplan.__file__).parent/'_engine/workspace/abb_planner_release/backend'


class ContactBridgeIntegration(unittest.TestCase):
    def drive(self,status,resume=None):
        edges=[]
        def check(a,b):
            edges.append((a,b))
            return dict(valid=status=='ok',reason=status)
        callbacks=SimpleNamespace(budget=lambda:True,limits=np.array([[-1,1]]*7),
            speeds=np.ones(7),resolution=np.array([.004]+[.01]*6),air_speed_m_s=1.,
            observe=lambda q:dict(valid=True),contact_models=lambda z:[],edge_check=check)
        start=[0.]*7
        end=[.05]+[0.]*6
        with patch.object(sys,'path',[str(backend),*sys.path]):
            from paper_air_feedback import recover_air_connection
            with patch('curve_mode_planner._air_edge_durations',return_value=[.01]):
                answer=recover_air_connection(None,[start],[end],callbacks,resume=resume)
        return answer,edges

    def test_pass_requires_publication_of_every_edge(self):
        out,edges=self.drive('ok')
        self.assertEqual(out['status'],'checked')
        self.assertEqual(len(edges),out['trials'][0]['checked_edges'])
        self.assertGreater(len(edges),1)
        self.assertEqual(edges[0][0],[0.]*7)
        self.assertEqual(edges[-1][1],[.05]+[0.]*6)

    def test_static_pass_does_not_override_edge_failure(self):
        out,edges=self.drive('collision')
        self.assertEqual(out['status'],'exhausted')
        self.assertEqual(len(edges),2)
        self.assertTrue(all(t['status']=='edge_rejected' for t in out['trials']))

    def test_budget_suspension_stops_search(self):
        out,edges=self.drive('budget_pending')
        self.assertEqual(out['status'],'pending')
        self.assertEqual(len(edges),1)
        resumed,edges=self.drive('ok',out['cursor'])
        self.assertEqual(resumed['status'],'checked')
        self.assertGreater(len(edges),1)

    def test_resume_rechecks_direction_and_rejects_missing_anchor(self):
        cursor=dict(anchor=[0.]*7,target=[.05]+[0.]*6,reverse=False)
        resumed,edges=self.drive('collision',cursor)
        self.assertEqual(len(edges),1)
        self.assertFalse(resumed['trials'][0]['reverse'])
        cursor['anchor'][0]=.4
        restarted,edges=self.drive('collision',cursor)
        self.assertEqual(len(edges),2)
        self.assertTrue(restarted['trials'][0]['reverse'])
