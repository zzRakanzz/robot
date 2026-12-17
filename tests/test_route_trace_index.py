"""The online route pool keeps motion and geometry evidence, with the IK trace in one place."""
from pathlib import Path
import json
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import glueplan
backend=Path(glueplan.__file__).parent/'_engine/workspace/abb_planner_release/backend'
with patch.object(sys,'path',[str(backend),*sys.path]):
    from paper_cold_modes import allocation_mode


class RouteTraceIndexTest(unittest.TestCase):
    def test_trace_remains_available_after_scene_rekey(self):
        with TemporaryDirectory() as folder:
            source=Path(folder)/'process_modes.json'
            raw=dict(entry_source_u=.4,entry_search_domain='registered_axes',
                     point_predecessor_qp_actions=[{'source_u':.4}],local_redundancy_repairs=['release'])
            mode=dict(mode_id='generated:A',generation_metadata=raw,process={'q7':[[0]*7]},
                      static_component=dict(source_result_file=str(source),observation_ids=[2,4]))
            source.write_text(json.dumps(dict(modes=[mode])),encoding='utf-8')
            indexed=allocation_mode(mode)
            self.assertIs(allocation_mode(indexed),indexed)
            indexed['mode_id']='mode:current'
            meta=indexed['generation_metadata']
            self.assertEqual(meta,dict(entry_source_u=.4,entry_search_domain='registered_axes',
                             search_trace_mode_id='generated:A'))
            self.assertEqual(indexed['static_component'],mode['static_component'])
            self.assertEqual(indexed['process'],mode['process'])
            records=json.loads(source.read_text(encoding='utf-8'))['modes']
            self.assertEqual(next(x for x in records if x['mode_id']==meta['search_trace_mode_id']),mode)
            self.assertIn('point_predecessor_qp_actions',raw)

    def test_missing_trace_is_not_discarded(self):
        mode=dict(mode_id='custom',generation_metadata=dict(local_redundancy_repairs=[42]))
        self.assertIs(allocation_mode(mode),mode)
        with TemporaryDirectory() as folder:
            mode['static_component']=dict(source_result_file=str(Path(folder)/'process_modes.json'))
            self.assertIs(allocation_mode(mode),mode)
