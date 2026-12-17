import csv
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from glueplan.api import _publish_station_export, InputError
from glueplan._engine.workspace.abb_planner_release.backend import current_path_export as export


class TestStationExport(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        self.source = self.root / 'exports' / ('a' * 32)
        self.source.mkdir(parents=True)
        self.out = self.root / 'delivery'
        self.out.mkdir()
        files = []
        for name in ('A.csv','B.csv'):
            p = self.source / name
            p.write_bytes(b'new')
            files.append(dict(path=str(p),name=name,bytes=3))
        self.data = dict(export_directory=str(self.source),files=files)

    def publish(self):
        return _publish_station_export(self.data, self.root, self.out)

    @unittest.skipUnless(__import__('os').name=='nt','Windows path convention')
    def test_worker_extended_drive_path(self):
        if not self.source.drive.endswith(':'):
            self.skipTest('Local drive required')
        prefix='\\\\?\\'
        self.data['export_directory']=prefix+str(self.source)
        for row in self.data['files']:
            row['path']=prefix+row['path']
        self.assertEqual(len(self.publish()['files']),2)

    def test_wrong_export_root_keeps_worker_files(self):
        other=self.root/'unrelated'
        (other/'exports').mkdir(parents=True)
        with self.assertRaises(InputError):
            _publish_station_export(self.data,other,self.out)
        self.assertTrue(self.source.is_dir())
        self.assertFalse(list(self.out.iterdir()))

    def test_move_private_worker_files(self):
        info = self.publish()
        self.assertFalse(self.source.exists())
        for row in info['files']:
            self.assertEqual(Path(row['path']).read_bytes(),b'new')

    def test_copy_when_separate_drives(self):
        with patch.object(Path,'hardlink_to',side_effect=OSError('volume')):
            self.publish()
        self.assertFalse(self.source.exists())
        self.assertEqual((self.out/'B.csv').read_bytes(),b'new')

    def test_existing_output_is_untouched(self):
        (self.out/'B.csv').write_bytes(b'keep')
        with self.assertRaises(InputError):
            self.publish()
        self.assertEqual((self.out/'B.csv').read_bytes(),b'keep')
        self.assertFalse((self.out/'A.csv').exists())
        self.assertFalse(self.source.exists())

    def test_unknown_files_block_cleanup(self):
        (self.source/'user.csv').touch()
        with self.assertRaises(InputError):
            self.publish()
        self.assertEqual(len(list(self.source.iterdir())),3)

    def test_order_and_global_ids(self):
        tables = {k+'.csv':io.StringIO(newline='') for k in ('全部','A','B')}
        def row(robot, basis, kind, seq=''):
            return dict(robot_id=robot,time_s=1.0,sample_basis=basis,row_type=kind,
                        event_description_zh='数据,含"引号"\n第二行',source_sequence=seq)
        points = [row('A','phase_end','endpoint'),row('B','phase_start','endpoint')]
        events = [row('B','explicit_event','event',2),row('A','explicit_event','event',3)]
        self.assertEqual(export._write_tables(tables,('A','B'),'.csv',points,events),4)
        def read(k):
            text = tables[k+'.csv'].getvalue()
            self.assertTrue(text.startswith('\ufeff') and text.endswith('\r\n'))
            return list(csv.DictReader(io.StringIO(text[1:])))
        all_rows = read('全部')
        self.assertEqual([r['robot_id'] for r in all_rows],list('ABAB'))
        self.assertEqual(read('A'),all_rows[::2])
        self.assertEqual(read('B'),all_rows[1::2])
        self.assertEqual([r['sequence'] for r in read('B')],['2','4'])

