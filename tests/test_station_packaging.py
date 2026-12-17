"""Data-package behavior; synthetic file contents are not geometry evidence."""
from pathlib import Path
from types import SimpleNamespace
from contextlib import redirect_stdout
from hashlib import sha256
import importlib.util,io,json,tempfile,unittest
from glueplan import import_station

tool_path=Path(__file__).parents[1]/'examples/prepare_station_inputs.py'
spec=importlib.util.spec_from_file_location('station_packaging_example',tool_path)
packager=importlib.util.module_from_spec(spec);spec.loader.exec_module(packager)


class StationPackagingTests(unittest.TestCase):
    def fixture(self,root,*,missing_tool=False):
        ws=root/'workspace';station=ws/'realistic_station_20261104'
        backend=ws/'abb_planner_release/backend';inputs=backend/'shared_rail_inputs'
        def write(p,value):
            p.parent.mkdir(parents=True,exist_ok=True)
            p.write_text(json.dumps(value)if not isinstance(value,str)else value,encoding='utf-8')
        program=ws/'programs/arm.mod';write(program,'MODULE Example\nENDMODULE\n')
        task=dict(segment_id='curve',source_program_path='programs/arm.mod',
            source_sha256=sha256(program.read_bytes()).hexdigest(),
            nodes=[dict(xyz_m=[0.,0.,0.],tool_symbol='port'),
                   dict(xyz_m=[.1,0.,0.],tool_symbol=None if missing_tool else'port')])
        if missing_tool:task.pop('source_program_path')
        write(station/'source/source_station.json',dict(assets={},robots=[dict(robot_id='arm')],segments=[task]))
        for name in ('cad/manifest.json','cad/joint_model.json','cad/tool_mount.json',
                     'station_config.json','station/park_config.json'):
            write(station/name,{})
        write(station/'station/scene_manifest.json',dict(vehicle=dict(body=dict(bbox_m=[[0,0,0],[1,1,1]]))))
        for name in ('frame','chassis','doors'):
            write(ws/f'assets/car_welding/source_processed/{name}.npz','fixture-only')
        write(backend/'simulation_contract.json',{})
        write(inputs/'execution_robots.json',dict(robot_ids=['arm'],robots=dict(arm={})))
        write(inputs/'source_profile_json.json',{});write(inputs/'base_cad_manifest.json',{})
        write(inputs/'base_obj.obj','v 0 0 0\n')
        files={}
        for role,relative in [('source_profile_json','source_profile_json.json'),
            ('base_cad_manifest','base_cad_manifest.json'),('base_obj','base_obj.obj'),
            ('execution_robots_json','execution_robots.json'),
            ('joint_model_json','../../../realistic_station_20261104/cad/joint_model.json'),
            ('tool_mount_json','../../../realistic_station_20261104/cad/tool_mount.json')]:
            files[role]=dict(file=relative,sha256=sha256((inputs/relative).read_bytes()).hexdigest())
        write(inputs/'input_manifest.json',dict(files=files))
        scene=root/'station.glb';write(scene,'fixture-only')
        return SimpleNamespace(workspace=str(ws),scene=str(scene),output=str(root/'package'),
            station_id='test_station',vehicle_id='test_vehicle',name='Test',revision='1',all_robots=False)

    def test_no_optional_pvc_package_has_both_entrypoints_and_no_acceptance(self):
        with tempfile.TemporaryDirectory()as directory:
            args=self.fixture(Path(directory))
            with redirect_stdout(io.StringIO()):packager.prepare(args)
            output=Path(args.output)
            self.assertTrue((output/'station_manifest.json').is_file())
            self.assertTrue((output/'station.json').is_file())
            self.assertTrue((output/'workspace/programs/arm.mod').is_file())
            self.assertFalse((output/'workspace/abb_planner_release/backend/shared_verified_batches').exists())
            self.assertFalse(import_station(output).validate()['geometry_verified'])

    def test_missing_tool_without_registered_program_is_reported(self):
        with tempfile.TemporaryDirectory()as directory:
            args=self.fixture(Path(directory),missing_tool=True)
            with self.assertRaisesRegex(ValueError,'missing tool labels and no registered RAPID'):
                packager.prepare(args)


if __name__=='__main__':unittest.main()
