"""New product-only transport of externally admitted complete source commands.

Does not impersonate the full archive loader or create geometry evidence.
The unchanged PublishedVerifiedBatchStore is the authority before and after use.
"""
from dataclasses import dataclass
from pathlib import Path
from hashlib import sha256
import json

from shared_verified_publication import PublishedVerifiedBatchStore
from shared_verified_batch import fingerprint, local_file, require
from shared_rail_station_profile import ROBOTS
from whole_route_assignment import (CommandSegment, CheckedSegment, ProcessingMode,
    AirConnection, RobotTerminal, start_node, terminal_node)

SCHEMA = 'product_admitted_whole_route_transport/v1'
CORE = {
    'whole_route_assignment.py':'a1add22d0318f5214ca02bf16372fce0f780a5cd708028b88ffbf23e30d6b952',
    'shared_route_master.py':'a73e573d1cae0e918ed0d075f713051cfcaee68206eaade870ec59cc964b2b9b',
    'shared_route_common_time.py':'938106ccd73881023c108a4a81d2387cf5971392f2862b1f90c9b5cdf95126a9',
    'shared_rail_station_profile.py':'3221b9242fa33ec6a5bcf1354b5e833528d7170d86f7200c548596b9fa1aa780',
}

def file_sha(path):
    with Path(path).open('rb') as f:
        return sha256(f.read()).hexdigest()

def implementations():
    for name, expected in CORE.items():
        require(file_sha(Path(__file__).with_name(name)) == expected, '论文求解核心实现已改变：'+name)
    return dict(CORE, product_transport=file_sha(__file__))

def _initials(scenario, scope, source_sha):
    # Re-run the existing actual initial-evidence gate; no new oracle is created.
    from station_scenario import StationScenario
    folder = Path(__file__).with_name('shared_initial_evidence')
    evidence = StationScenario.load_initial_evidence(scenario.profile, folder)
    require(evidence == scenario.initial_evidence, '当前初态证据改变')
    manifest = json.loads((folder/'input_manifest.json').read_text('utf-8'))
    reg = json.loads((folder/'registration.json').read_text('utf-8'))
    verifier = reg['runtime_dependencies']['pairwise_self_source_oracle.py']
    require(reg['source573_sha256'] == source_sha, '初态与完整路线源不一致')
    hashes = {n: row['sha256'] for n, row in manifest['files'].items()}
    terminals, edges = [], []
    for rid in ROBOTS:
        raw = json.loads((folder/(rid+'_initial.json')).read_text('utf-8'))
        q = scenario.profile.initial_q7(rid)
        tool = scenario.profile.to_dict()['robots'][rid]['source_initial_tool_symbol']
        command = CommandSegment((q,), (0.,), (tool,), (False,), 'hold')
        def segment(owner):
            return CheckedSegment.from_verified_receipt(command, dict(
                schema='whole_route_segment_geometry/v1', status='passed',
                single_arm_body_self_verified=True, body_offset_cases=3, scene_time_invariant=True,
                profile_id=scenario.profile.profile_id, scene_scope_sha256=scope,
                source_verifier_sha256=verifier, source_manifest_sha256=source_sha,
                robot_id=rid, owner_id=owner, command_sha256=command.command_sha256,
                checked_node_indices=[0], checked_interval_indices=[], raw_report=raw,
                transport_adapter_sha256=file_sha(__file__), transport_schema=SCHEMA,
                input_artifact_sha256=hashes, constant_state_static_scene_extension=True,
                observed_duration_s=0., complete_route_verified=False, joint_schedule_verified=False))
        terminals.append(RobotTerminal(rid, q, tool, segment('@terminal_hold:'+rid)))
        owner = 'product_initial_idle:'+rid+':'+fingerprint(hashes)[:24]
        edges.append(AirConnection(owner,rid,start_node(rid),terminal_node(rid),'verified',segment(owner),True))
    return tuple(terminals), tuple(edges), verifier, fingerprint(dict(evidence=evidence,hashes=hashes))

@dataclass(frozen=True)
class ProductModePool:
    modes: tuple
    connections: tuple
    terminals: tuple
    allowed_verifiers: frozenset
    manifest: dict
    docs: dict
    batch_id: str
    store: object
    binding: dict
    initial_binding: str

    def assert_current(self):
        require(implementations() == self.binding, '论文实现改变')
        manifest, _ = self.store.load(self.batch_id)
        require(manifest == self.manifest, '完整路线包改变')
        _, _, _, initial = _initials(self.store.scenario,
            manifest['physical_scene_scope_sha256'], manifest['source_manifest_sha256'])
        require(initial == self.initial_binding, '初态绑定改变')

def load_product_pool(scenario):
    binding = implementations()
    store = PublishedVerifiedBatchStore(scenario)
    choices = store.catalog()
    require(bool(choices), '没有外部准入的完整路线')
    # Route pool selection is explicit, independent from later temporal evidence reuse.
    chosen = min(choices, key=lambda c:(-c['covered_count'],c['makespan_s'],c['batch_id']))
    batch_id = chosen['batch_id']
    manifest, docs = store.load(batch_id)
    require(manifest['schema']=='verified_shared_temporal_multi_cycle_package/v2', '论文模式池需要完整多任务准入包')
    modes, edges = [], []
    for cycle in manifest['cycles']:
        row = docs[cycle['roles']['admission']]
        require(row['task_id']==cycle['task_id'] and row['robot_id']==cycle['robot_id'], '模式任务归属改变')
        phase_segments = {}
        for phase, record in row['segments'].items():
            value=record['commands']
            cmd=CommandSegment(tuple(map(tuple,value['q7'])),tuple(value['time_s']),
                tuple(value['tool_symbols']),tuple(value['glue_on']),value['phase'])
            require(cmd.command_sha256==record['command_sha256'], '原完整指令改变')
            receipt=dict(record['receipt_metadata'])
            receipt['raw_report']=dict(record['report_reference'],schema='product_complete_phase_reference/v1',
                source_admission_sha256=manifest['files'][cycle['roles']['admission']]['sha256'],
                packet_batch_id=batch_id, original_full_archive_retained=True,
                full_archive_audit_reexecuted_by_product=False)
            receipt.update(transport_adapter_sha256=file_sha(__file__),transport_schema=SCHEMA,
                original_full_audit_adapter_sha256=row['full_audit_adapter_sha256'])
            phase_segments[phase]=CheckedSegment.from_verified_receipt(cmd,receipt)
        require(set(phase_segments)=={'approach','process','exit'}, '缺完整三个阶段')
        mode=ProcessingMode(row['mode_id'],row['task_id'],row['robot_id'],phase_segments['process'])
        modes.append(mode)
        for phase in ('approach','exit'):
            e=row['connections'][phase]
            edges.append(AirConnection(e['connection_id'],e['robot_id'],e['source'],e['target'],
                e['status'],phase_segments[phase],e['static_hold']))
    terminals,idle,verifier,initial=_initials(scenario,manifest['physical_scene_scope_sha256'],manifest['source_manifest_sha256'])
    pool=ProductModePool(tuple(modes),tuple(edges)+idle,terminals,
        frozenset([verifier,*manifest['single_verifier_sha256']]),manifest,docs,batch_id,store,binding,initial)
    pool.assert_current()
    return pool
