"""Direct Python entry for the packaged, same-structure four-ABB station.

Use the complete packaged runtime and code tree. This source module is not an
installed wheel, an arbitrary-robot adapter, or a controller interface. A process
binds to one station workspace; use another process to select another station.
No in-process cancellation or parallel calls are provided.
"""
from copy import deepcopy
import json
from pathlib import Path


class PlannerSession:
    """Serial calls to the real worker dispatcher, without the JSONL transport."""

    def __init__(self, workspace, results_dir):
        # worker's imports do not load a model. initialize_registry establishes
        # the explicit input root before Registry/Station load station models.
        import worker
        self._worker = worker
        self.workspace = Path(workspace).resolve()
        self.results_dir = Path(results_dir).resolve()
        self._busy = False
        self._registry = worker.initialize_registry(self.workspace, self.results_dir)
        # Resolve the real Station and validate its source files now, not later
        # by returning a fixed demonstration record.
        self.catalog()

    def _call(self, request, progress=None):
        if self._busy:
            raise RuntimeError('This session is already executing a request')
        if progress is not None and not callable(progress):
            raise TypeError('progress must be callable or None')
        self._busy = True
        try:
            callback = progress if progress is not None else (lambda _: None)
            return self._worker.execute_request(self._registry, deepcopy(request), callback)
        finally:
            self._busy = False

    def catalog(self):
        """Load the current station, algorithms, constraints and evidence scope."""
        return self._call(dict(action='catalog', process_reference='source_command'))

    def allocate(self, task_ids, *, planning_algorithm_id='paper_closed_loop_shared',
                 settings=None, progress=None):
        """Run real reachability-first assignment; not the legacy allocate action.

        Its result may explicitly reuse a matching verified incumbent. Inspect
        the returned assignment_source, pending scope and acceptance fields.
        """
        if isinstance(task_ids, (str, bytes)):
            raise TypeError('task_ids must be an iterable of task identifiers')
        tasks = list(task_ids)
        if not tasks or any(not isinstance(task, str) for task in tasks):
            raise ValueError('Select at least one task identifier')
        if settings is not None and not isinstance(settings, dict):
            raise TypeError('settings must be a dict or None')
        catalog = self.catalog()
        spec = next((row for row in catalog['paper_planning_algorithms']
                     if row['id'] == planning_algorithm_id and row.get('enabled') is True), None)
        if spec is None:
            raise ValueError('Select an enabled current paper planning algorithm')
        chosen_settings = deepcopy(spec['settings'])
        if settings is not None:
            chosen_settings.update(settings)
        request = dict(action='paper_plan', algorithm_id='paper_closed_loop_shared',
            planning_algorithm_id=planning_algorithm_id, process_reference='source_command',
            execution_domain='virtual_tcp_route_simulation', scenario_id=catalog['scenario_id'],
            planning_profile_id=catalog['active_station_profile']['profile_id'],
            constraint=deepcopy(spec['constraint']), settings=chosen_settings, seam_ids=tasks)
        return self._call(request, progress)

    @staticmethod
    def _result_request(result, action):
        if not isinstance(result, dict) or result.get('schema') != 'paper_closed_loop_shared_result/v1':
            raise ValueError('Use an actual paper allocation/continuation result')
        if result.get('algorithm_id') != 'paper_closed_loop_shared':
            raise ValueError('The result is not from the paper planning entry')
        return dict(action=action, algorithm_id=result['algorithm_id'],
            planning_algorithm_id=result['planning_algorithm_id'], process_reference='source_command',
            execution_domain='virtual_tcp_route_simulation', scenario_id=result['scenario_id'],
            planning_profile_id=result['planning_profile_id'], constraint=deepcopy(result['constraint']),
            settings=deepcopy(result['settings']), seam_ids=list(result['requested_task_ids']),
            paper_run_id=result['run_id'], assignment_id=result['assignment_id'])

    def continue_plan(self, result, *, progress=None):
        """Continue its actual pending search and common-time verification.

        Use the newly returned result for the next call: feedback reassignment
        can produce a successor run. A pending result is not an unreachable
        verdict. The existing internal budgets are soft, not a hard timeout.
        """
        return self._call(self._result_request(result, 'paper_continue'), progress)

    def optimize_cycle(self, result, *, progress=None):
        """Run the existing cycle optimization on its verified candidate set."""
        request = self._result_request(result, 'paper_optimize_cycle')
        if result['planning_algorithm_id'] != 'paper_closed_loop_shared':
            raise ValueError('Cycle optimization is not enabled for this planning algorithm')
        if result.get('covered_count', 0) <= 0 or not (result.get('verified_incumbent') or
                (result.get('accepted') is True and result.get('joint_verified') is True
                 and result.get('replay_ready') is True)):
            raise ValueError('Obtain a current verified schedule before cycle optimization')
        return self._call(request, progress)

    def export_result(self, result):
        """Materialize the original files and return absolute paths and sizes.

        Full common-time events are supplied only for an actual jointly verified
        replay-ready result. Otherwise the original candidate export is retained.
        """
        return self._call(self._result_request(result, 'paper_export'))


def load_station(station_manifest, results_dir):
    """Load the same station manifest selected by the desktop application.

    station_manifest is a runtime_asset_references.json file. Its workspace_root
    is resolved relative to that file, exactly as in the desktop application.
    It selects data only; Python and algorithm code come from this installation.
    results_dir is an explicit writable output directory.
    A different workspace after this process is bound raises an error; no
    environment hot-switch, module reload, fallback station or fixed example is
    used. This first source API does not unpack archives or convert source CAD.
    """
    path = Path(station_manifest).resolve()
    manifest = json.loads(path.read_text(encoding='utf-8-sig'))
    if not isinstance(manifest, dict):
        raise ValueError('Station manifest must be a JSON object')
    workspace_root = manifest.get('workspace_root')
    if not isinstance(workspace_root, str) or not workspace_root.strip():
        raise ValueError('Station manifest must provide workspace_root')
    if manifest.get('runnable') is False or manifest.get('artifact_kind') == 'design_example':
        raise ValueError('This station manifest is a design example, not an executable station input')
    workspace = (path.parent / workspace_root).resolve()
    import os
    os.environ['ABB_STATION_MANIFEST'] = str(path)
    return PlannerSession(workspace, results_dir)
