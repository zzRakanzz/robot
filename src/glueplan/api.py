"""Public session API. A session owns its station and isolated engine process."""
import csv
import hashlib
from math import isfinite
import json
from pathlib import Path
import shutil
import re

from .station import StationInput, import_station, InputError, require_cold_inputs
from .process import StationBackend
from .candidates import CandidateBackend
from .air_graph import advancing_pivot


def solver_fingerprint():
    """Identify solver code, engine configuration and trained policies independently of install location."""
    root = Path(__file__).parent
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*"), key=lambda p: p.as_posix()):
        if path.suffix not in {".py", ".json", ".npz"} or not path.is_file():
            continue
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def _route_gaps(result):
    """Classify gaps before joint review using the latest geometry, not the prior queue."""
    layer=result.get('layered_route_scope') or {}
    if 'body_self_component_task_ids' not in layer or 'unresolved_task_ids' not in result:
        return None
    missing=set(result['unresolved_task_ids'])
    ready=set(layer['body_self_component_task_ids'])
    return dict(along=sorted(missing-ready),entry_exit=sorted(missing & ready))


def _search_scope(gaps, selected):
    """Distinguish queue position from an unresolved process or transfer."""
    if gaps is None:
        return None
    along=set(gaps['along'])
    return dict(not_yet_selected=sorted(along-selected),
                selected_along_pending=sorted(along & selected),
                entry_exit_pending=list(gaps['entry_exit']))


def _prefer_fleet(candidate, retained):
    """Compare cycle times only on identical verified task sets."""
    if retained is None or candidate['verified_count']!=retained['verified_count']:
        return retained is None or candidate['verified_count']>retained['verified_count']
    if set(candidate['pending'])!=set(retained['pending']):
        return False
    def cost(row):
        clock=row['execution_metrics']
        return (clock['makespan_s'],sum(arm['rail_travel_m'] for arm in clock['robots'].values()),
                -clock['simultaneous_all_s'])
    return cost(candidate)<cost(retained)


def _check_plane(y):
    if y is not None and (type(y) not in (float,int) or not isfinite(y)):
        raise InputError('reflection_plane_y_m must be a finite world coordinate in metres')


def station_plane(workspace, override):
    """An explicit experiment setting takes precedence over the registered body plane."""
    from .station import read_json, inside
    if override is None:
        path=inside(workspace,'realistic_station_20261104/station_config.json')
        if path.is_file():
            override=read_json(path).get('reflection_plane_y_m')
    _check_plane(override)
    return override


def _publish_station_export(data, results_dir, destination):
    """Transfer the worker's private export, retaining one copy per successful call."""
    source = Path(data["export_directory"]).resolve()
    if (not re.fullmatch("[0-9a-f]{32}", source.name) or
            not source.parent.is_dir() or not (results_dir / "exports").is_dir() or
            not source.parent.samefile(results_dir / "exports")):
        raise InputError("Unexpected station export directory")
    rows = data["files"]
    if any(Path(row["name"]).name != row["name"] for row in rows):
        raise InputError("Unexpected station export name")
    paths = {source / row["name"] for row in rows}
    if (not rows or len(paths) != len(rows) or set(source.iterdir()) != paths or
            any(p.parent != source or p.is_symlink() or not p.is_file() for p in paths) or
            any(Path(r["path"]).resolve() != source / r["name"] for r in rows)):
        raise InputError("Unexpected station export contents")
    files = []
    created = []
    try:
        for row in rows:
            path = source / row["name"]
            target = destination / row["name"]
            try:
                target.hardlink_to(path)
                created.append(target)
            except FileExistsError:
                raise InputError("Export destination already contains " + target.name) from None
            except OSError:
                # Different drives or a filesystem without hard links.
                with path.open("rb") as src, target.open("xb") as dst:
                    created.append(target)
                    shutil.copyfileobj(src, dst, length=1024 * 1024)
            files.append(dict(row, path=str(target)))
    except BaseException:
        for target in created:
            target.unlink(missing_ok=True)
        raise
    finally:
        for file in paths:
            file.unlink()
        source.rmdir()
    return dict(data, files=files, export_directory=str(destination), controller_certified=False)


class Planner:
    def __init__(self, station, *, results_dir, python_executable=None, dependency_paths=()):
        self.station = station if isinstance(station, StationInput) else import_station(station)
        self.results_dir = Path(results_dir).resolve()
        self.backend = (StationBackend(self.station, results_dir, python_executable=python_executable,
                                      dependency_paths=dependency_paths)
                        if self.station.backend == "abb_station" else CandidateBackend(self.station))
        self._catalog = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        if isinstance(self.backend, StationBackend):
            self.backend.close()

    def validate(self, *, load_backend=False, **options):
        result = self.station.validate()
        if isinstance(self.backend, CandidateBackend):
            result["model"] = self.backend.validate()
        elif load_backend:
            result["catalog"] = self.catalog(**options)
        return result

    def catalog(self, **options):
        if not isinstance(self.backend, StationBackend):
            return self.backend.problem
        self._catalog = self.backend.request("catalog", {"process_reference": "source_command"}, **options)
        return self._catalog

    def _request(self, **values):
        c = self._catalog or self.catalog()
        method = next(m for m in c["paper_planning_algorithms"] if m["id"] == "paper_closed_loop_shared")
        return dict(process_reference="source_command", execution_domain="virtual_tcp_route_simulation",
            algorithm_id="paper_closed_loop_shared", planning_algorithm_id="paper_closed_loop_shared",
            scenario_id=c["scenario_id"], planning_profile_id=c["planning_profile_id"],
            constraint=method["constraint"], settings=method["settings"], **values)

    def reuse_searches(self, prior_runs, *, recovered_pools=()):
        """Seed a fresh ABB result directory from trusted (results_dir, run_id) searches.

        Read only locally generated geometry candidates for the current scene.
        recovered_pools accepts trusted local recovery reports for this station.
        No allocation, failure history or multi-robot schedule is transferred.
        """
        if not isinstance(self.backend, StationBackend):
            raise InputError("Route search reuse needs an ABB station workspace")
        from .route_pool import prepare_route_pool
        return prepare_route_pool(self.results_dir, self._catalog or self.catalog(), prior_runs,
                                  recovered_pools=recovered_pools)

    def allocate(self, seam_ids=None, *, settings=None, use_motion_shapes=True, **options):
        if type(use_motion_shapes) is not bool:
            raise InputError("use_motion_shapes must be boolean")
        if isinstance(self.backend, CandidateBackend):
            return self.backend.allocate(seam_ids=seam_ids, **options)
        c = self._catalog or self.catalog()
        tasks = seam_ids if seam_ids is not None else [s["seam_id"] for s in c["seams"]
            if s.get("kind") != "supplementary" and not s.get("supplementary")
            and s.get("planning_disposition") not in ("deferred", "excluded")]
        request = self._request(seam_ids=tasks,use_motion_shapes=use_motion_shapes)
        if settings:
            request["settings"] = dict(request["settings"], **settings)
        return self.backend.request("paper_plan", request, **options)

    def plan(self, allocation, *, fleet_pending=(), **options):
        if isinstance(self.backend, CandidateBackend):
            return self.backend.plan(allocation)
        request = self._request(paper_run_id=allocation["run_id"], assignment_id=allocation["assignment_id"],
                                seam_ids=allocation["requested_task_ids"])
        request["settings"] = allocation["settings"]
        request["use_motion_shapes"]=allocation["relative_motion_recovery_summary"]["configured"]
        request["planning_algorithm_id"] = allocation["planning_algorithm_id"]
        if fleet_pending:
            request["fleet_pending"]=sorted(fleet_pending)
        return self.backend.request("paper_continue", request, **options)

    def verify(self, result, **options):
        """Run the integrated geometric/timed gate, retaining actual saved progress.

        ABB generation and verification are intentionally coupled; this is a
        continuation call, not an offline relabelling of a returned dictionary.
        """
        if isinstance(self.backend, CandidateBackend):
            return self.backend.verify(result, **options)
        return self.plan(result, **options)

    def solve_fleet(self, seam_ids=None, *, planning_calls=None, settings=None, use_motion_shapes=False,
                    connection_limit=None, max_trials=32, launch_step_s=5., entry_budget=None,
                    progress=None, timeout_s=None, reflection_plane_y_m=None, resume=False, continue_on_plateau=None):
        """Cold allocation, motion planning, recovery and fleet scheduling.

        With no call cap, allocate once and budget two passes each for
        strokes and their connections. Resume uses the saved cumulative cap.
        Only joint verification of the entire requested set means complete.
        """
        automatic=planning_calls is None
        if continue_on_plateau is None:continue_on_plateau=automatic
        if entry_budget is None:entry_budget=12000 if automatic else 0
        if type(continue_on_plateau) is not bool:
            raise InputError("continue_on_plateau must be boolean")
        reviewed=-1
        pending_turn=set()
        retained=None
        if not isinstance(self.backend, StationBackend):
            raise InputError("Fleet solving requires a registered ABB station")
        reflection_plane_y_m=station_plane(self.station.workspace,reflection_plane_y_m)
        if not automatic and (type(planning_calls) is not int or planning_calls<1):
            raise InputError("planning_calls must be a positive integer")
        if type(entry_budget) is not int or entry_budget<0:
            raise InputError("entry_budget must be a nonnegative integer")
        if type(resume) is not bool:
            raise InputError("resume must be boolean")
        checkpoint=self.results_dir/'fleet_checkpoint.json'
        journal=self.results_dir/'cold_steps.jsonl'
        history=hashlib.sha256()
        offset=0
        if not resume and self.results_dir.exists() and any(self.results_dir.iterdir()):
            raise InputError("Cold solving requires an empty results directory")
        require_cold_inputs(self.station,self.results_dir)
        from . import __version__
        tasks=None if seam_ids is None else list(seam_ids)
        config=dict(continue_on_plateau=continue_on_plateau,station=self.station.identity,sdk=__version__,solver_sha256=solver_fingerprint(),tasks=tasks,
                    settings=settings or {},use_motion_shapes=use_motion_shapes,
                    reflection_plane_y_m=reflection_plane_y_m,connection_limit=connection_limit,
                    launch_step_s=launch_step_s,max_trials=max_trials,entry_budget=entry_budget)
        config=json.loads(json.dumps(config,allow_nan=False))
        recovery_job=hashlib.sha256(json.dumps(config,sort_keys=True,allow_nan=False).encode()).hexdigest()
        options=dict(progress=progress,timeout_s=timeout_s)
        selected_tasks=set()
        def save_checkpoint(step,result,line):
            state=dict(reviewed=reviewed,pending_turn=sorted(pending_turn),config=config,calls=step,planning_limit=planning_calls,result=result,best=best,stalled=stalled,
                       layers=sorted(layers),transition=transition,offset=offset,
                       retained=retained,last_line=line,journal_sha256=history.hexdigest())
            tmp=checkpoint.with_suffix('.tmp')
            with tmp.open('w',encoding='utf-8') as f:
                json.dump(state,f,ensure_ascii=False,allow_nan=False)
            tmp.replace(checkpoint)
        def record_step(step,result):
            nonlocal offset
            # A continuation can overwrite the same run_id. Capture this request now.
            neural=result.get('neural_inference_summary') or {}
            strategy=neural.get('mode_strategy') or {}
            air=neural.get('air_action_graph') or {}
            temporal=neural.get('temporal_reservation') or {}
            move=result.get('repair_task_selection') or {}
            shape=result.get('relative_motion_recovery_summary') or {}
            row=dict(call=step,run_id=result.get('run_id'),covered=result['covered_count'],
                     selected_task=move.get('selected_task_id'),layer=move.get('attempted_layer'),
                     geometry_queries=result.get('repair_geometry_queries_this_call'),
                     shared_tool_direction_forwards=strategy.get('shared_model_forward_calls'),
                     air_inferences=air.get('inference_calls'),
                     temporal_forwards=temporal.get('model_forward_calls'),
                     use_motion_shapes=shape.get('configured'),relative_shape_proposals=shape.get('proposal_calls'))
            row.update(status=result.get('status'),joint_verified=result.get('joint_verified'),
                       fleet_priority=move.get('fleet_priority',False),
                       covered_task_ids=result.get('covered_task_ids'),connection_rounds=[])
            row['pre_review_gaps']=_route_gaps(result)
            if row['selected_task'] is not None:
                selected_tasks.add(row['selected_task'])
            row['search_scope']=_search_scope(row['pre_review_gaps'],selected_tasks)
            if move.get('policy')=='online_connection_rank/v2':
                probe=move.get('probe_region') or {}
                count=len(move['first_attempt_samples'])
                scored=move['first_scored_candidates']
                row['online_rank']=dict(labels=count,scored=scored,
                    prior_choice=probe.get('prior_choice'),score=probe.get('first_score'),
                    changed=bool(scored and probe and probe['task']!=probe['prior_choice']))
            feedback=result.get('air_connection_feedback') or {}
            for attempt in feedback.get('rounds') or ([feedback] if feedback else []):
                row['connection_rounds'].append({k:attempt[k] for k in (
                    'target_task_id','robot_id','tool_symbol','source_mode_id','near_end_priority_used',
                    'component_service_min_before','target_component_task_ids','aperture_pivot',
                    'graph_added_edge_count','initial_connected_task_gain','newly_connected_task_ids',
                    'geometry_queries','status') if k in attempt})
            # Commit the decision and its exact log line together. A stopped
            # writer can finish the last append without re-running planning.
            line=json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n'
            encoded=line.encode('utf-8')
            history.update(encoded)
            offset+=len(encoded)
            save_checkpoint(step,result,line)
            with journal.open('ab') as log:
                log.write(encoded)
            if progress:
                progress(dict(stage='fleet_coverage',call=step,completed=result['covered_count'],
                              total=len(result['requested_task_ids']),task_id=row['selected_task'],
                              layer=row['layer'],status=result.get('status'),stalled_calls=stalled,
                              pre_review_gaps=row['pre_review_gaps'],
                              search_scope=row['search_scope'],
                              message='已保存本轮胶路连通进度，联合复核另行统计',
                              **({'online_rank':row['online_rank']} if 'online_rank' in row else {})))
        if resume:
            if not checkpoint.is_file():
                raise InputError('No fleet checkpoint in results directory')
            saved=json.loads(checkpoint.read_text(encoding='utf-8'))
            if saved['config']!=config:
                raise InputError('Station, SDK or planning inputs changed')
            reviewed=saved['reviewed']
            pending_turn=set(saved['pending_turn'])
            retained=saved['retained']
            calls=saved['calls']
            if automatic:planning_calls=saved['planning_limit']
            if planning_calls<calls:
                raise InputError('planning_calls is the cumulative budget')
            if 'last_line' not in saved or 'journal_sha256' not in saved or 'planning_limit' not in saved:
                raise InputError('Use the original SDK build for this checkpoint')
            offset=saved['offset']
            line=saved['last_line'].encode('utf-8')
            data=journal.read_bytes() if journal.exists() else b''
            missing=offset-len(data)
            if not 0<=missing<=len(line):
                raise InputError('Fleet journal and checkpoint differ')
            tail=line[len(line)-missing:]
            history.update(data)
            history.update(tail)
            if history.hexdigest()!=saved['journal_sha256']:
                raise InputError('Fleet journal and checkpoint differ')
            for entry in (data+tail).splitlines():
                selected=json.loads(entry)['selected_task']
                if selected is not None:
                    selected_tasks.add(selected)
            if tail:
                with journal.open('ab') as log:
                    log.write(tail)
            result=saved['result']
            best,stalled,layers=saved['best'],saved['stalled'],set(saved['layers'])
            transition=saved['transition']
            # Same budget resumes an interrupted review. An explicit increase
            # gives unresolved tasks another search block before joint repair.
            if transition=='coverage_plateau' and planning_calls>saved['planning_limit']:
                transition='planning_budget'
                stalled=0
                layers.clear()
        else:
            result=self.allocate(tasks,settings=settings,use_motion_shapes=use_motion_shapes,**options)
            if automatic:planning_calls=1+4*len(result['requested_task_ids'])
            calls=1
            best,stalled,layers=result['covered_count'],0,set()
            transition='planning_budget'
            record_step(1,result)
        scope=sorted(result['requested_task_ids'])
        from math import ceil, sqrt
        while True:
            while transition=='planning_budget' and calls<planning_calls and result['covered_count']<len(scope):
                if pending_turn:
                    result=self.plan(result,fleet_pending=sorted(pending_turn),**options)
                    pending_turn.discard((result.get('repair_task_selection') or {}).get('selected_task_id'))
                    pending_turn.intersection_update(result.get('unresolved_task_ids',scope))
                else:
                    result=self.plan(result,**options)
                calls+=1
                passage=None
                if sorted(result['requested_task_ids'])!=scope:
                    raise InputError("Requested tasks changed during planning")
                count=result['covered_count']
                if count>best:
                    best=count
                    stalled=0
                    layers.clear()
                elif count and result.get('status')=='pending_air_connections':
                    stalled+=1
                    move=result.get('repair_task_selection') or {}
                    layers.add(move.get('attempted_layer'))
                    attempts=move.get('previous_task_last_attempt_sequence') or {}
                    untouched=any(not n and task!=move.get('selected_task_id')
                                  for task,n in attempts.items())
                    # A single remaining failure layer cannot alternate with
                    # an empty one. Only use counts covering the entire gap.
                    required={'along','entry_exit'}
                    gap=len(scope)-count
                    gaps=_route_gaps(result)
                    if gaps and not move.get('fleet_priority') and len(attempts)==gap and set(attempts)==set(result['unresolved_task_ids']):
                        required={key for key,tasks in gaps.items() if tasks}
                    if (max_trials and count>reviewed and not untouched and count==best and required<=layers
                            and stalled>=2*ceil(sqrt(len(scope)-count))):
                        # A partially verified passage can be advancing while coverage stays flat.
                        # Respect the same bounded continuation decision as the geometry planner.
                        advance=advancing_pivot(result,result.get('unresolved_task_ids',()),
                                                gaps['entry_exit'] if gaps else ())
                        pivot=(result.get('air_connection_feedback') or {}).get('aperture_pivot') or {}
                        if not (advance and advance['path_digest'] and
                                advance['edges'] < pivot.get('path_edges',0) and calls<planning_calls):
                            transition='coverage_plateau'
                        else:
                            passage=dict(stage='fleet_passage_progress',call=calls,task_id=advance['task'],
                                edges=advance['edges'],path_edges=pivot['path_edges'],extension=advance['extensions'],
                                message=f"{advance['task']} · 穿窗连接已核验 {advance['edges']} / {pivot['path_edges']} 段，继续当前路径")
                else:
                    stalled=0
                    layers.clear()
                record_step(calls,result)
                if progress and passage:
                    progress(passage)
                if progress and transition=='coverage_plateau':
                    progress(dict(stage='fleet_transition',completed=count,total=len(scope),
                                  stalled_calls=stalled,message='沿胶与进退场搜索覆盖停滞，转入四机联合修复'))
            if result['covered_count']==len(scope):
                transition='all_candidates'
            if not result['covered_count'] and not (entry_budget and max_trials):
                return dict(status='no_connected_chain',planning_calls=calls,planning_limit=planning_calls,allocation=result,
                            requested_count=len(scope),verified_count=0,joint_verified=False)
            review=self.refine_fleet(result,connection_limit=connection_limit,
                                     recovery_job=recovery_job,
                                     max_trials=max_trials,launch_step_s=launch_step_s,
                                     entry_budget=entry_budget,reflection_plane_y_m=reflection_plane_y_m,**options)
            if review.get('fleet_sha256') and not review['joint_verified']:
                # A rerun in exactly the same folder replaces its former file.
                if (retained and (review['run_id'],review['scope'])==
                        (retained['run_id'],retained['scope'])):
                    retained=None
                if _prefer_fleet(review,retained):
                    retained=dict(review,selected_at_call=calls)
            if (not continue_on_plateau or transition!='coverage_plateau'
                    or calls>=planning_calls or review['joint_verified']
                    or review['status'] not in ('partial','no_connected_chain')):
                if retained and retained['selected_at_call']==calls:
                    saved=json.loads(checkpoint.read_text(encoding='utf-8'))
                    save_checkpoint(calls,result,saved['last_line'])
                break
            # Retry a stalled search without repeating joint repair at unchanged
            # coverage. Always review the final candidates at the budget limit.
            reviewed=best
            # One turn per remaining gap. Jointly inserted routes stay in
            # scope, but need not compete for this first round of repairs.
            pending_turn=set(review['pending']).intersection(result.get('unresolved_task_ids',scope))
            transition='planning_budget'
            stalled=0
            layers.clear()
            saved=json.loads(checkpoint.read_text(encoding='utf-8'))
            save_checkpoint(calls,result,saved['last_line'])
            if progress:
                progress(dict(stage='fleet_continue',call=calls,total=len(scope),
                              completed=result['covered_count'],planning_limit=planning_calls,
                              pending_task_ids=review['pending'],verified=review['verified_count']))
        if retained and not review['joint_verified'] and retained['selected_at_call']<calls:
            folder=self.results_dir/'paper_closed_loop'/retained['run_id']
            payload=folder/'fleet_refinement'/retained['scope']/'fleet.json'
            prior=json.loads((folder/'result.json').read_bytes())
            if (prior['assignment_id']!=retained['assignment_id'] or sorted(prior['requested_task_ids'])!=scope
                    or hashlib.sha256(payload.read_bytes()).hexdigest()!=retained['fleet_sha256']):
                raise InputError('Retained fleet changed since joint review')
            review=dict(retained,last_review_status=review['status'],last_verified_count=review.get('verified_count'))
            result=prior
        return dict(review,selected_at_call=review.get('selected_at_call',calls),
                    planning_calls=calls,planning_limit=planning_calls,allocation=result,
                    refinement_trigger=transition,stalled_calls=stalled)

    def refine_fleet(self, result, *, connection_limit=None, max_trials=32,
                     launch_step_s=5., entry_budget=0, reflection_plane_y_m=None, recovery_job=None, **options):
        """Review and complete a current ABB candidate assignment, with checkpoints."""
        if not isinstance(self.backend, StationBackend):
            raise InputError("Fleet refinement requires a registered ABB station")
        reflection_plane_y_m=station_plane(self.station.workspace,reflection_plane_y_m)
        if connection_limit is not None and (type(connection_limit) is not int or connection_limit<1):
            raise InputError("connection_limit must be a positive integer")
        if type(max_trials) is not int or max_trials<0:
            raise InputError("max_trials must be a nonnegative integer")
        if type(entry_budget) is not int or entry_budget<0:
            raise InputError("entry_budget must be a nonnegative integer")
        request=self._request(paper_run_id=result['run_id'],assignment_id=result['assignment_id'],
                              connection_limit=connection_limit,max_trials=max_trials,entry_budget=entry_budget,
                              recovery_job=recovery_job,
                              launch_step_s=launch_step_s,reflection_plane_y_m=reflection_plane_y_m)
        return self.backend.request('fleet_refine',request,**options)

    def optimize(self, result, *, timing_reference=None, **options):
        if not isinstance(self.backend, StationBackend):
            raise InputError("Use allocate with updated candidate feedback for this backend")
        request = self._request(paper_run_id=result["run_id"], assignment_id=result["assignment_id"],
                                seam_ids=result["requested_task_ids"])
        request["settings"] = result["settings"]
        request["use_motion_shapes"]=result["relative_motion_recovery_summary"]["configured"]
        request["planning_algorithm_id"] = result["planning_algorithm_id"]
        if timing_reference is not None:
            if not isinstance(timing_reference, dict):
                raise InputError("timing_reference must be a decoded selected_execution JSON object")
            request["numeric_timing_reference"] = timing_reference
        return self.backend.request("paper_optimize_cycle", request, **options)

    def retime_fleet(self, source, *, destination, max_trials=32, neural_ranking=True, **options):
        """Realign existing waits in a completed fleet export and publish a separate, reviewed clock."""
        if not isinstance(self.backend, StationBackend):
            raise InputError("Fleet retiming requires a registered ABB station")
        if type(max_trials) is not int or max_trials<1 or type(neural_ranking) is not bool:
            raise InputError("Specify a positive trial count and a Boolean ranking flag")
        source, destination = Path(source).resolve(), Path(destination).resolve()
        if not source.is_dir() or source==destination or destination.exists() and any(destination.iterdir()):
            raise InputError("Use a fleet export directory and a separate empty destination")
        request=self._request(source_directory=str(source),max_trials=max_trials,neural_ranking=neural_ranking)
        data=self.backend.request("fleet_retime",request,**options)
        destination.mkdir(parents=True,exist_ok=True)
        return _publish_station_export(data,self.results_dir,destination)

    def export(self, result, *, destination, **options):
        if isinstance(self.backend, CandidateBackend):
            self.backend._assert_bound()
            if result.get("input_sha256") != self.station.identity:
                raise InputError("Result belongs to another candidate input revision")
        destination = Path(destination).resolve()
        destination.mkdir(parents=True, exist_ok=True)
        if isinstance(self.backend, StationBackend):
            if result.get('status')=='no_connected_chain':
                raise InputError('No connected fleet to export')
            request = self._request(paper_run_id=result["run_id"], assignment_id=result["assignment_id"])
            if 'scope' in result and 'candidate_count' in result:
                if not result.get('fleet_sha256'):
                    raise InputError('Fleet review has not produced a timeline')
                request.update(fleet_scope=result['scope'],fleet_sha256=result['fleet_sha256'])
            data = self.backend.request("paper_export", request, **options)
            return _publish_station_export(data, self.results_dir, destination)
        path = destination / "result.json"
        with path.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        files = [str(path)]
        if "robot_chains" in result and result.get("schema") == "glueplan_candidate_plan/v1":
            for rid, rows in result["robot_chains"].items():
                # Robot ids are data, never file-system paths.
                if not rid or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in rid):
                    raise InputError("Robot id cannot be used as a CSV filename")
                file = destination / (rid + ".csv")
                with file.open("x", encoding="utf-8-sig", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=["schema_version", "sequence", "robot_id", "time_s",
                        "seam_id", "phase", "motion_mode", "planned_gun_on", "q", "real_gun_io_observed", "controller_certified"])
                    writer.writeheader()
                    for i,r in enumerate(rows):
                        writer.writerow(dict(schema_version=2, sequence=i, robot_id=rid, time_s=r["time_s"],
                            seam_id=r["seam_id"], phase=r["phase"], motion_mode=r["phase"], planned_gun_on=r["gun_on"],
                            q=json.dumps(r["q"]), real_gun_io_observed=False, controller_certified=False))
                files.append(str(file))
        return {"files": files, "controller_certified": False, "input_sha256": self.station.identity}


def validate(station, **options):
    return station.validate(**options)


def allocate(session, *args, **kwargs):
    return session.allocate(*args, **kwargs)


def plan(session, *args, **kwargs):
    return session.plan(*args, **kwargs)


def verify(session, *args, **kwargs):
    return session.verify(*args, **kwargs)


def export(session, *args, **kwargs):
    return session.export(*args, **kwargs)

