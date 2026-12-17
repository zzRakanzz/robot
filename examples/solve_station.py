"""Run allocation and geometric planning in bounded calls on a registered ABB station."""
import argparse
import hashlib
import json
from pathlib import Path

from glueplan.api import solver_fingerprint as sdk_fingerprint
from glueplan import Planner, import_station
from glueplan.station import require_cold_inputs


def solver_fingerprint():
    """Bind a cold trial to the installed implementation and policy weights."""
    digest = hashlib.sha256(bytes.fromhex(sdk_fingerprint()))
    digest.update(hashlib.sha256(Path(__file__).read_bytes()).digest())
    return digest.hexdigest()


def check_fresh_run(marker, station):
    origin = json.loads(marker.read_text(encoding="utf8"))
    if origin["station"] != station.identity:
        raise ValueError("The station differs from the initial import")
    if origin.get("solver_sha256") != solver_fingerprint():
        raise ValueError("Solver or weights changed. Start a new cold trial in another directory.")


def begin_fresh(station, results):
    """Start a whole-station trial without a prior route library or planner state."""
    if results.exists() and (not results.is_dir() or any(results.iterdir())):
        raise ValueError("Fresh planning needs a new or empty results directory")
    require_cold_inputs(station,results)
    results.mkdir(parents=True, exist_ok=True)
    with (results / "fresh_start.json").open("x", encoding="utf8") as stream:
        json.dump(dict(station=station.identity, empty_results=True, reuse_from=[],
                       solver_sha256=solver_fingerprint()), stream)


def verified(result):
    requested = result["requested_task_ids"]
    assigned = [row["seam_id"] for row in result["assignments"]]
    return (bool(requested) and result["accepted"] and result["joint_verified"]
            and len(set(assigned)) == len(assigned) and sorted(assigned) == sorted(requested)
            and sorted(result["covered_task_ids"]) == sorted(requested))


def solve(planner, checkpoint, calls, tasks=None):
    if calls < 1:
        raise ValueError("Specify a positive call count")
    catalog = planner.catalog()
    expected = sorted(tasks if tasks is not None else
        [s["seam_id"] for s in catalog["seams"] if s.get("kind") != "supplementary"
         and not s.get("supplementary") and s.get("planning_disposition") not in ("excluded","deferred")])
    if not expected or len(set(expected)) != len(expected):
        raise ValueError("Select distinct active tasks")
    result = None
    if checkpoint.exists():
        saved = json.loads(checkpoint.read_text(encoding="utf8"))
        result = saved["result"]
        if (saved["input"] != planner.station.identity or result["scenario_id"] != catalog["scenario_id"]
                or sorted(result["requested_task_ids"]) != expected):
            raise ValueError("Input or requested set changed. Use a separate checkpoint.")
    for _ in range(calls):
        if result is not None and verified(result):
            break
        result = planner.allocate(tasks) if result is None else planner.plan(result)
        temp = checkpoint.with_suffix(".tmp")
        temp.write_text(json.dumps(dict(input=planner.station.identity, result=result),
                        ensure_ascii=False, allow_nan=False), encoding="utf8")
        temp.replace(checkpoint)
        print(json.dumps(dict(requested=len(expected), connected=result["covered_count"],
              verified=verified(result), status=result["status"],
              task=(result.get("repair_task_selection") or {}).get("selected_task_id"))), flush=True)
    return result


def run_fleet(planner, args):
    """Run the joint planner in the worker process launched by the host application."""
    def emit(row):
        print(json.dumps(row,ensure_ascii=True,allow_nan=False),flush=True)
    def progress(row):
        attempt=row.get('attempt') or {}
        if attempt.get('stage')=='entry_search':
            row=dict(row,attempt_stage='entry_search',task_id=attempt['task'],
                     robot_id=attempt['robot'],tool=attempt['tool'],
                     entry_group=attempt['group']+1,entry_group_size=attempt['group_size'],
                     entry_queries=attempt['calls'],entry_query_budget=attempt['query_budget'],
                     bridge_found=attempt['joined'],ranked=attempt['ranked'],changed=attempt['changed'])
        if attempt.get('stage') in ('follow_deferred','follow','connection','refine','accepted','peer_conflict'):
            row=dict(row,attempt_stage=attempt['stage'])
            for key,name in [('task','task_id'),('robot','robot_id'),('tool','tool'),
                             ('blocked_u','blocked_u'),('reason','failure'),('samples','samples')]:
                if key in attempt:row[name]=attempt[key]
            if 'rank' in attempt:row['candidate_number']=attempt['rank']+1
        if attempt.get('stage') in ('early_connection','early_rejected'):
            row=dict(row,stage=attempt['stage'],task_id=attempt['task'],robot_id=attempt['robot'],
                     failure=attempt.get('reason'))
        if attempt.get('stage')=='trace_resumed':
            row=dict(row,stage='trace_resumed',task_id=attempt['task'],
                     trace_wave=attempt['wave'],skipped_candidates=attempt['skipped'],
                     candidate_count=attempt['total'])
        if attempt.get('stage')=='trace_attempt':
            row=dict(row,task_id=attempt['task'],robot_id=attempt['robot'],
                     trace_wave=attempt['wave'],candidate_number=attempt['rank']+1,
                     candidate_count=attempt['total'])
        emit({k:row[k] for k in ('stage','message','completed','total','task_id','call',
                                  'trace_wave','candidate_number','candidate_count','skipped_candidates',
                                  'attempt_stage','tool','blocked_u','source_robot','anchor',
                                  'entry_group','entry_group_size','entry_queries','entry_query_budget',
                                  'bridge_found','ranked','changed','edges','path_edges','extension',
                                  'phase','phase_forwards','total_forwards','robots','trials','remaining',
                                  'layer','status','stalled_calls','robot_id','recovered_task_ids','pre_review_gaps','online_rank',
                                  'pending_task_ids','verified','planning_limit','entry_budget_remaining',
                                  'source_task_id','target_task_id','static_pass','failure','samples','count','saved_s') if k in row})
    batch=planner.solve_fleet(seam_ids=args.tasks,planning_calls=args.calls,use_motion_shapes=False,
        settings={'online_connection_rank':True} if args.online_connection_rank else None,
        resume=args.resume,max_trials=args.max_trials,entry_budget=args.entry_budget,continue_on_plateau=args.continue_on_plateau,
        reflection_plane_y_m=args.plane_y,progress=progress)
    requested=batch['allocation']['requested_task_ids']
    if args.tasks and sorted(requested)!=sorted(args.tasks):
        raise ValueError('Returned task scope differs from the explicit request')
    complete=bool(requested and batch['joint_verified'] and batch['verified_count']==len(requested))
    summary=dict(stage='fleet_result',status=batch['status'],calls=batch['planning_calls'],
                 selected_at_call=batch.get('selected_at_call'),last_review_status=batch.get('last_review_status'),
                 last_verified_count=batch.get('last_verified_count'),
                 scope='selected' if args.tasks else 'all_active',selected_tasks=args.tasks,
                 all_active_complete=complete and not args.tasks,
                 refinement_trigger=batch.get('refinement_trigger'),planning_limit=batch.get('planning_limit',args.calls),
                 requested=len(requested),connected=batch['allocation']['covered_count'],
                 pending_task_ids=batch.get('pending'),
                 scheduled_assignments=batch.get('scheduled_assignments'),
                 base_windows=batch.get('base_windows'),
                 execution_metrics=batch.get('execution_metrics'),
                 verified=batch.get('verified_count',0),joint_verified=batch['joint_verified'],complete=complete)
    for key in ('fleet_temporal_inference','human_turn_forwards','air_profile','paired_waits','release_window','dry_transfers'):
        if key in batch:
            summary[key]=batch[key]
    if args.export and complete:
        output=planner.export(batch,destination=args.export)
        summary['export_directory']=str(output['export_directory'])
    emit(summary)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("station", type=Path, help="Extracted glueplan_station/v1 root")
    ap.add_argument("results", type=Path, help="Writable persistent results directory")
    ap.add_argument("--calls", type=int, help="Cumulative budget. With --fleet, omit to size it from the task set.")
    ap.add_argument("--fleet",action="store_true",help="Cold solve and jointly verify the requested tasks. --calls is cumulative.")
    ap.add_argument("--resume",action="store_true",help="Resume the same --fleet job in its existing results directory.")
    ap.add_argument("--continue-on-plateau",action="store_true",default=None,
                    help="After incomplete joint repair, spend the remaining --fleet planning budget.")
    ap.add_argument("--plane-y",type=float,help="Vehicle centre plane Y coordinate in metres for --fleet.")
    ap.add_argument("--max-trials",type=int,default=32,
                    help="Trial limit for fleet refinement including paired waits (default 32).")
    ap.add_argument("--entry-budget",type=int,default=12000,help="Opening search budget per arm per refinement round.")
    ap.add_argument("--dependency", type=Path, action="append", default=[])
    ap.add_argument("--tasks", nargs="+", help="Explicit subset. Default is all active tasks.")
    ap.add_argument("--fresh", action="store_true",
                    help="First invocation only. Require empty results, no saved routes and all active tasks.")
    ap.add_argument("--extract-to", type=Path, help="Empty station directory when importing a ZIP.")
    ap.add_argument("--reuse-from", action="append", nargs=2, metavar=("RESULTS","RUN_ID"),
                    help="Trusted local station results and run ID. Repeat for independent searches, on the first call only.")
    ap.add_argument("--export", type=Path, help="Empty destination, used only after joint verification")
    ap.add_argument("--online-connection-rank",action="store_true",
                    help="Rank first attempts from this fleet's outcomes. Repeat on resume.")
    args = ap.parse_args()
    if args.online_connection_rank and not args.fleet:
        ap.error("--online-connection-rank requires --fleet")
    if not args.fleet and args.calls is None:args.calls=1
    if args.continue_on_plateau and not args.fleet:
        ap.error("--continue-on-plateau requires --fleet")
    if args.fleet and (args.reuse_from or args.fresh):
        ap.error("--fleet excludes --reuse-from and --fresh")
    if args.tasks and len(set(args.tasks))!=len(args.tasks):
        ap.error("--tasks requires distinct task IDs")
    if args.resume and not args.fleet:
        ap.error("--resume requires --fleet")
    if args.fresh and (args.tasks or args.reuse_from):
        ap.error("--fresh uses the whole active set without --tasks or --reuse-from")
    if args.calls is not None and args.calls < 1:
        ap.error("--calls must be positive")
    station = import_station(args.station, extract_to=args.extract_to)
    if station.backend != "abb_station":
        ap.error("This example requires an ABB station workspace")
    if args.fleet:
        with Planner(station,results_dir=args.results,dependency_paths=args.dependency) as planner:
            run_fleet(planner,args)
        return
    if args.fresh:
        begin_fresh(station, args.results)
    marker = args.results / "fresh_start.json"
    if marker.is_file():
        if args.reuse_from or args.tasks:
            ap.error("Use another results directory for subsets or reused routes")
        try:
            check_fresh_run(marker, station)
        except ValueError as exc:
            ap.error(str(exc))
    args.results.mkdir(parents=True, exist_ok=True)
    checkpoint = args.results / ("subset_checkpoint.json" if args.tasks else "station_checkpoint.json")
    with Planner(station, results_dir=args.results, dependency_paths=args.dependency) as planner:
        if args.reuse_from:
            if checkpoint.exists():
                ap.error("Resume the checkpoint without --reuse-from")
            summary = planner.reuse_searches(args.reuse_from)
            print(json.dumps({k:v for k,v in summary.items() if k!="sources"}),flush=True)
        result = solve(planner, checkpoint, args.calls, args.tasks)
        if verified(result) and args.export:
            output = planner.export(result, destination=args.export)
            print(output["export_directory"])


if __name__ == "__main__":
    main()

