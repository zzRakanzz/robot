# Changelog

## 0.1.5rc1

- Integrate counterexample-driven air refinement into the ordinary Planner.optimize / native optimization action.
- Select paths from actual bottleneck completion times and rail reversal; preserve original processing geometry and gun-off hold locations.
- Use station CAD, robot model, registered rail intervals and station/call speed limits. Save actual counterexamples and partial geometry progress between calls.
- Run normal full static and all-robot-pair time verification before replacing the master paths, selected execution and export basis.
- Keep the complete incumbent if a path or time candidate fails; continue the existing timing and assignment feedback flow when air refinement does not improve it.
- 42 source regression tests. Installed wheel and real-geometry qualification are recorded separately in SDK_VALIDATION.json.


## 0.1.4rc1

- Add counterexample-driven air-path decomposition. Failed actual connections select retained safe waypoints; accepted chords enter a directed graph with original edges preserved.
- Prioritize rail reversals and time saving without task-specific poses or vehicle dimensions.
- Query the unchanged static sample grid in hierarchical order with reusable failure locations. Integrate the same implementation into native static and air-connection checks.
- Preserve gun-off hold anchors and provide remap_air_wait_nodes; a removed hold cannot silently move to another pose.
- Keep path proposals separate from complete common-clock acceptance. No new neural-network training in this revision.
- 38 clean-install regression tests. Real geometry and common-clock qualification are reported separately in SDK_VALIDATION.json.


## 0.1.3rc1

- Fix concurrent-processing target handoff: numeric candidates retain actual task, mode, port and process-local time through scheduling and reservation repair.
- Generate hint ownership in the closed-loop caller so repair receives the same candidates that were geometrically tested.
- Preserve the 164-route incumbent when a concurrent-processing repair remains in collision; no failed candidate inherits acceptance.
- Add a regression for processing targets under nonzero existing start delays (31 tests total).
- Installed 0.1.2rc1 public Planner.optimize completed the real 164-route case at 808.9001 s. The new handoff and its repair calls were also exercised on actual geometry; four-arm simultaneous processing is still unsolved.


## 0.1.2rc1

- Add geometry-matched numeric timing projection; changed or ambiguous air paths lose old waits.
- Use noncritical-chain slack to propose concurrent processing, retaining useful regional relative timings.
- Connect these candidates to the real `Planner.optimize` all-pair gate; accept an optional decoded `timing_reference` execution.
- Prefer actual phase-entry gun-off waits and phase-end releases for witnessed interference repair; keep the local-progress policy selectable.
- Actual 164-route timing projection passed 433,614 pair checks: 1067.9501 s to 808.9001 s. Four-arm processing remains a separate ongoing optimization target.
- Preserve all 0.1.1 artifacts. This is an algorithm release candidate; no controller program is included.

## 0.1.1

- Fix candidate re-verification carrying prior acceptance into a failed or pending result.
- Fail closed on geometry callback exceptions, exposing an explicitly unaccepted partial result.
- Bind candidate identity to both manifest and actual problem bytes; reject changed file/in-memory revisions.
- Add regression tests reproduced against published 0.1.0, preserving that original release.

## 0.1.0

- Add isolated real ABB planning backend and stable Python session API.
- Expose the existing reachability-first allocation algorithm on explicit input data.
- Add safe ZIP input, scene binding, progress/error handling and disk export.
- Include current trained priors and generic constraint/recovery-policy helpers.
- Add synthetic positive/negative controls and package-installation checks.


