# Changelog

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

