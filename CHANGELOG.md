# Changelog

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

