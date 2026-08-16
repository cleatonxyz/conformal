# Changelog

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Versioning is [SemVer](https://semver.org/); while on `v0` the public API may
change in a minor release.

## [Unreleased]

### Added

- `CQR`: conformalized quantile regression for asymmetric, input-dependent
  intervals, including a negative correction that tightens over-wide bands.
- `CVPlus` + `MakeFolds` + `WorstCaseCoverage`: cross-conformal prediction that
  uses all data instead of holding a split out, with its weaker 1-2*alpha
  guarantee exposed rather than buried.
- `Classifier` (LAC) and `NewAdaptiveClassifier` (APS): prediction sets for
  classification, plus `EvaluateSets` / `SetCoverage` reporting mean set size
  and singleton rate.

### Changed

- Quantile and order-statistic math moved to `internal/quantile` with its own
  tests, so the finite-sample correction is verified directly instead of only
  through the predictors.

## [0.1.0] - 2026-08-16

### Added

- Initial release.
