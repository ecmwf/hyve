<!--
SPDX-FileCopyrightText: 2026 European Centre for Medium-Range Weather Forecasts (ECMWF)
SPDX-License-Identifier: Apache-2.0
-->

# Changelog

All notable changes to this project are recorded in this file. The format is based
on [Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/) and versions
follow Semantic Versioning (`MAJOR.MINOR.MICRO`). The package is published on
PyPI as `hydro-verification`.

## [Unreleased]

### Changed

- **Breaking:** hyve now requires `earthkit-data>=1.3` and `earthkit-meteo>=1`
  (the 1.x packages, with `earthkit-utils>=1`), replacing `earthkit-data~=0.20`
  and `earthkit-meteo>=0.6,<1`. An environment that still holds earthkit 0.x must
  upgrade, and other packages in it that pin earthkit 0.x will conflict (#60).
- **Breaking:** the minimum Python version is now 3.11. earthkit-data 1.3 needs
  the `eccodeslib` and `eckit` wheels, which are not published for Python 3.10
  (#60).
- The CRPS is computed with `earthkit.meteo.score.array.crps_from_ensemble`, the
  1.x name of the function that was `crps`. The scores are unchanged (#60).
- earthkit-data 1.x names some dimensions and options differently, which affects
  `to_xarray_options` and the coordinate names in the configuration: the
  ensemble dimension is `member` (it was `number`) and holds strings, and the
  `time_dim_mode` option is replaced by `time_dims`. The `list-of-dicts` source
  takes the 1.x field components (`parameter`, `time`, `ensemble`, `geography`)
  instead of GRIB keys. Check the `coords` and `to_xarray_options` of existing
  configurations (#60).

## [0.1.0] - 2026-12-03

This release adds `hyve-forecast-crps`, which scores reforecasts on stations or
on grids and scores medium-range forecasts, and it makes `hyve-extract-timeseries`
faster and stricter. It changes the extraction configuration format and the
grid order used for station indices, and CRPS values now come from
earthkit-meteo. Read the Changed section before upgrading.

### Added

- `hyve-forecast-crps`, a new tool that replaces `hyve-crps-stations` (#64).
  The old command still works but prints a deprecation notice on stderr, and the
  import path `hyve.tools.crps_stations` remains available as a thin
  re-export of the new package. The tool is a package,
  `hyve.tools.forecast_crps`, with separate modules for matching, snapping,
  CRPS and scoring.
- `hyve-forecast-crps --spatial_dims` sets the spatial dimensions of the inputs:
  `station` (the default), `lat lon`, `y x` or any other names. `--core_dim` still
  works for a single dimension, and giving both options is an error (#59).
- `hyve-forecast-crps --variable` and the `variable` setting choose the variable
  to score; it was fixed to `dis` before (#71).
- `hyve-forecast-crps` matches the reanalysis, the reforecast files and the
  climatology by coordinate label, not by position. The forecast grid is the
  reference and the output files use its coordinates. Float coordinates match
  within a relative tolerance of `4 x eps(coarser dtype) x max(|a|, |b|)`, so a
  float32 grid matches the same grid in float64. `--coord_tolerance` sets an
  absolute tolerance instead; it must be finite and at least 0 (#64).
- `hyve-forecast-crps` reports mismatches as a one-line `Error: ...` message
  on stderr with exit status 1, without a traceback. The errors are
  `StationMismatchError` (station IDs of different kinds, no common ID, or a
  reforecast file that lacks a reference station), `GridMismatchError` (the same
  for grid dimensions) and `DimensionMismatchError`. They also cover duplicate
  or non-finite coordinates, ambiguous tolerances (at least half the grid
  spacing, or two values snapping to one point), and a reanalysis with
  dimensions other than `time` and the spatial dimensions (#48, #64).
- `hyve-forecast-crps --chunk_size` reads the inputs lazily as dask arrays in
  chunks over the spatial dimensions, so peak memory follows the chunk size and
  not the size of the domain. `--threads` sets the number of dask threads. Without
  `--chunk_size` the files are read whole, as before. The scores do not depend on
  the chunk size (#67).
- `hyve-forecast-crps --config` reads the settings from a YAML file; flags of
  the same name override it. The `structure` key (`reforecast` or
  `medium_range`) must match the command, and a key that does not apply to the
  structure is an error. A file that is missing, unreadable, not valid YAML or
  not a mapping stops the command with an error naming the file, without a
  traceback (#71).
- `hyve-forecast-crps score` and `hyve-forecast-crps aggregate`, for
  medium-range forecasts, one forecast per start date (#71):
  - `score` writes one `scores_YYYYMMDDHH.nc` file per forecast, with
    `crps_forecast`, `crps_persistence` and, with `--climatology`,
    `crps_climatology`, per lead time. `--lead_time_dim` (`time` or `step`) and
    `--ensemble_dim` describe the forecast layout, and the forecast needs a scalar
    coordinate `forecast_reference_time`. It rejects a folder in which two files
    have the same start time or a file starts at a time that is not a whole hour.
  - `aggregate` averages the score files over the dates from `--start` to
    `--end` and writes the mean scores, `crpss_persistence`, `crpss_climatology`
    and `count`. `--by` (`valid_time` or `start_time`), `--min_count`,
    `--start_frequency` (a whole number of hours that divides a day) and
    `--allow_missing` control the window. A missing start time is an error unless
    `--allow_missing` is set, and a duplicate start time is always an error. Only
    samples where every score is finite are averaged.
  - Both steps write their files atomically, so a failed write leaves no partial
    file.
  - Without a subcommand the tool scores reforecasts as before.
- `hyve-extract-timeseries` accepts any earthkit-data source. The `grid.source`
  section has the keys `name` (`mars`, `file`, `gribjump`, ...), `options`
  (whatever that source expects) and an optional `variable` that selects the
  variable of a multi-variable source. Without `variable` the single variable
  with at least three dimensions is used, as before, and `variable` is not used by
  the `gribjump` path. A `gribjump` source must have exactly one option,
  `request` (#44).
- `hyve-hydrostats` accepts a top-level `variable` setting for the variable to
  read from the `sim` and `obs` sources (#44).
- `hyve-extract-timeseries` copies the global attributes of the input dataset to
  the output file (#42, #44).
- `station.coords.tolerance` in the `hyve-extract-timeseries` configuration is
  the largest offset allowed between a station and its nearest grid point,
  checked separately on each axis, in the units of the grid coordinates. It
  must be zero or positive. Unset (the default) means no check. A station that
  is further away stops the extraction with an error (#58).
- `benchmarks/bench_extraction.py` compares the legacy mask-based extraction with
  the vectorized one on EFAS or GloFAS data or on synthetic data, with
  repeated and shuffled runs (#58).
- README sections for the CLI tools and how to run them without installing,
  `hyve-forecast-crps` (inputs, memory, configuration file, medium-range
  forecasts), the extraction mapping rules and troubleshooting, and updated
  install instructions with the `uv` workflow.

### Changed

- **Breaking:** the `grid.source` setting of `hyve-extract-timeseries` is now
  `name`, `options` and `variable` instead of a one-key mapping from the source
  name to its options. Replace `source: {mars: {request: ...}}` with
  `source: {name: mars, options: {request: ...}}` (#44). The `sim` and `obs`
  sources of `hyve-hydrostats` keep the one-key form.
- **Breaking:** `hyve-extract-timeseries` no longer sorts the grid before
  extracting. Station indices (`station.index`) refer to the grid in the order
  stored in the source, so compute them on the same layout, for example with the
  same latitude order. Coordinate mapping does not depend on the order (#58).
- `hyve-extract-timeseries` places a station that lies exactly halfway between
  two grid points on the grid point with the larger coordinate, on each axis,
  for ascending and descending grids. Earlier versions picked the smaller
  coordinate on ascending grids, so a few stations on exact midpoints can move by
  one grid cell (#58).
- `hyve-extract-timeseries` now stops with an error when the configured name
  or mapping columns are missing from the station file, when station names are
  duplicated, or when a mapping column contains NaN (#58). Fix the station file
  if a configuration that worked before fails.
- `hyve-extract-timeseries` uses vectorized xarray indexing (`isel` and nearest
  `sel`) and no longer builds a boolean mask. The progress bar no longer adds a
  fixed wait to each computation on dask inputs (#58).
- **Breaking:** the CRPS of `hyve-forecast-crps` (and `hyve-crps-stations`) is
  computed with `earthkit.meteo.score.array.crps` instead of hyve's own
  Hersbach implementation, with NaN propagated. The functions `crps_minmax` and
  `crps_masked` are removed from `hyve.tools.crps_stations`; use
  `hyve.tools.forecast_crps.forecast_crps` or earthkit-meteo directly (#55).
  The scores are pinned against an independent reference in the tests.
- `hyve-forecast-crps` takes the reforecast grid from the latest file by sorted
  name, in the scoring step and in the command line (it used to take the first
  file found by an unsorted `glob`), and every other file must cover that grid
  (#64).
- `hyve-forecast-crps` skips a reforecast date for gaps in the reanalysis only
  where a point is actually scored; a gap at a point with no forecast data no
  longer skips the date. This matters for grids with masked cells, such as sea
  (#59).
- `hyve-forecast-crps` writes reforecast output files with dimensions
  `(time, *spatial_dims)` in that order (the medium-range score files use
  `(step, *spatial_dims)`), and the dimensions of the reanalysis are checked up
  front: one
  with a dimension other than `time` and the spatial dimensions (such as
  `ensemble` or `system`) is rejected with a dimension mismatch error. Reforecast
  file paths are built with `os.path.join` (#59).
- New runtime dependencies: `earthkit-meteo>=0.6,<1` (#55) and `pyyaml` (#71).
  earthkit-meteo is limited to below 1.0 because 1.x needs `earthkit-utils>=1.0`,
  which conflicts with `earthkit-data~=0.20`. Install them with the package; no
  other action is needed.
- **Breaking for installs from PyPI:** the `test`, `dev` and `gribjump` extras are
  now dependency groups (`[dependency-groups]`), so
  `pip install hydro-verification[gribjump]` no longer exists. Install
  `earthkit-data[gribjump]` yourself, and use `uv sync` (see the README) for the
  development environment (#42).
- The build requires `setuptools>=77`, and the package declares the SPDX license
  `Apache-2.0` with its `LICENSE`, `NOTICE` and `LICENSES/` files. The source
  distribution leaves out CI and editor configuration (#45, #64).

### Fixed

- `hyve-forecast-crps`: persistence scores are added by coordinate label, not
  by position. Before, reforecast files that stored the grid axes in a different
  order on different dates added scores of different cells (#64).
- `hyve-forecast-crps`: float32 and float64 grids now match, since float
  coordinates are no longer compared for exact equality (#64).
- `hyve-crps-stations`: station IDs of different kinds (`1` against `"1"`) used to
  fail late with `IndexError: index 0 is out of bounds for axis 1 with size 0`,
  and a climatology that did not match the reanalysis silently gave all-NaN
  scores. Both now stop with a clear error. Debug selections no longer fail when
  fewer than ten stations match (#48).
- Follow-up fixes to the medium-range commands, which would otherwise overwrite
  or double count score files (#71):
  - `score` checks the forecast folder before scoring and stops with an error
    naming the files when two forecasts have the same start time or a start time
    is not a whole hour.
  - `aggregate` stops when two score files have the same start time, requires a
    whole-hour `start_frequency`, works out the expected start times from the lead
    times the score files actually hold (sparse lead times), and averages only the
    samples where every score is finite.
  - `score` and `aggregate` report an unreadable configuration file as an error
    naming the file.

### Maintenance

- REUSE compliance: SPDX headers on every file that can carry one, `REUSE.toml`,
  `LICENSES/Apache-2.0.txt` and a `reuse` pre-commit hook (#45, #61).
- CI moved to the ecmwf/ci-infrastructure pipeline (`.ci/manifest.toml`, generated
  workflows, tests on Python 3.11 to 3.13 in the `ubuntu24.04` base image, sccache
  off). The previous downstream CI workflows were renamed and no longer run fork
  pull requests with secrets. `CODEOWNERS` was added for `.github/` and `.ci/`
  (#56, #62, #65, #66, #68, #69, #70).
- Dependency updates for `urllib3`, `certifi` and `virtualenv` in `uv.lock`
  (#43, #46).
- New tests for the extraction (descending grids, midpoints, dask inputs,
  validation), the configuration models, and `hyve-forecast-crps`, including
  scores pinned against an independent CRPS reference.

## [0.0.3] - 2026-08-19

- Rewrite of `hyve-clim-benchmark` around a 366-day-of-year, forecast-style
  climatology, with lower memory use, and an optional upstream area.

## [0.0.2] - 2026-06-23

- Stable entry points: pydantic models for the extraction configuration, a less
  strict `hyve-crps-stations` that skips reforecasts without matching reanalysis,
  and development installs.

## [0.0.1] - 2026-03-05

- First release on PyPI: `hyve-extract-timeseries`, `hyve-hydrostats`,
  `hyve-clim-benchmark` and `hyve-crps-stations`, with versions taken from git
  tags.

[Unreleased]: https://github.com/ecmwf/hyve/compare/0.1.0...HEAD
[0.1.0]: https://github.com/ecmwf/hyve/compare/0.0.3...0.1.0
[0.0.3]: https://github.com/ecmwf/hyve/compare/0.0.2...0.0.3
[0.0.2]: https://github.com/ecmwf/hyve/compare/0.0.1...0.0.2
[0.0.1]: https://github.com/ecmwf/hyve/releases/tag/0.0.1
