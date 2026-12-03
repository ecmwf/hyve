# SPDX-FileCopyrightText: 2026 European Centre for Medium-Range Weather Forecasts (ECMWF)
#
# SPDX-License-Identifier: Apache-2.0

from datetime import datetime

import numpy as np
import pytest

from hyve.hydrostats.stat_calc import stat_calc


def _field(date: int, hour: int, member: int, variable: str, values: list) -> dict:
    """Describe one field with earthkit-data 1.x components for list-of-dicts."""
    return {
        "values": values,
        "parameter": {"variable": variable},
        "time": {
            "base_datetime": datetime(
                date // 10000, date // 100 % 100, date % 100, hour
            )
        },
        "ensemble": {"member": member},
    }


def _wrap_lod(dicts: list[dict]) -> dict:
    """Simple wrapper to turn a list of dicts into an earthkit-data source config."""
    return {"list-of-dicts": {"list_of_dicts": dicts}}


@pytest.fixture
def simulation_source_config():
    """earthkit-data list-of-dicts source config for simulation data."""
    return _wrap_lod(
        [
            _field(20240101, 0, 1, "dis", [1.0]),
            _field(20240102, 0, 1, "dis", [2.0]),
            _field(20240101, 0, 2, "dis", [1.0]),
            _field(20240102, 0, 2, "dis", [2.0]),
            # Stations that only exist in sim should be ignored
            _field(20240101, 0, 3, "dis", [8.0]),
            _field(20240102, 0, 3, "dis", [9.0]),
            # Times that only exist in sim should be ignored
            _field(20240101, 6, 1, "dis", [7.0]),
            _field(20240101, 6, 2, "dis", [4.0]),
            _field(20240101, 6, 3, "dis", [5.0]),
        ]
    )


@pytest.fixture
def observation_source_config():
    """earthkit-data list-of-dicts source config for observation data."""
    return _wrap_lod(
        [
            _field(20240101, 0, 1, "d", [1.0]),
            _field(20240102, 0, 1, "d", [2.0]),
            _field(20240101, 0, 2, "d", [2.0]),
            _field(20240102, 0, 2, "d", [1.0]),
            # Stations that only exist in obs should be ignored
            _field(20240101, 0, 4, "d", [9.0]),
            _field(20240102, 0, 4, "d", [9.0]),
            # Times that only exist in obs should be ignored
            _field(20240102, 6, 1, "d", [1.0]),
            _field(20240102, 6, 2, "d", [5.0]),
            _field(20240102, 6, 4, "d", [9.0]),
        ]
    )


def test_stat_calc(simulation_source_config, observation_source_config):
    """Test stat_calc with synthetic data.

    Simulated and observed data each have two stations and two times in common.
    Station 1 has identical values in sim and obs, leading to MAE=0 and correlation=1.
    Station 2 has inverted values in sim and obs, leading to MAE=1 and correlation=-1.

    The test checks that only the common stations and times are considered, and that
    the calculated statistics match the expected results.

    Albeit a bit hacky, this test uses the list-of-dicts data source for
    simplicity and uses the ensemble member dimension to represent stations.
    """
    config = {
        "sim": {
            "source": simulation_source_config,
            "coords": {"s": "member", "t": "forecast_reference_time"},
        },
        "obs": {
            "source": observation_source_config,
            "to_xarray_options": {"time_dims": ["valid_time"]},
            "coords": {"s": "member", "t": "valid_time"},
        },
        "stats": ["mae", "correlation"],
        "output": {"coords": {"s": "station", "t": "time"}},
    }

    result = stat_calc(config)

    assert set(result["station"].to_numpy()) == {"1", "2"}
    np.testing.assert_allclose(result["mae"].to_numpy().ravel(), [0.0, 1.0])
    np.testing.assert_allclose(result["correlation"].to_numpy().ravel(), [1.0, -1.0])


def test_stat_calc_with_nans():
    """Test common NaN handling scenarios in stat_calc.

    NOTE: This test documents current behavior, not necessarily desired behavior.

    This test creates simulated and observed data for three stations over two time points,
    with NaN values in various configurations:
    - Station 1: Overlapping valid data points, only one data point is NaN in obs
    - Station 2: No overlapping valid data points (one NaN in sim, one NaN in obs)
    - Station 3: One station with only NaN values in sim and one nan in obs
    """
    sim_source = _wrap_lod(
        [
            _field(20240101, 0, 1, "q", [1.0]),
            _field(20240102, 0, 1, "q", [-1.0]),
            _field(20240101, 0, 2, "q", [1.0]),
            _field(20240102, 0, 2, "q", [np.nan]),
            _field(20240101, 0, 3, "q", [np.nan]),
            _field(20240102, 0, 3, "q", [np.nan]),
        ]
    )
    obs_source = _wrap_lod(
        [
            _field(20240101, 0, 1, "q", [1.0]),
            _field(20240102, 0, 1, "q", [np.nan]),
            _field(20240101, 0, 2, "q", [np.nan]),
            _field(20240102, 0, 2, "q", [2.0]),
            _field(20240101, 0, 3, "q", [np.nan]),
            _field(20240102, 0, 3, "q", [1.0]),
        ]
    )
    config = {
        "sim": {
            "source": sim_source,
            "coords": {"s": "member", "t": "forecast_reference_time"},
        },
        "obs": {
            "source": obs_source,
            "coords": {"s": "member", "t": "forecast_reference_time"},
        },
        "stats": ["mae", "br"],
        "output": {"coords": {"s": "station", "t": "time"}},
    }

    result = stat_calc(config)

    # Station 1: sim=[1.0, -1.0], obs=[1.0, nan] -> mae=0.0, br=0.0
    np.testing.assert_allclose(result["mae"].sel(station="1").to_numpy(), 0.0)
    np.testing.assert_allclose(result["br"].sel(station="1").to_numpy(), 0.0)

    # Station 2: sim=[1.0, nan], obs=[nan, 2.0] -> mae=nan, br=0.5
    assert np.isnan(result["mae"].sel(station="2").to_numpy())
    np.testing.assert_allclose(result["br"].sel(station="2").to_numpy(), 0.5)

    # Station 3: sim=[nan, nan], obs=[nan, 1.0] -> mae=nan, br=nan
    assert np.isnan(result["mae"].sel(station="3").to_numpy())
    assert np.isnan(result["br"].sel(station="3").to_numpy())
