"""The reshape in _representatives_to_da must match DataFrame.stack() exactly."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import tsam
import xarray as xr

from tsam_xarray import _core
from tsam_xarray._dim_names import DimNames


@pytest.mark.parametrize(
    "labels",
    [["zeta", "alpha", "var_10", "var_2"], [30, 10, 20]],
    ids=["str-unsorted", "int-unsorted"],
)
@pytest.mark.parametrize("segmented", [False, True])
def test_single_cluster_dim_matches_stack(labels: list, segmented: bool) -> None:
    time = pd.date_range("2020-01-01", periods=24 * 10, freq="h")
    columns = pd.Index(labels, name="variable")
    df = pd.DataFrame(
        np.random.default_rng(0).random((len(time), len(columns))),
        index=time,
        columns=columns,
    )
    segments = tsam.SegmentConfig(n_segments=4) if segmented else None
    reps = tsam.aggregate(
        df, n_clusters=3, period_duration=24, segments=segments
    ).cluster_representatives
    dim_names = DimNames()

    fast = _core._representatives_to_da(reps, ["variable"], dim_names)

    expected = reps.droplevel(2) if segmented else reps.copy()
    expected.index.names = [dim_names.cluster, dim_names.timestep]
    expected = expected.stack("variable", future_stack=True).to_xarray()
    xr.testing.assert_identical(fast, expected)
    for name in expected.coords:  # assert_identical skips coordinate dtypes
        assert fast.coords[name].dtype == expected.coords[name].dtype, name
