"""The reshape fast paths must match the generic pandas conversions exactly."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import tsam
import xarray as xr

import tsam_xarray
from tsam_xarray import _core
from tsam_xarray._dim_names import DimNames


def _generic_wide_to_da(df: pd.DataFrame, index_names: list[str]) -> xr.DataArray:
    df = df.copy()
    df.index.names = index_names
    da: xr.DataArray = df.stack(df.columns.names, future_stack=True).to_xarray()  # type: ignore[assignment]
    return da


def _time(n_days: int = 10) -> pd.DatetimeIndex:
    return pd.date_range("2020-01-01", periods=n_days * 24, freq="h")


def _frame(columns: pd.Index, n_rows: int = 24 * 10) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        rng.random((n_rows, len(columns))), index=_time(), columns=columns
    )


# Unsorted labels: the order labels appear in must be kept.
CLUSTER_COORDS = {
    "single": {"variable": ["zeta", "alpha", "var_10", "var_2"]},
    "multi": {"region": ["y", "x"], "tech": [2, 1, 3]},
}
COLUMN_CASES = list(CLUSTER_COORDS)


def _input_frame(case: str) -> tuple[pd.DataFrame, list[str]]:
    """Build the DataFrame tsam receives, the way aggregate() builds it."""
    coords = CLUSTER_COORDS[case]
    time = _time()
    shape = [len(time), *(len(v) for v in coords.values())]
    da = xr.DataArray(
        np.random.default_rng(0).random(shape),
        dims=["time", *coords],
        coords={"time": time, **coords},
    )
    col_dims = list(coords)
    return _core._to_dataframe(da, "time", col_dims), col_dims


@pytest.mark.parametrize("case", COLUMN_CASES)
def test_representatives_match_generic(case: str) -> None:
    df, col_dims = _input_frame(case)
    result = tsam.aggregate(df, n_clusters=3, period_duration=24)
    reps = result.cluster_representatives
    dim_names = DimNames()

    fast = _core._representatives_to_da(reps, col_dims, dim_names)
    generic = _generic_wide_to_da(reps, [dim_names.cluster, dim_names.timestep])

    _assert_identical_with_dtypes(fast, generic)


@pytest.mark.parametrize("case", COLUMN_CASES)
def test_segmented_representatives_match_generic(case: str) -> None:
    df, col_dims = _input_frame(case)
    result = tsam.aggregate(
        df,
        n_clusters=3,
        period_duration=24,
        segments=tsam.SegmentConfig(n_segments=4),
    )
    reps = result.cluster_representatives
    dim_names = DimNames()

    fast = _core._representatives_to_da(reps, col_dims, dim_names)
    generic = _generic_wide_to_da(
        reps.droplevel(2), [dim_names.cluster, dim_names.timestep]
    )

    _assert_identical_with_dtypes(fast, generic)


@pytest.mark.parametrize("case", COLUMN_CASES)
def test_reconstructed_matches_generic(case: str) -> None:
    df, col_dims = _input_frame(case)
    result = tsam.aggregate(df, n_clusters=3, period_duration=24)
    rec = result.reconstructed

    fast = _core._reconstructed_to_da(rec, "time", col_dims)
    generic = _generic_wide_to_da(rec, ["time"])

    _assert_identical_with_dtypes(fast, generic)


def _assert_identical_with_dtypes(a: xr.DataArray, b: xr.DataArray) -> None:
    """``assert_identical`` plus coordinate dtypes, which it does not compare."""
    xr.testing.assert_identical(a, b)
    for name in b.coords:
        assert a.coords[name].dtype == b.coords[name].dtype, name


@pytest.mark.parametrize(
    "index",
    [
        pd.date_range("2020-01-01", periods=48, freq="h", tz="Europe/Berlin"),
        pd.date_range("2020-01-01", periods=48, freq="h"),
        pd.RangeIndex(48),
    ],
    ids=["tz-aware", "naive", "range"],
)
@pytest.mark.parametrize(
    "columns",
    [
        pd.Index(["b", "a", "c"], name="variable"),
        pd.Index([30, 10, 20], name="variable"),
    ],
    ids=["str-labels", "int-labels"],
)
def test_reconstructed_keeps_index_dtypes(index: pd.Index, columns: pd.Index) -> None:
    df = pd.DataFrame(
        np.random.default_rng(0).random((len(index), len(columns))),
        index=index,
        columns=columns,
    )
    fast = _core._reconstructed_to_da(df, "time", ["variable"])
    _assert_identical_with_dtypes(fast, _generic_wide_to_da(df, ["time"]))


@pytest.mark.parametrize(
    "index",
    [
        pd.Index(["a", "a", "b"], name="variable"),
    ],
)
def test_duplicate_labels_fall_back(index: pd.Index) -> None:
    df = _frame(index)
    assert _core._wide_frame_to_da(df, ["time"]) is None


def test_non_product_columns_fall_back() -> None:
    """Columns that are not a full product cannot be reshaped."""
    columns = pd.MultiIndex.from_tuples(
        [("y", 1), ("y", 2), ("x", 1)], names=["region", "tech"]
    )
    df = _frame(columns)
    assert _core._wide_frame_to_da(df, ["time"]) is None
    # The public converter still works through the generic path.
    da = _core._reconstructed_to_da(df, "time", ["region", "tech"])
    xr.testing.assert_identical(da, _generic_wide_to_da(df, ["time"]))


def test_apply_over_slices_matches_per_slice_apply() -> None:
    """End to end: the stacked apply result equals each slice applied alone."""
    rng = np.random.default_rng(3)
    time = _time()
    da = xr.DataArray(
        rng.random((2, len(time), 5)),
        dims=["year", "time", "variable"],
        coords={
            "year": [2030, 2040],
            "time": time,
            "variable": ["e", "d", "c", "b", "a"],
        },
    )
    result = tsam_xarray.aggregate(
        da.isel(variable=slice(0, 2)),
        time_dim="time",
        cluster_dim="variable",
        n_clusters=3,
        period_duration=24,
    )
    applied = result.clustering.apply(da)

    assert list(applied.cluster_representatives.coords["variable"].values) == list(
        da.coords["variable"].values
    )
    for p in da.coords["year"].values:
        single = tsam_xarray.ClusteringResult(
            time_dim="time",
            cluster_dim=["variable"],
            slice_dims=[],
            clusterings={(): result.clustering.clusterings[(int(p),)]},
        ).apply(da.sel(year=p, drop=True))
        xr.testing.assert_identical(
            applied.cluster_representatives.sel(year=p, drop=True),
            single.cluster_representatives,
        )
        xr.testing.assert_identical(
            applied.original.sel(year=p, drop=True),
            single.original,
        )
