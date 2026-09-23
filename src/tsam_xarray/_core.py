"""Core aggregation logic for tsam_xarray."""

from __future__ import annotations

import dataclasses
import itertools
import warnings
from collections.abc import Hashable, Sequence
from typing import Any, cast

import numpy as np
import pandas as pd
import tsam
import xarray as xr

from tsam_xarray._dim_names import DimNames
from tsam_xarray._result import AccuracyMetrics, AggregationResult, ConcurrencyMetrics

Weights = dict[str, float] | dict[str, dict[str, float]] | None
ClusterOn = str | Sequence[str] | dict[str, Sequence[str]] | None


def _concurrency_metrics(tsam_result: Any) -> ConcurrencyMetrics | None:
    """Cross-column concurrency metrics, or None on a tsam that lacks them.

    tsam v4 added ``AggregationResult.concurrency``; v3 has no equivalent.
    """
    concurrency = getattr(tsam_result, "concurrency", None)
    if concurrency is None:
        return None
    return ConcurrencyMetrics(
        correlation_error=xr.DataArray(concurrency.correlation_error),
        rank_correlation_error=xr.DataArray(concurrency.rank_correlation_error),
    )


def _cluster_counts(tsam_result: Any) -> dict[int, float]:
    """Per-cluster occurrence counts from a tsam result, across tsam versions.

    tsam v4 renamed ``AggregationResult.cluster_weights`` to ``cluster_counts``
    (the values were always occurrence counts, never weights). The v3 name is a
    deprecated alias there and the only name on v3.4.x, so read the new name when
    present and fall back to the old one.
    """
    counts = getattr(tsam_result, "cluster_counts", None)
    if counts is None:
        counts = tsam_result.cluster_weights
    return cast("dict[int, float]", counts)


def _extreme_config_supports_preserve() -> bool:
    """True when the installed tsam's ``ExtremeConfig`` has ``preserve_n_clusters``.

    Added in the tsam release that fixes FZJ-IEK3-VSA/tsam#410. On older tsam the
    field is absent and the wrapper falls back to today's behaviour, where extreme
    counts may vary across slices.
    """
    return any(
        f.name == "preserve_n_clusters" for f in dataclasses.fields(tsam.ExtremeConfig)
    )


def _clustering_supports_replace_transfer() -> bool:
    """True when the installed tsam stores replace injections for transfer.

    Added alongside ``preserve_n_clusters`` (FZJ-IEK3-VSA/tsam#410). When present,
    ``ClusteringResult.apply()`` reproduces the hybrid 'replace' representative, so
    the ``cluster_on`` transfer path is safe with ``method="replace"``.
    """
    return any(
        f.name == "extreme_replacements"
        for f in dataclasses.fields(tsam.ClusteringResult)
    )


def _force_preserve_n_clusters(tsam_kwargs: dict[str, Any]) -> None:
    """Pin the extreme-period count so every slice yields exactly ``n_clusters``.

    tsam adds a data-dependent number of extreme clusters — criteria that resolve
    to the same period, or an extreme already coinciding with a cluster center, get
    deduplicated — so independently-aggregated slices can end up with different
    cluster counts and fail to stack. tsam's ``preserve_n_clusters=True`` clusters
    into ``n_clusters - D`` and adds the ``D`` extremes back, making the total
    exactly ``n_clusters`` regardless of the data. The wrapper always turns it on
    for the additive methods so its rectangular output holds; ``method="replace"``
    is already count-stable (and the flag would only warn there), so it is left
    untouched. No-op on tsam versions without the flag.
    """
    extremes = tsam_kwargs.get("extremes")
    if extremes is None or not _extreme_config_supports_preserve():
        return
    if getattr(extremes, "method", "append") == "replace":
        return
    if getattr(extremes, "preserve_n_clusters", False):
        return
    tsam_kwargs["extremes"] = dataclasses.replace(extremes, preserve_n_clusters=True)


def aggregate(
    da: xr.DataArray,
    *,
    time_dim: str,
    cluster_dim: Sequence[str] | str,
    n_clusters: int,
    weights: Weights = None,
    cluster_on: ClusterOn = None,
    dim_names: DimNames | None = None,
    **tsam_kwargs: Any,
) -> AggregationResult:
    """Aggregate an xarray DataArray using tsam.

    Args:
        da: Input data with a time dimension and optional
            extra dimensions.
        time_dim: Name of the time dimension.
        cluster_dim: Dimension(s) to cluster together.
            Multiple dims are stacked internally into a
            MultiIndex and unstacked in results. All remaining
            dims are sliced independently. Empty ``()`` for 1D
            time series with no column dimension.
        n_clusters: Number of cluster representatives.
        weights: Per-coordinate weights for clustering.
            Missing entries default to 1.0. Two formats:

            - **Simple dict** (single ``cluster_dim``)::

                  weights={"solar": 2.0, "wind": 1.0}

            - **Dict-of-dicts** (multiple ``cluster_dim``)::

                  weights={
                      "variable": {"solar": 2.0},
                      "region": {"north": 1.5},
                  }

              Weights are multiplied across dimensions,
              e.g. ``("solar", "north")`` gets weight
              ``2.0 * 1.5 = 3.0``.

        cluster_on: Restrict which coordinates drive the
            clustering. Coordinates not selected are still
            aggregated and reconstructed from the resulting
            clusters, but have no influence on how the clusters
            are formed. ``None`` (default) clusters on
            everything. Mirrors the ``weights`` formats:

            - **List** (single ``cluster_dim``)::

                  cluster_on=["solar", "wind"]

            - **Dict** (multiple ``cluster_dim``)::

                  cluster_on={"variable": ["solar", "wind"]}

              A dim omitted from the dict is unrestricted (all
              its coordinates are eligible). When several dims
              are listed, a column must match on *all* of them
              to be clustered on. At least one column must
              remain selected.

              ``ExtremeConfig(method="replace")`` needs a tsam
              that can transfer the hybrid 'replace'
              representative (FZJ-IEK3-VSA/tsam#410); on older
              tsam it is rejected — use a low ``weights`` value
              to de-emphasise a column instead of excluding it.
              An ``ExtremeConfig`` may not reference an excluded
              coordinate, since extreme periods are identified
              only on the clustered-on columns.

        dim_names: Names for the structural output dimensions
            (``cluster``, ``timestep``, ``period``, ``segment``).
            ``None`` (default) keeps today's names. Override to
            avoid collisions with the caller's own dimension
            names. See `DimNames`.

        **tsam_kwargs: Additional keyword arguments passed to
            ``tsam.aggregate()``.

            When ``extremes`` uses an additive method
            (``"append"`` / ``"new_cluster"``), the wrapper
            forces ``preserve_n_clusters=True`` so every slice
            yields exactly ``n_clusters`` representatives and the
            output stays rectangular. Extremes count against the
            cluster budget rather than adding to it. Requires a
            tsam with the flag (FZJ-IEK3-VSA/tsam#410); on older
            tsam the count is data-dependent and mismatched
            slices raise.
    """
    resolved_dim_names = dim_names if dim_names is not None else DimNames()
    _validate_time_dim(da, time_dim)
    col_dims = _resolve_cluster_dim(cluster_dim)
    slice_dims = _infer_slice_dims(da, time_dim, col_dims)
    _validate(da, time_dim, col_dims, slice_dims)
    _validate_dim_names(resolved_dim_names, time_dim, col_dims, slice_dims)
    da = _validate_data(da, time_dim, col_dims, slice_dims)
    _validate_no_cluster_config_weights(tsam_kwargs)
    per_dim_weights = _normalize_weights(weights, da, col_dims)
    active_coords = _normalize_cluster_on(cluster_on, da, col_dims)
    _validate_extremes_with_cluster_on(tsam_kwargs, active_coords, da)
    _force_preserve_n_clusters(tsam_kwargs)

    if not slice_dims:
        return _aggregate_single(
            da,
            n_clusters,
            time_dim,
            col_dims,
            per_dim_weights,
            active_coords,
            tsam_kwargs,
            resolved_dim_names,
        )

    slice_coords = {d: da.coords[d].values for d in slice_dims}
    slice_keys = list(itertools.product(*(slice_coords[d] for d in slice_dims)))

    results: list[AggregationResult] = []

    for key in slice_keys:
        sel = dict(zip(slice_dims, key, strict=True))
        da_slice = da.sel(sel)
        r = _aggregate_single(
            da_slice,
            n_clusters,
            time_dim,
            col_dims,
            per_dim_weights,
            active_coords,
            tsam_kwargs,
            resolved_dim_names,
        )
        results.append(r)

    # Validate consistent cluster counts (can differ with extremes="append")
    _validate_consistent_cluster_counts(results, slice_keys)

    return _concat_results(results, slice_dims, slice_coords, slice_keys)


def _resolve_cluster_dim(
    cluster_dim: Sequence[str] | str,
) -> list[str]:
    """Resolve cluster_dim to a list of dimension names."""
    if isinstance(cluster_dim, str):
        return [cluster_dim]
    return list(cluster_dim)


def _infer_slice_dims(
    da: xr.DataArray,
    time_dim: str,
    col_dims: list[str],
) -> list[str]:
    """Infer slice dims: everything not time_dim or column dims."""
    exclude = {time_dim, *col_dims}
    return [str(d) for d in da.dims if d not in exclude]


def _validate_time_dim(da: xr.DataArray, time_dim: str) -> None:
    if time_dim not in da.dims:
        msg = f"time_dim {time_dim!r} not in DataArray dims {set(da.dims)}"
        raise ValueError(msg)


def _validate_no_cluster_config_weights(
    tsam_kwargs: dict[str, Any],
) -> None:
    """Reject deprecated weights in ClusterConfig.

    ``ClusterConfig.weights`` was a deprecated v3 field; tsam v4 removed it
    entirely (constructing ``ClusterConfig(weights=...)`` raises ``TypeError``
    before reaching here). ``getattr`` keeps this a no-op on v4, where the
    field no longer exists.
    """
    cluster_config = tsam_kwargs.get("cluster")
    if (
        cluster_config is not None
        and getattr(cluster_config, "weights", None) is not None
    ):
        msg = (
            "ClusterConfig.weights is deprecated in tsam and not "
            "supported by tsam_xarray. Use the top-level 'weights' "
            "parameter of aggregate() instead."
        )
        raise ValueError(msg)


def _validate_extremes_with_cluster_on(
    tsam_kwargs: dict[str, Any],
    active_coords: dict[str, set[str]] | None,
    da: xr.DataArray,
) -> None:
    """Reject extremes settings incompatible with the cluster_on transfer.

    cluster_on clusters on the active subset and transfers the result to the
    carried columns via ``ClusteringResult.apply()``. Two extremes settings can
    fail to survive that transfer:

    - ``method="replace"`` builds a hybrid representative (some columns from the
      medoid, some from the extreme period). On tsam versions that store the
      injection (FZJ-IEK3-VSA/tsam#410), apply() replays it and the transfer is
      exact, so 'replace' is allowed. On older tsam, apply() silently falls back
      to the medoid — rather than degrade quietly, error and point to ``weights``,
      which de-emphasises a column without excluding it (tsam clamps a low weight
      to a minimal one, so the column stays in the single aggregation pass and
      'replace' remains reproducible).
    - An ExtremeConfig that references a coordinate cluster_on excluded: those
      columns never enter the clustering, so tsam can't identify extremes on
      them (it would raise a misleading "not found in data"). Surface the real
      cause instead.
    """
    if active_coords is None:
        return
    extremes = tsam_kwargs.get("extremes")
    if extremes is None:
        return

    if (
        getattr(extremes, "method", None) == "replace"
        and not _clustering_supports_replace_transfer()
    ):
        msg = (
            "extremes method 'replace' is not supported together with "
            "cluster_on on this tsam version. cluster_on fully excludes the "
            "carried columns and transfers the clustering to them, which this "
            "tsam cannot reproduce for the hybrid 'replace' representative. "
            "Upgrade tsam to a version with transferable 'replace' "
            "(FZJ-IEK3-VSA/tsam#410), or reduce a column's influence without "
            "excluding it by giving it a low 'weights' value instead of using "
            "cluster_on (weights never removes a column entirely, so 'replace' "
            "stays reproducible)."
        )
        raise ValueError(msg)

    passive_coords: set[str] = set()
    for dim, active_set in active_coords.items():
        all_coords = {str(c) for c in da.coords[dim].values}
        passive_coords |= all_coords - active_set

    referenced = (
        set(extremes.max_value)
        | set(extremes.min_value)
        | set(extremes.max_period)
        | set(extremes.min_period)
    )
    excluded = referenced & passive_coords
    if excluded:
        msg = (
            f"extremes references coordinates {excluded} that cluster_on "
            "excluded from the clustering. Extreme periods can only be "
            "identified on clustered-on columns — add these coordinates to "
            "cluster_on, or remove them from the ExtremeConfig."
        )
        raise ValueError(msg)


def _validate(
    da: xr.DataArray,
    time_dim: str,
    col_dims: list[str],
    slice_dims: list[str],
) -> None:
    dims = set(da.dims)
    for d in col_dims:
        if d not in dims:
            msg = f"cluster_dim entry {d!r} not in DataArray dims {dims}"
            raise ValueError(msg)
        if d == time_dim:
            msg = "cluster_dim and time_dim must not overlap"
            raise ValueError(msg)


def _validate_dim_names(
    dim_names: DimNames,
    time_dim: str,
    col_dims: list[str],
    slice_dims: list[str],
) -> None:
    """Reject output dimension names that collide with input dimensions."""
    input_dims = {time_dim, *col_dims, *slice_dims}
    conflict = input_dims & set(dim_names.as_tuple())
    if conflict:
        msg = (
            f"Output dimension names {conflict} collide with input dimension "
            "names. Rename them in your input DataArray, or pass a DimNames "
            "with different names via dim_names=."
        )
        raise ValueError(msg)


def _validate_data(
    da: xr.DataArray,
    time_dim: str,
    col_dims: list[str],
    slice_dims: list[str],
) -> xr.DataArray:
    """Validate data values, dtypes, and coordinates.

    Returns the (possibly computed) DataArray.
    """
    # Dask arrays — compute before other checks
    if hasattr(da.data, "dask"):
        warnings.warn(
            "DataArray is backed by dask. Computing eagerly for tsam.",
            stacklevel=3,
        )
        da = da.compute()

    # Numeric dtype
    if not np.issubdtype(da.dtype, np.number):
        msg = (
            f"DataArray dtype must be numeric, got {da.dtype}. Convert to float first."
        )
        raise TypeError(msg)

    # Datetime time coordinate
    time_dtype = da.coords[time_dim].dtype
    if not np.issubdtype(time_dtype, np.datetime64):
        msg = (
            f"time_dim {time_dim!r} must have datetime coordinates, "
            f"got dtype {time_dtype}"
        )
        raise TypeError(msg)

    # NaN check
    if da.isnull().any():
        msg = "DataArray contains NaN values. Clean your data before aggregating."
        raise ValueError(msg)

    # Regular time frequency
    time_vals = da.coords[time_dim].values
    if len(time_vals) > 1:
        diffs = np.diff(time_vals)
        if not np.all(diffs == diffs[0]):
            msg = (
                f"time_dim {time_dim!r} must have regular spacing. "
                "Found irregular time intervals."
            )
            raise ValueError(msg)

    return da


def _validate_consistent_cluster_counts(
    results: list[AggregationResult],
    slice_keys: list[tuple[Any, ...]],
) -> None:
    """Validate all slices produced the same number of clusters."""
    counts = {k: r.n_clusters for k, r in zip(slice_keys, results, strict=True)}
    unique = set(counts.values())
    if len(unique) > 1:
        msg = (
            "Slices produced different cluster counts: "
            f"{counts}. This happens with additive extremes "
            "(ExtremeConfig(method='append' / 'new_cluster')) on "
            "a tsam without preserve_n_clusters. Upgrade tsam to "
            "a version with count-stable extremes "
            "(FZJ-IEK3-VSA/tsam#410), which the wrapper enables "
            "automatically, or use method='replace' or aggregate "
            "slices separately."
        )
        raise ValueError(msg)


def _to_dataframe(
    da: xr.DataArray,
    time_dim: str,
    col_dims: list[str],
) -> pd.DataFrame:
    """Convert DataArray to DataFrame for tsam."""
    if not col_dims:
        s = da.to_pandas()
        if isinstance(s, pd.Series):
            name = da.name or "value"
            return s.to_frame(name=str(name))
        return pd.DataFrame(s)

    if len(col_dims) > 1:
        da = da.stack(_column=col_dims)
        col_dim = "_column"
    else:
        col_dim = col_dims[0]

    da_t = da.transpose(time_dim, col_dim)
    return pd.DataFrame(da_t.to_pandas())


def _representatives_to_da(
    df: pd.DataFrame,
    col_dims: list[str],
    dim_names: DimNames,
) -> xr.DataArray:
    """Convert cluster_representatives DataFrame to DataArray."""
    df = df.copy()
    # With segmentation, index has 3 levels: (cluster, segment_step, segment_duration)
    # Without: 2 levels: (cluster, timestep)
    if isinstance(df.index, pd.MultiIndex) and df.index.nlevels == 3:
        df.index = df.index.droplevel(2)  # drop segment_duration
    df.index.names = [dim_names.cluster, dim_names.timestep]

    if not col_dims:
        clusters = df.index.get_level_values(0).unique()
        timesteps = df.index.get_level_values(1).unique()
        values = df.values.squeeze(axis=1).reshape(len(clusters), len(timesteps))
        return xr.DataArray(
            values,
            dims=[dim_names.cluster, dim_names.timestep],
            coords={dim_names.cluster: clusters, dim_names.timestep: timesteps},
        )

    stacked = df.stack(df.columns.names, future_stack=True)
    da: xr.DataArray = stacked.to_xarray()  # type: ignore[assignment]
    return da


def _segment_durations_to_da(
    raw_durations: tuple[tuple[int, ...], ...] | None,
    dim_names: DimNames,
) -> xr.DataArray | None:
    """Convert tsam segment_durations to DataArray."""
    if raw_durations is None:
        return None
    data = np.array(raw_durations)  # (n_clusters, n_segments)
    return xr.DataArray(
        data,
        dims=[dim_names.cluster, dim_names.timestep],
        coords={
            dim_names.cluster: np.arange(data.shape[0]),
            dim_names.timestep: np.arange(data.shape[1]),
        },
    )


def _reconstructed_to_da(
    df: pd.DataFrame,
    time_dim: str,
    col_dims: list[str],
) -> xr.DataArray:
    """Convert reconstructed DataFrame to DataArray."""
    df = df.copy()
    df.index.name = time_dim

    if not col_dims:
        return xr.DataArray(
            df.values.squeeze(axis=1),
            dims=[time_dim],
            coords={time_dim: df.index},
        )

    stacked = df.stack(df.columns.names, future_stack=True)
    da: xr.DataArray = stacked.to_xarray()  # type: ignore[assignment]
    return da


def _metric_to_da(
    series: pd.Series[float],
    col_dims: list[str],
    column_names: list[str] | None = None,
) -> xr.DataArray:
    """Convert an accuracy metric Series to DataArray."""
    if not col_dims:
        return xr.DataArray(float(series.iloc[0]))
    series = series.copy()
    if isinstance(series.index, pd.MultiIndex):
        if column_names is not None:
            series.index = series.index.set_names(column_names)
    elif series.index.name is None:
        series.index.name = col_dims[0]
    return xr.DataArray(series.to_xarray())


def _validate_dim_coord_mapping(
    mapping: dict[str, Any],
    da: xr.DataArray,
    col_dims: list[str],
    label: str,
) -> None:
    """Validate a ``{dim: coords}`` mapping references real dims and coords.

    ``coords`` may be any iterable of coordinate names (a list, or the keys
    of a ``{coord: weight}`` dict). Shared by ``weights`` and ``cluster_on``.
    """
    extra_dims = set(mapping.keys()) - set(col_dims)
    if extra_dims:
        msg = (
            f"{label} has unknown dims {extra_dims}, "
            f"must be subset of cluster_dim {col_dims}"
        )
        raise ValueError(msg)

    for dim_name, coords in mapping.items():
        valid_coords = set(str(c) for c in da.coords[dim_name].values)
        unknown = set(str(c) for c in coords) - valid_coords
        if unknown:
            msg = (
                f"{label} has unknown coords {unknown} for dim {dim_name!r}, "
                f"valid coords: {sorted(valid_coords)}"
            )
            raise ValueError(msg)


def _normalize_weights(
    weights: dict[str, float] | dict[str, dict[str, float]] | None,
    da: xr.DataArray,
    col_dims: list[str],
) -> dict[str, dict[str, float]] | None:
    """Normalize weights to dict-of-dicts and validate dims/coords."""
    if weights is None or not weights:
        return None

    first_val = next(iter(weights.values()))
    if isinstance(first_val, dict):
        # Dict-of-dicts — validate all values are dicts
        for _key, val in weights.items():
            if not isinstance(val, dict):
                msg = (
                    "Mixed weights format: all values must be dicts. "
                    'Use {"dim": {"coord": weight}} for all entries.'
                )
                raise ValueError(msg)
        per_dim_weights: dict[str, dict[str, float]] = weights  # type: ignore[assignment]
    else:
        # Simple dict — requires single cluster_dim
        if len(col_dims) != 1:
            msg = (
                "Simple dict weights require a single cluster_dim. "
                "For multiple cluster_dim, use dict-of-dicts: "
                '{"dim_name": {"coord": weight}}.'
            )
            raise ValueError(msg)
        per_dim_weights = {col_dims[0]: weights}  # type: ignore[dict-item]

    _validate_dim_coord_mapping(per_dim_weights, da, col_dims, "weights")
    return per_dim_weights


def _normalize_cluster_on(
    cluster_on: ClusterOn,
    da: xr.DataArray,
    col_dims: list[str],
) -> dict[str, set[str]] | None:
    """Normalize cluster_on to a per-dim set of eligible coords.

    A list/str form requires a single cluster_dim. Returns ``None``
    when nothing is restricted (cluster on everything).
    """
    if cluster_on is None:
        return None

    if isinstance(cluster_on, dict):
        per_dim: dict[str, list[str]] = {
            k: [str(c) for c in v] for k, v in cluster_on.items()
        }
    else:
        if len(col_dims) != 1:
            msg = (
                "List-form cluster_on requires a single cluster_dim. "
                "For multiple cluster_dim, use a dict: "
                '{"dim_name": ["coord", ...]}.'
            )
            raise ValueError(msg)
        coords = [cluster_on] if isinstance(cluster_on, str) else list(cluster_on)
        per_dim = {col_dims[0]: [str(c) for c in coords]}

    _validate_dim_coord_mapping(per_dim, da, col_dims, "cluster_on")

    # An empty coord list for any restricted dim leaves no column to cluster
    # on (the stacked columns are the full coordinate grid). Fail here, before
    # any aggregation runs, rather than deep in the per-slice loop.
    if any(not coords for coords in per_dim.values()):
        msg = (
            "cluster_on selected no columns — nothing to cluster on. "
            "Select at least one coordinate present in the data."
        )
        raise ValueError(msg)

    return {d: set(cs) for d, cs in per_dim.items()}


def _translate_weights(
    weights: dict[str, dict[str, float]],
    df: pd.DataFrame,
    col_dims: list[str],
) -> dict[Hashable, float]:
    """Translate per-dim weights to flat column weights for tsam."""
    flat: dict[Hashable, float] = {}
    for col in df.columns:
        w = 1.0
        if isinstance(col, tuple):
            for dim_name, coord_val in zip(col_dims, col, strict=True):
                if dim_name in weights:
                    w *= weights[dim_name].get(str(coord_val), 1.0)
        else:
            dim_name = col_dims[0]
            if dim_name in weights:
                w *= weights[dim_name].get(str(col), 1.0)
        flat[col] = w
    return flat


# tsam.aggregate() kwargs that ClusteringResult.apply() also accepts. Only
# these are forwarded to apply() when re-aggregating passive columns onto a
# clustering built from the active subset; the rest (period_duration, cluster,
# segments, extremes, ...) are already baked into the stored clustering.
_APPLY_KWARGS = frozenset(
    {"temporal_resolution", "round_decimals", "numerical_tolerance"}
)


def _active_columns(
    df: pd.DataFrame,
    active_coords: dict[str, set[str]] | None,
    col_dims: list[str],
) -> list[Hashable]:
    """Columns that drive the clustering, given a cluster_on selection.

    A column is active only if, for every restricted dim, its coordinate is
    in that dim's eligible set; unrestricted dims impose no constraint. With
    no restriction (``active_coords is None``) every column is active. The
    remaining columns are *passive*: still aggregated and reconstructed, but
    excluded from the cluster distances.
    """
    if active_coords is None:
        return list(df.columns)

    def is_active(col: Hashable) -> bool:
        pairs = (
            zip(col_dims, col, strict=True)
            if isinstance(col, tuple)
            else [(col_dims[0], col)]
        )
        return all(
            str(coord) in active_coords[dim]
            for dim, coord in pairs
            if dim in active_coords
        )

    return [col for col in df.columns if is_active(col)]


def _aggregate_single(
    da: xr.DataArray,
    n_clusters: int,
    time_dim: str,
    col_dims: list[str],
    weights: dict[str, dict[str, float]] | None,
    active_coords: dict[str, set[str]] | None,
    tsam_kwargs: dict[str, Any],
    dim_names: DimNames,
) -> AggregationResult:
    """Run a single tsam aggregation on a DataArray.

    When ``cluster_on`` restricts the clustering, the clustering runs on
    the active subset only, then is applied back to the full frame so the
    passive columns still get representatives and reconstruction.
    """
    df = _to_dataframe(da, time_dim, col_dims)

    tsam_weights: dict[Hashable, float] | None = None
    if weights is not None:
        tsam_weights = _translate_weights(weights, df, col_dims)

    active_cols = _active_columns(df, active_coords, col_dims)

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=".*sorted alphabetically.*",
            category=FutureWarning,
        )
        if len(active_cols) == len(df.columns):
            tsam_result = tsam.aggregate(
                df,
                n_clusters,
                weights=tsam_weights,  # type: ignore[arg-type]
                **tsam_kwargs,
            )
        else:
            active_weights = (
                None
                if tsam_weights is None
                else {c: tsam_weights[c] for c in active_cols}
            )
            clustering = tsam.aggregate(
                df[active_cols],
                n_clusters,
                weights=active_weights,  # type: ignore[arg-type]
                **tsam_kwargs,
            ).clustering
            apply_kwargs = {k: v for k, v in tsam_kwargs.items() if k in _APPLY_KWARGS}
            tsam_result = clustering.apply(df, **apply_kwargs)

    return _result_from_tsam(tsam_result, da, df, time_dim, col_dims, dim_names)


def _result_from_tsam(
    tsam_result: Any,
    da: xr.DataArray,
    df: pd.DataFrame,
    time_dim: str,
    col_dims: list[str],
    dim_names: DimNames,
) -> AggregationResult:
    """Build an AggregationResult from a tsam aggregation result."""
    typical = _representatives_to_da(
        tsam_result.cluster_representatives, col_dims, dim_names
    )

    def _make_reconstructed() -> xr.DataArray:
        rec = _reconstructed_to_da(tsam_result.reconstructed, time_dim, col_dims)
        return rec.transpose(*da.dims).reindex_like(da)

    cw = _cluster_counts(tsam_result)
    cluster_ids = np.array(sorted(cw.keys()))
    cluster_counts_da = xr.DataArray(
        np.array([cw[k] for k in cluster_ids]),
        dims=[dim_names.cluster],
        coords={dim_names.cluster: cluster_ids},
    )

    assignments_da = xr.DataArray(
        tsam_result.cluster_assignments, dims=[dim_names.period]
    )

    col_names: list[str] | None = None
    if isinstance(df.columns, pd.MultiIndex):
        col_names = [str(n) for n in df.columns.names]

    def _make_accuracy() -> AccuracyMetrics:
        return AccuracyMetrics(
            rmse=_metric_to_da(tsam_result.accuracy.rmse, col_dims, col_names),
            mae=_metric_to_da(tsam_result.accuracy.mae, col_dims, col_names),
            rmse_duration=_metric_to_da(
                tsam_result.accuracy.rmse_duration, col_dims, col_names
            ),
            weighted_rmse=xr.DataArray(tsam_result.accuracy.weighted_rmse),
            weighted_mae=xr.DataArray(tsam_result.accuracy.weighted_mae),
            weighted_rmse_duration=xr.DataArray(
                tsam_result.accuracy.weighted_rmse_duration
            ),
        )

    seg_durations = _segment_durations_to_da(tsam_result.segment_durations, dim_names)

    from tsam_xarray._clustering import ClusteringResult

    clustering_info = ClusteringResult(
        time_dim=time_dim,
        cluster_dim=col_dims,
        slice_dims=[],
        clusterings={(): tsam_result.clustering},
        dim_names=dim_names,
    )

    return AggregationResult(
        cluster_representatives=typical,
        cluster_assignments=assignments_da,
        cluster_counts=cluster_counts_da,
        segment_durations=seg_durations,
        _accuracy_factory=_make_accuracy,
        _reconstructed_factory=_make_reconstructed,
        _concurrency_factory=lambda: _concurrency_metrics(tsam_result),
        original=da,
        clustering=clustering_info,
    )


def _make_dim_index(
    slice_coords: dict[str, Any],
    dim: str,
) -> pd.Index:
    """Create a pd.Index for a slice dimension."""
    return pd.Index(slice_coords[dim], name=dim)  # type: ignore[no-any-return]


def _concat_along_dims(
    arrays: list[xr.DataArray],
    slice_dims: list[str],
    slice_coords: dict[str, Any],
) -> xr.DataArray:
    """Concat arrays along one or more slice dims."""
    if len(slice_dims) == 1:
        return xr.concat(arrays, dim=_make_dim_index(slice_coords, slice_dims[0]))
    it = iter(arrays)

    def _nest(dims: list[str]) -> list[Any]:
        if len(dims) == 1:
            return [next(it) for _ in slice_coords[dims[0]]]
        return [_nest(dims[1:]) for _ in slice_coords[dims[0]]]

    nested: Any = _nest(slice_dims)

    def _recursive_concat(node: Any, dims: list[str]) -> xr.DataArray:
        dim = dims[0]
        idx = _make_dim_index(slice_coords, dim)
        if len(dims) == 1:
            return xr.concat(node, dim=idx)  # type: ignore[no-any-return]
        children = [_recursive_concat(child, dims[1:]) for child in node]
        return xr.concat(children, dim=idx)

    return _recursive_concat(nested, slice_dims)


def _concat_concurrency(
    results: list[AggregationResult],
    slice_dims: list[str],
    slice_coords: dict[str, Any],
) -> ConcurrencyMetrics | None:
    """Concatenate per-slice concurrency metrics, or None if any slice lacks them."""
    metrics = [m for m in (r.concurrency for r in results) if m is not None]
    if len(metrics) != len(results):
        return None
    return ConcurrencyMetrics(
        correlation_error=_concat_along_dims(
            [m.correlation_error for m in metrics], slice_dims, slice_coords
        ),
        rank_correlation_error=_concat_along_dims(
            [m.rank_correlation_error for m in metrics], slice_dims, slice_coords
        ),
    )


def _concat_results(
    results: list[AggregationResult],
    slice_dims: list[str],
    slice_coords: dict[str, Any],
    slice_keys: list[tuple[Any, ...]],
) -> AggregationResult:
    """Concatenate per-slice results along slice dims."""

    def _field(field_name: str) -> xr.DataArray:
        arrays = [getattr(r, field_name) for r in results]
        return _concat_along_dims(arrays, slice_dims, slice_coords)

    def _optional_field(field_name: str) -> xr.DataArray | None:
        arrays = [getattr(r, field_name) for r in results]
        if arrays[0] is None:
            return None
        return _concat_along_dims(arrays, slice_dims, slice_coords)

    def _acc_field(field_name: str) -> xr.DataArray:
        arrays = [getattr(r.accuracy, field_name) for r in results]
        return _concat_along_dims(arrays, slice_dims, slice_coords)

    # Merge per-slice clusterings into one
    from tsam_xarray._clustering import ClusteringResult, _native_key

    first = results[0]
    merged_clusterings: dict[tuple[Hashable, ...], Any] = {}
    for r, key in zip(results, slice_keys, strict=True):
        for cr in r.clustering.clusterings.values():
            merged_clusterings[_native_key(key)] = cr

    merged_clustering = ClusteringResult(
        time_dim=first.clustering.time_dim,
        cluster_dim=first.clustering.cluster_dim,
        slice_dims=slice_dims,
        clusterings=merged_clusterings,
        dim_names=first.clustering.dim_names,
    )

    return AggregationResult(
        cluster_representatives=_field("cluster_representatives"),
        cluster_assignments=_field("cluster_assignments"),
        cluster_counts=_field("cluster_counts"),
        segment_durations=_optional_field("segment_durations"),
        _accuracy_factory=lambda: AccuracyMetrics(
            rmse=_acc_field("rmse"),
            mae=_acc_field("mae"),
            rmse_duration=_acc_field("rmse_duration"),
            weighted_rmse=_concat_along_dims(
                [r.accuracy.weighted_rmse for r in results],
                slice_dims,
                slice_coords,
            ),
            weighted_mae=_concat_along_dims(
                [r.accuracy.weighted_mae for r in results],
                slice_dims,
                slice_coords,
            ),
            weighted_rmse_duration=_concat_along_dims(
                [r.accuracy.weighted_rmse_duration for r in results],
                slice_dims,
                slice_coords,
            ),
        ),
        _reconstructed_factory=lambda: _field("reconstructed"),
        _concurrency_factory=lambda: _concat_concurrency(
            results, slice_dims, slice_coords
        ),
        original=_field("original"),
        clustering=merged_clustering,
        is_transferred=first.is_transferred,
    )
