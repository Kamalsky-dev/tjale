"""Degree-day indices from daily air temperature: the physical drivers for seasonal baselines.

Stefan-type reasoning: frost (or thaw) penetration depth grows roughly with the square root
of the accumulated freezing (or thawing) degree-days, so seasonal heave and thaw settlement
are modelled against sqrt(ADDF) and sqrt(ADDT) rather than a fixed sinusoid.

* ADDF: accumulated degree-days of frost, sum of max(0, -T), restarting each frost season
  (default: 1 August).
* ADDT: accumulated degree-days of thaw, sum of max(0, T), restarting each calendar year
  (default: 1 January). In mild coastal winters this also counts winter thaw days; that is a
  known simplification, revisited when the B2 baseline is fitted.

Short gaps (<= ``max_fill_days``) are linearly interpolated. Longer gaps add nothing to the
sums and are counted in ``missing_days_season`` so a fit can down-weight those seasons.
"""

from __future__ import annotations

import polars as pl


def _season_start_year(col: pl.Expr, start_month: int) -> pl.Expr:
    return pl.when(col.dt.month() >= start_month).then(col.dt.year()).otherwise(col.dt.year() - 1)


def degree_days(
    daily: pl.DataFrame,
    frost_season_start_month: int = 8,
    thaw_season_start_month: int = 1,
    max_fill_days: int = 3,
) -> pl.DataFrame:
    """``daily`` needs ``station_id, date, t_mean_c``; returns one row per station and day."""
    out = []
    for (station,), part in daily.group_by(["station_id"], maintain_order=True):
        full = pl.DataFrame(
            {"date": pl.date_range(part["date"].min(), part["date"].max(), "1d", eager=True)}
        )
        g = (
            full.join(part.select("date", "t_mean_c"), on="date", how="left")
            .with_columns(pl.col("t_mean_c").alias("t_raw"))
            .with_columns(pl.col("t_mean_c").interpolate())
        )
        # Undo interpolation inside long gaps.
        run = (pl.col("t_raw").is_null() != pl.col("t_raw").is_null().shift(1)).cum_sum()
        g = g.with_columns(run.alias("_run")).with_columns(
            pl.len().over("_run").alias("_run_len")
        ).with_columns(
            pl.when(pl.col("t_raw").is_null() & (pl.col("_run_len") > max_fill_days))
            .then(None)
            .otherwise(pl.col("t_mean_c"))
            .alias("t_mean_c")
        )
        g = g.with_columns(
            _season_start_year(pl.col("date"), frost_season_start_month).alias("frost_season"),
            _season_start_year(pl.col("date"), thaw_season_start_month).alias("thaw_season"),
            (-pl.col("t_mean_c")).clip(lower_bound=0).fill_null(0).alias("_f"),
            pl.col("t_mean_c").clip(lower_bound=0).fill_null(0).alias("_t"),
        ).with_columns(
            pl.col("_f").cum_sum().over("frost_season").alias("addf"),
            pl.col("_t").cum_sum().over("thaw_season").alias("addt"),
            pl.col("t_mean_c").is_null().cast(pl.Int32).sum().over("frost_season")
            .alias("missing_days_season"),
        ).with_columns(
            pl.col("addf").sqrt().alias("sqrt_addf"),
            pl.col("addt").sqrt().alias("sqrt_addt"),
            pl.lit(station).alias("station_id"),
        )
        out.append(
            g.select("station_id", "date", "t_mean_c", "frost_season", "addf", "addt",
                     "sqrt_addf", "sqrt_addt", "missing_days_season")
        )
    return pl.concat(out)


def season_summary(dd: pl.DataFrame) -> pl.DataFrame:
    """Per station and frost season: freezing index (max ADDF) and frost days."""
    return (
        dd.group_by(["station_id", "frost_season"])
        .agg(
            pl.col("addf").max().round(1).alias("freezing_index_degC_days"),
            (pl.col("t_mean_c") < 0).sum().alias("frost_days"),
            pl.col("missing_days_season").first(),
        )
        .sort(["station_id", "frost_season"])
    )
