#!/usr/bin/env python3
"""
02_merge_weather_features.py

Merge cached weather data with the project dataset and construct the weather
features used in the optimized pipeline.

Inputs:
    Data/1-first stage after aggregation/model_first_stage.csv
    weather_cache/wilaya_01.csv ... weather_cache/wilaya_48.csv

Output:
    Data/2-second stage after external data integration/model_second_stage_optimized.csv

Usage:
    python 02_merge_weather_features.py

Optional:
    python 02_merge_weather_features.py \
        --input model_first_stage.csv \
        --cache-dir weather_cache \
        --output processed/model_second_stage_optimized.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = PROJECT_ROOT / "Data"
DEFAULT_INPUT = DATA_ROOT / "1-first stage after aggregation" / "model_first_stage.csv"
DEFAULT_OUTPUT = DATA_ROOT / "2-second stage after external data integration" / "model_second_stage_optimized.csv"


CACHE_REQUIRED_COLUMNS = [
    "date",
    "wilaya_num",
    "climate_zone",
    "temperature_2m_max",
    "temperature_2m_min",
    "temperature_2m_mean",
    "apparent_temperature_max",
    "precipitation_sum",
    "windspeed_10m_max",
    "sunshine_duration",
    "humidity_2m",
    "weather_code",
]

WEATHER_SOURCE_COLUMNS = [
    "temperature_2m_max",
    "temperature_2m_min",
    "temperature_2m_mean",
    "apparent_temperature_max",
    "precipitation_sum",
    "windspeed_10m_max",
    "sunshine_duration",
    "climate_zone",
    "humidity_2m",
    "weather_code",
]

ENGINEERED_WEATHER_COLUMNS = [
    "weather_condition",
    "is_clear",
    "is_cloudy",
    "is_rainy",
    "is_snowing",
    "is_thunderstorm",
    "dew_point",
    "heat_index",
    "temp_seasonal_deviation",
    "temp_zone_normalized",
    "humidity_discomfort",
    "weather_severity",
    "temperature_2m_mean_rolling_3d",
    "temperature_2m_mean_rolling_7d",
    "precipitation_sum_rolling_3d",
    "precipitation_sum_rolling_7d",
    "humidity_2m_rolling_3d",
    "humidity_2m_rolling_7d",
    "day_of_week",
    "is_weekend",
    "day_of_year",
    "month",
    "quarter",
    "temp_humidity_interaction",
    "temp_rainy_interaction",
    "humidity_rainy_interaction",
    "temp_weekend_interaction",
    "rainy_summer_indicator",
]


def decode_weather_code(code) -> str:
    """Convert WMO/Open-Meteo weather code into a compact condition category."""
    if pd.isna(code):
        return "unknown"

    code = int(code)
    if code == 0:
        return "clear"
    if code in (1, 2, 3):
        return "partly_cloudy"
    if code in (45, 48):
        return "foggy"
    if code in (51, 53, 55):
        return "drizzle"
    if code in (61, 63, 65):
        return "rain"
    if code in (71, 73, 75):
        return "snow"
    if code in (80, 81, 82):
        return "rain_showers"
    if code in (85, 86):
        return "snow_showers"
    if code in (95, 96, 99):
        return "thunderstorm"
    return "unknown"


def calculate_dew_point(temp_c, humidity_pct) -> float:
    """Calculate dew point in Celsius using the Magnus approximation."""
    if pd.isna(temp_c) or pd.isna(humidity_pct) or humidity_pct <= 0:
        return np.nan
    a = 17.27
    b = 237.7
    alpha = ((a * temp_c) / (b + temp_c)) + np.log(humidity_pct / 100.0)
    return (b * alpha) / (a - alpha)


def calculate_heat_index(temp_c, humidity_pct) -> float:
    """Calculate heat index in Celsius using temperature and humidity."""
    if pd.isna(temp_c) or pd.isna(humidity_pct):
        return np.nan
    if temp_c <= 26.7:
        return temp_c

    temp_f = temp_c * 9.0 / 5.0 + 32.0
    rh = humidity_pct
    c1, c2, c3, c4, c5, c6, c7, c8, c9 = (
        -42.379,
        2.04901523,
        10.14333127,
        -0.22475541,
        -0.00683783,
        -0.05481717,
        0.00122874,
        0.00085282,
        -0.00000199,
    )
    heat_index_f = (
        c1
        + c2 * temp_f
        + c3 * rh
        + c4 * temp_f * rh
        + c5 * temp_f**2
        + c6 * rh**2
        + c7 * temp_f**2 * rh
        + c8 * temp_f * rh**2
        + c9 * temp_f**2 * rh**2
    )
    return (heat_index_f - 32.0) * 5.0 / 9.0


def load_weather_cache(cache_dir: Path) -> pd.DataFrame:
    """Load and concatenate all wilaya weather cache files."""
    cache_files = sorted(cache_dir.glob("wilaya_*.csv"))
    if not cache_files:
        raise FileNotFoundError(f"No wilaya_*.csv files found in {cache_dir}")

    frames = []
    for file_path in cache_files:
        frame = pd.read_csv(file_path, parse_dates=["date"])
        missing = [col for col in CACHE_REQUIRED_COLUMNS if col not in frame.columns]
        if missing:
            raise ValueError(
                f"Cache file {file_path} is missing columns {missing}. "
                "Run 01_fetch_weather_data.py again; use --force if needed."
            )
        frames.append(frame[CACHE_REQUIRED_COLUMNS])

    weather = pd.concat(frames, ignore_index=True)
    weather["date"] = pd.to_datetime(weather["date"]).dt.normalize()
    weather["wilaya_num"] = pd.to_numeric(weather["wilaya_num"], errors="coerce").astype("Int64")
    weather = weather.dropna(subset=["date", "wilaya_num"])
    weather["wilaya_num"] = weather["wilaya_num"].astype(int)
    weather = weather.drop_duplicates(subset=["wilaya_num", "date"], keep="last")
    return weather


def derive_wilaya_num(df: pd.DataFrame, dou_col: str) -> pd.DataFrame:
    """Derive wilaya_num from dou_code using the project convention."""
    if dou_col not in df.columns:
        raise ValueError(f"Input dataset is missing required column: {dou_col}")
    out = df.copy()
    out["dou_code_num"] = pd.to_numeric(out[dou_col], errors="coerce").astype("Int64")
    out["wilaya_num"] = (out["dou_code_num"] // 10).astype("Int64")
    return out


def drop_existing_weather_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Remove existing weather columns to avoid duplicate suffixes when rerunning."""
    cols_to_drop = [
        col for col in WEATHER_SOURCE_COLUMNS + ENGINEERED_WEATHER_COLUMNS
        if col in df.columns
    ]
    if cols_to_drop:
        return df.drop(columns=cols_to_drop)
    return df


def add_weather_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create the optimized weather features from merged weather source columns."""
    out = df.copy()

    out["weather_condition"] = out["weather_code"].apply(decode_weather_code)
    out["is_clear"] = (out["weather_condition"] == "clear").astype(int)
    out["is_cloudy"] = out["weather_condition"].isin(["partly_cloudy", "foggy"]).astype(int)
    out["is_rainy"] = out["weather_condition"].isin(["drizzle", "rain", "rain_showers"]).astype(int)
    out["is_snowing"] = out["weather_condition"].isin(["snow", "snow_showers"]).astype(int)
    out["is_thunderstorm"] = (out["weather_condition"] == "thunderstorm").astype(int)

    out["dew_point"] = [
        calculate_dew_point(temp, humidity)
        for temp, humidity in zip(out["temperature_2m_mean"], out["humidity_2m"])
    ]
    out["heat_index"] = [
        calculate_heat_index(temp, humidity)
        for temp, humidity in zip(out["temperature_2m_mean"], out["humidity_2m"])
    ]

    out["humidity_discomfort"] = out["humidity_2m"] * out["temperature_2m_mean"] / 100.0

    out["day_of_week"] = out["date"].dt.dayofweek
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)
    out["day_of_year"] = out["date"].dt.dayofyear
    out["month"] = out["date"].dt.month
    out["quarter"] = out["date"].dt.quarter

    monthly_mean = out.groupby("month")["temperature_2m_mean"].transform("mean")
    out["temp_seasonal_deviation"] = out["temperature_2m_mean"] - monthly_mean

    def zscore(group: pd.DataFrame) -> pd.Series:
        std = group["temperature_2m_mean"].std()
        if pd.isna(std) or std == 0:
            return pd.Series(0.0, index=group.index)
        return (group["temperature_2m_mean"] - group["temperature_2m_mean"].mean()) / std

    out["temp_zone_normalized"] = out.groupby("climate_zone", group_keys=False).apply(zscore)

    out["weather_severity"] = 0
    out.loc[out["is_cloudy"] == 1, "weather_severity"] = 20
    out.loc[out["is_rainy"] == 1, "weather_severity"] = 60
    out.loc[out["is_snowing"] == 1, "weather_severity"] = 80
    out.loc[out["is_thunderstorm"] == 1, "weather_severity"] = 100
    extreme_temp = (out["temperature_2m_mean"] > 40) | (out["temperature_2m_mean"] < 0)
    out.loc[extreme_temp, "weather_severity"] = (out.loc[extreme_temp, "weather_severity"] + 30).clip(upper=100)

    original_index = out.index
    out = out.sort_values(["wilaya_num", "date"]).copy()
    for source_col in ["temperature_2m_mean", "precipitation_sum", "humidity_2m"]:
        out[f"{source_col}_rolling_3d"] = out.groupby("wilaya_num")[source_col].transform(
            lambda s: s.rolling(window=3, min_periods=1).mean()
        )
        out[f"{source_col}_rolling_7d"] = out.groupby("wilaya_num")[source_col].transform(
            lambda s: s.rolling(window=7, min_periods=1).mean()
        )
    out = out.loc[original_index]

    out["temp_humidity_interaction"] = out["temperature_2m_mean"] * out["humidity_2m"] / 100.0
    out["temp_rainy_interaction"] = out["temperature_2m_mean"] * out["is_rainy"]
    out["humidity_rainy_interaction"] = out["humidity_2m"] * out["is_rainy"] / 100.0
    out["temp_weekend_interaction"] = out["temperature_2m_mean"] * out["is_weekend"]
    out["rainy_summer_indicator"] = (out["is_rainy"] * out["month"].isin([6, 7, 8]).astype(int)).astype(int)

    return out


def validate_merge(input_df: pd.DataFrame, merged_df: pd.DataFrame, weather_df: pd.DataFrame) -> None:
    """Check row preservation, wilaya coverage, and weather coverage."""
    if len(input_df) != len(merged_df):
        raise RuntimeError(f"Row count changed: input={len(input_df):,}, merged={len(merged_df):,}")

    dataset_wilayas = set(int(x) for x in input_df["wilaya_num"].dropna().unique())
    weather_wilayas = set(int(x) for x in weather_df["wilaya_num"].dropna().unique())
    missing_wilayas = sorted(dataset_wilayas - weather_wilayas)
    if missing_wilayas:
        raise RuntimeError(f"Missing weather cache for wilayas: {missing_wilayas}")

    coverage = merged_df["temperature_2m_mean"].notna().mean() * 100.0
    humidity_coverage = merged_df["humidity_2m"].notna().mean() * 100.0
    code_coverage = merged_df["weather_code"].notna().mean() * 100.0

    print(f"temperature coverage: {coverage:.2f}%")
    print(f"humidity coverage:    {humidity_coverage:.2f}%")
    print(f"weather-code coverage:{code_coverage:.2f}%")

    if coverage < 95 or humidity_coverage < 95 or code_coverage < 95:
        print("warning: coverage below 95%; check cache date range and completeness")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge cached weather and construct optimized weather features.")
    parser.add_argument("--input", default=str(DEFAULT_INPUT), help="Dataset before weather integration.")
    parser.add_argument("--cache-dir", default="weather_cache", help="Directory containing wilaya cache files.")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Output dataset path.")
    parser.add_argument("--date-col", default="date", help="Date column in input dataset.")
    parser.add_argument("--dou-col", default="dou_code", help="DOU code column in input dataset.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    cache_dir = Path(args.cache_dir)
    output_path = Path(args.output)

    print("=" * 90)
    print("WEATHER MERGE AND FEATURE ENGINEERING")
    print("=" * 90)
    print(f"input: {input_path}")
    print(f"cache: {cache_dir}")
    print(f"output: {output_path}")

    try:
        df = pd.read_csv(input_path, parse_dates=[args.date_col], low_memory=False)
        df = df.rename(columns={args.date_col: "date"})
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()
        df = derive_wilaya_num(df, args.dou_col)
        df = drop_existing_weather_columns(df)

        weather = load_weather_cache(cache_dir)
        weather_wilayas = weather["wilaya_num"].nunique()
        print(f"input rows: {len(df):,}")
        print(f"weather rows: {len(weather):,}")
        print(f"weather wilayas: {weather_wilayas}/48")

        merge_columns = ["date", "wilaya_num"] + WEATHER_SOURCE_COLUMNS
        merged = df.merge(
            weather[merge_columns],
            on=["wilaya_num", "date"],
            how="left",
            validate="many_to_one",
        )

        validate_merge(df, merged, weather)
        final_df = add_weather_features(merged)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        final_df.to_csv(output_path, index=False)

    except Exception as exc:
        print(f"error: {exc}")
        sys.exit(1)

    print("\n" + "=" * 90)
    print("MERGE SUMMARY")
    print("=" * 90)
    print(f"rows: {len(final_df):,}")
    print(f"columns: {len(final_df.columns):,}")
    print(f"output: {output_path}")
    print("status: OK")


if __name__ == "__main__":
    main()
