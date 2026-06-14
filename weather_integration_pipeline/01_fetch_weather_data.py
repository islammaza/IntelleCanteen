#!/usr/bin/env python3
"""
01_fetch_weather_data.py

Fetch historical weather data for the 48 Algerian wilayas and store one
CSV file per wilaya in the weather cache.

The cache contains the meteorological source variables required by the
weather integration and optimized feature engineering pipeline.

Output files:
    weather_cache/wilaya_01.csv
    weather_cache/wilaya_02.csv
    ...
    weather_cache/wilaya_48.csv

Each cached file contains:
    date
    wilaya_num
    climate_zone
    temperature_2m_max
    temperature_2m_min
    temperature_2m_mean
    apparent_temperature_max
    precipitation_sum
    windspeed_10m_max
    sunshine_duration
    humidity_2m
    weather_code

Usage:
    python 01_fetch_weather_data.py

Optional:
    python 01_fetch_weather_data.py --force
    python 01_fetch_weather_data.py --start-date 2023-12-12 --end-date 2026-04-10
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Dict, Tuple

import pandas as pd
import requests


API_URL = "https://archive-api.open-meteo.com/v1/archive"
TIMEZONE = "Africa/Algiers"

DAILY_VARIABLES = [
    "temperature_2m_max",
    "temperature_2m_min",
    "temperature_2m_mean",
    "apparent_temperature_max",
    "precipitation_sum",
    "windspeed_10m_max",
    "sunshine_duration",
]

HOURLY_VARIABLES = [
    "relative_humidity_2m",
    "weather_code",
]

CACHE_COLUMNS = [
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

# wilaya_num: (wilaya_name, latitude, longitude, climate_zone)
WILAYAS: Dict[int, Tuple[str, float, float, str]] = {
    1: ("Adrar", 27.87, -0.29, "saharan"),
    2: ("Chlef", 36.16, 1.33, "coastal"),
    3: ("Laghouat", 33.80, 2.86, "semi_arid"),
    4: ("Oum El Bouaghi", 35.87, 7.11, "highland"),
    5: ("Batna", 35.56, 6.17, "highland"),
    6: ("Bejaia", 36.75, 5.08, "coastal"),
    7: ("Biskra", 34.85, 5.73, "semi_arid"),
    8: ("Bechar", 31.62, -2.22, "saharan"),
    9: ("Blida", 36.47, 2.83, "coastal"),
    10: ("Bouira", 36.37, 3.90, "highland"),
    11: ("Tamanrasset", 22.79, 5.52, "saharan"),
    12: ("Tebessa", 35.40, 8.12, "highland"),
    13: ("Tlemcen", 34.88, -1.31, "coastal"),
    14: ("Tiaret", 35.37, 1.32, "semi_arid"),
    15: ("Tizi Ouzou", 36.72, 4.05, "coastal"),
    16: ("Algiers", 36.74, 3.06, "coastal"),
    17: ("Djelfa", 34.67, 3.26, "semi_arid"),
    18: ("Jijel", 36.82, 5.77, "coastal"),
    19: ("Setif", 36.19, 5.41, "highland"),
    20: ("Saida", 34.84, 0.15, "semi_arid"),
    21: ("Skikda", 36.87, 6.91, "coastal"),
    22: ("Sidi Bel Abbes", 35.19, -0.63, "coastal"),
    23: ("Annaba", 36.90, 7.76, "coastal"),
    24: ("Guelma", 36.46, 7.43, "highland"),
    25: ("Constantine", 36.36, 6.61, "highland"),
    26: ("Medea", 36.26, 2.75, "highland"),
    27: ("Mostaganem", 35.93, 0.09, "coastal"),
    28: ("M'Sila", 35.70, 4.54, "semi_arid"),
    29: ("Mascara", 35.40, 0.14, "semi_arid"),
    30: ("Ouargla", 31.95, 5.32, "saharan"),
    31: ("Oran", 35.69, -0.63, "coastal"),
    32: ("El Bayadh", 33.68, 1.02, "semi_arid"),
    33: ("Illizi", 26.48, 8.48, "saharan"),
    34: ("Bordj Bou Arreridj", 36.07, 4.76, "highland"),
    35: ("Boumerdes", 36.76, 3.48, "coastal"),
    36: ("El Tarf", 36.77, 8.31, "coastal"),
    37: ("Tindouf", 27.67, -8.14, "saharan"),
    38: ("Tissemsilt", 35.61, 1.81, "semi_arid"),
    39: ("El Oued", 33.36, 6.86, "saharan"),
    40: ("Khenchela", 35.43, 7.14, "highland"),
    41: ("Souk Ahras", 36.29, 7.95, "highland"),
    42: ("Tipaza", 36.59, 2.45, "coastal"),
    43: ("Mila", 36.45, 6.26, "highland"),
    44: ("Ain Defla", 36.26, 1.97, "coastal"),
    45: ("Naama", 33.27, -0.31, "semi_arid"),
    46: ("Ain Temouchent", 35.30, -1.14, "coastal"),
    47: ("Ghardaia", 32.49, 3.67, "saharan"),
    48: ("Relizane", 35.74, 0.56, "coastal"),
}


def weather_code_mode(series: pd.Series):
    """Return the most frequent non-null weather code for a day."""
    values = series.dropna()
    if values.empty:
        return pd.NA
    modes = values.mode()
    return modes.iloc[0] if not modes.empty else values.iloc[0]


def cache_file_is_complete(path: Path) -> bool:
    """Check whether an existing cache file has the expected optimized columns."""
    if not path.exists():
        return False
    try:
        columns = set(pd.read_csv(path, nrows=5).columns)
    except Exception:
        return False
    return set(CACHE_COLUMNS).issubset(columns)


def build_daily_weather(data: dict, wilaya_num: int, climate_zone: str) -> pd.DataFrame:
    """Convert one Open-Meteo response to one daily dataframe."""
    if "daily" not in data:
        raise ValueError("API response does not contain daily data")
    if "hourly" not in data:
        raise ValueError("API response does not contain hourly data")

    daily = pd.DataFrame(data["daily"])
    daily["date"] = pd.to_datetime(daily["time"]).dt.normalize()
    daily = daily.drop(columns=["time"])

    hourly = pd.DataFrame(data["hourly"])
    hourly["date"] = pd.to_datetime(hourly["time"]).dt.normalize()

    hourly_daily = (
        hourly.groupby("date", as_index=False)
        .agg(
            humidity_2m=("relative_humidity_2m", "mean"),
            weather_code=("weather_code", weather_code_mode),
        )
    )

    weather = daily.merge(hourly_daily, on="date", how="left", validate="one_to_one")
    weather["wilaya_num"] = int(wilaya_num)
    weather["climate_zone"] = climate_zone

    for col in CACHE_COLUMNS:
        if col not in weather.columns:
            weather[col] = pd.NA

    return weather[CACHE_COLUMNS]


def fetch_wilaya(
    wilaya_num: int,
    wilaya_name: str,
    latitude: float,
    longitude: float,
    climate_zone: str,
    start_date: str,
    end_date: str,
    cache_dir: Path,
    timeout: int,
    max_retries: int,
    force: bool,
) -> bool:
    """Fetch weather for one wilaya and save it to weather_cache."""
    cache_file = cache_dir / f"wilaya_{wilaya_num:02d}.csv"

    if not force and cache_file_is_complete(cache_file):
        existing = pd.read_csv(cache_file, nrows=1)
        print(f"cached complete: wilaya {wilaya_num:02d} {wilaya_name}")
        return True

    if cache_file.exists() and not force:
        print(f"cache incomplete, refetching: wilaya {wilaya_num:02d} {wilaya_name}")

    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start_date,
        "end_date": end_date,
        "daily": ",".join(DAILY_VARIABLES),
        "hourly": ",".join(HOURLY_VARIABLES),
        "timezone": TIMEZONE,
    }

    for attempt in range(1, max_retries + 1):
        try:
            response = requests.get(API_URL, params=params, timeout=timeout)
            response.raise_for_status()
            weather = build_daily_weather(response.json(), wilaya_num, climate_zone)
            weather.to_csv(cache_file, index=False)
            print(f"fetched: wilaya {wilaya_num:02d} {wilaya_name} rows={len(weather):,}")
            return True
        except requests.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else "unknown"
            if status == 429 and attempt < max_retries:
                wait_seconds = 30 * (2 ** (attempt - 1))
                print(f"rate limit: wilaya {wilaya_num:02d}; retrying in {wait_seconds}s")
                time.sleep(wait_seconds)
                continue
            print(f"failed: wilaya {wilaya_num:02d} HTTP {status}")
            return False
        except Exception as exc:
            if attempt < max_retries:
                wait_seconds = 10 * attempt
                print(f"error: wilaya {wilaya_num:02d} attempt {attempt}: {exc}; retrying in {wait_seconds}s")
                time.sleep(wait_seconds)
                continue
            print(f"failed: wilaya {wilaya_num:02d}: {exc}")
            return False

    return False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fetch optimized weather source variables for Algerian wilayas.")
    parser.add_argument("--start-date", default="2023-12-12", help="Start date in YYYY-MM-DD format.")
    parser.add_argument("--end-date", default="2026-04-10", help="End date in YYYY-MM-DD format.")
    parser.add_argument("--cache-dir", default="weather_cache", help="Directory for cached wilaya CSV files.")
    parser.add_argument("--pause-seconds", type=float, default=8.0, help="Pause between wilaya API requests.")
    parser.add_argument("--timeout", type=int, default=60, help="HTTP timeout in seconds.")
    parser.add_argument("--max-retries", type=int, default=3, help="Maximum number of retries per wilaya.")
    parser.add_argument("--force", action="store_true", help="Refetch all wilayas even if cache files exist.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 90)
    print("WEATHER CACHE GENERATION")
    print("=" * 90)
    print(f"date range: {args.start_date} to {args.end_date}")
    print(f"cache dir: {cache_dir.resolve()}")
    print(f"daily variables: {', '.join(DAILY_VARIABLES)}")
    print("hourly variables: relative_humidity_2m, weather_code")
    print("cache humidity column: humidity_2m")
    print()

    failed = []
    items = sorted(WILAYAS.items())
    for index, (wilaya_num, (name, lat, lon, zone)) in enumerate(items, start=1):
        print(f"[{index:02d}/48]", end=" ")
        ok = fetch_wilaya(
            wilaya_num=wilaya_num,
            wilaya_name=name,
            latitude=lat,
            longitude=lon,
            climate_zone=zone,
            start_date=args.start_date,
            end_date=args.end_date,
            cache_dir=cache_dir,
            timeout=args.timeout,
            max_retries=args.max_retries,
            force=args.force,
        )
        if not ok:
            failed.append(wilaya_num)
        if index < len(items):
            time.sleep(args.pause_seconds)

    complete_files = [p for p in sorted(cache_dir.glob("wilaya_*.csv")) if cache_file_is_complete(p)]

    print("\n" + "=" * 90)
    print("FETCH SUMMARY")
    print("=" * 90)
    print(f"complete cache files: {len(complete_files)}/48")
    print(f"failed wilayas: {failed if failed else 'none'}")
    if len(complete_files) == 48 and not failed:
        print("status: OK")
    else:
        print("status: INCOMPLETE - rerun the script to resume or use --force")


if __name__ == "__main__":
    main()
