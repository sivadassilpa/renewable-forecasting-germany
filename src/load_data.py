from pathlib import Path
from io import StringIO

import requests
import urllib3
import pandas as pd


urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

START_DATE = "2019-01-01"
END_DATE = "2019-12-31"

OPSD_URL = "https://data.open-power-system-data.org/time_series/latest/time_series_60min_singleindex.csv"

GERMANY_WEATHER_POINTS = {
    "berlin": {"lat": 52.5200, "lon": 13.4050},
    "hamburg": {"lat": 53.5511, "lon": 9.9937},
    "munich": {"lat": 48.1351, "lon": 11.5820},
    "cologne": {"lat": 50.9375, "lon": 6.9603},
    "frankfurt": {"lat": 50.1109, "lon": 8.6821},
}


def load_generation_data() -> pd.DataFrame:
    print("Downloading OPSD generation data...")

    response = requests.get(OPSD_URL, verify=False, timeout=120)
    response.raise_for_status()

    df = pd.read_csv(StringIO(response.text))

    df["utc_timestamp"] = pd.to_datetime(
        df["utc_timestamp"], utc=True
    ).dt.tz_localize(None)

    cols = [
        "DE_solar_generation_actual",
        "DE_wind_generation_actual",
    ]

    df = df[["utc_timestamp"] + cols].copy()

    start = pd.Timestamp(START_DATE)
    end = pd.Timestamp(END_DATE) + pd.Timedelta(hours=23)

    df = df[
        (df["utc_timestamp"] >= start)
        & (df["utc_timestamp"] <= end)
    ].copy()

    df = df.rename(
        columns={
            "DE_solar_generation_actual": "target_solar_generation",
            "DE_wind_generation_actual": "target_wind_generation",
        }
    )

    df.to_parquet(DATA_DIR / "generation_targets.parquet", index=False)

    print(f"Saved generation data: {df.shape}")
    return df


def load_open_meteo_weather_for_point(name: str, lat: float, lon: float) -> pd.DataFrame:
    print(f"Downloading Open-Meteo weather for {name}...")

    url = "https://archive-api.open-meteo.com/v1/archive"

    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": START_DATE,
        "end_date": END_DATE,
        "timezone": "UTC",
        "hourly": ",".join(
            [
                "temperature_2m",
                "relative_humidity_2m",
                "precipitation",
                "cloud_cover",
                "wind_speed_10m",
                "wind_speed_100m",
                "wind_direction_10m",
                "wind_direction_100m",
                "shortwave_radiation",
                "direct_radiation",
                "diffuse_radiation",
                "surface_pressure",
            ]
        ),
    }

    response = requests.get(url, params=params, timeout=120)
    response.raise_for_status()

    data = response.json()
    df = pd.DataFrame(data["hourly"])

    df["time"] = pd.to_datetime(df["time"], utc=True).dt.tz_localize(None)
    df = df.rename(columns={"time": "utc_timestamp"})

    rename_map = {
        col: f"{name}_{col}"
        for col in df.columns
        if col != "utc_timestamp"
    }

    df = df.rename(columns=rename_map)

    return df


def load_weather_data() -> pd.DataFrame:
    weather_dfs = []

    for name, coords in GERMANY_WEATHER_POINTS.items():
        weather_dfs.append(
            load_open_meteo_weather_for_point(
                name=name,
                lat=coords["lat"],
                lon=coords["lon"],
            )
        )

    weather = weather_dfs[0]

    for df_point in weather_dfs[1:]:
        weather = weather.merge(df_point, on="utc_timestamp", how="outer")

    weather = weather.sort_values("utc_timestamp").reset_index(drop=True)

    weather.to_parquet(DATA_DIR / "weather_features.parquet", index=False)

    print(f"Saved weather data: {weather.shape}")
    return weather


def build_modeling_dataset() -> pd.DataFrame:
    generation = load_generation_data()
    weather = load_weather_data()

    print("Merging generation and weather data...")

    df = generation.merge(weather, on="utc_timestamp", how="inner")
    df = df.sort_values("utc_timestamp").reset_index(drop=True)

    df["hour"] = df["utc_timestamp"].dt.hour
    df["dayofweek"] = df["utc_timestamp"].dt.dayofweek
    df["month"] = df["utc_timestamp"].dt.month
    df["dayofyear"] = df["utc_timestamp"].dt.dayofyear

    for target in ["target_solar_generation", "target_wind_generation"]:
        df[f"{target}_lag_1h"] = df[target].shift(1)
        df[f"{target}_lag_24h"] = df[target].shift(24)
        df[f"{target}_rolling_24h_mean"] = (
            df[target].shift(1).rolling(24).mean()
        )

    df = df.dropna().reset_index(drop=True)

    df.to_parquet(DATA_DIR / "modeling_dataset.parquet", index=False)
    df.to_csv(DATA_DIR / "modeling_dataset.csv", index=False)

    print(f"Saved final modeling dataset: {df.shape}")
    print(df.head())

    return df


if __name__ == "__main__":
    build_modeling_dataset()