"""Optional WAQI snapshot. This feed is separate from historical city_day.csv."""

import csv
import os
import sys
import time
from pathlib import Path

import requests

CITIES = (
    "london",
    "new-york",
    "los-angeles",
    "paris",
    "beijing",
    "delhi",
    "tokyo",
    "seoul",
    "shanghai",
    "berlin",
)


def fetch_city(city: str, token: str) -> dict:
    response = requests.get(
        f"https://api.waqi.info/feed/{city}/",
        params={"token": token},
        timeout=(5, 15),
        allow_redirects=False,
    )
    if response.status_code != 200:
        raise ValueError("WAQI request failed")
    payload = response.json()
    if payload.get("status") != "ok":
        raise ValueError("WAQI returned no observation")
    data = payload["data"]
    lat, lon = data["city"]["geo"]
    values = data.get("iaqi", {})
    return {
        "City": city,
        "AQI": data["aqi"],
        **{
            name: values.get(key, {}).get("v")
            for name, key in (
                ("PM2.5", "pm25"),
                ("PM10", "pm10"),
                ("NO2", "no2"),
                ("SO2", "so2"),
                ("O3", "o3"),
            )
        },
        "Lat": lat,
        "Lon": lon,
    }


def main() -> int:
    token = os.environ.get("WAQI_TOKEN", "").strip()
    if not token:
        sys.exit("Set WAQI_TOKEN to collect live data.")
    rows = []
    for city in CITIES:
        try:
            rows.append(fetch_city(city, token))
        except (
            requests.RequestException,
            KeyError,
            TypeError,
            ValueError,
            AttributeError,
        ):
            # Request exceptions can contain the token-bearing URL.
            print(f"Unable to retrieve data for {city}", file=sys.stderr)
        time.sleep(1)
    if rows:
        with Path("waqi_city_data.csv").open(
            "w", newline="", encoding="utf-8"
        ) as output:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return int(len(rows) != len(CITIES))


if __name__ == "__main__":
    sys.exit(main())
