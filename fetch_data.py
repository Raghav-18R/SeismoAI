"""Download a reproducible USGS catalog snapshot without API keys."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen
from io import BytesIO
import json
import time
import pandas as pd

ROOT = Path(__file__).resolve().parent
BASE = "https://earthquake.usgs.gov/fdsnws/event/1/query"
BOUNDS = dict(minlatitude=24, maxlatitude=38, minlongitude=68, maxlongitude=98)
START = "2000-01-03"
DEFAULT_END = "2026-12-28"
MIN_MAG = 4.0

def fetch(start, end):
    params = dict(format="csv", starttime=start, endtime=end, minmagnitude=MIN_MAG,
                  orderby="time-asc", limit=20000, **BOUNDS)
    url = BASE + "?" + urlencode(params)
    for i in range(3):
        try:
            with urlopen(url, timeout=90) as response:
                df = pd.read_csv(BytesIO(response.read()))
            if len(df) >= 20000:
                raise ValueError("API limit reached; use shorter intervals.")
            print(f"Downloaded {start} – {end}: {len(df):,} rows", flush=True)
            return df, url
        except Exception:
            if i == 2: raise
            time.sleep(2**i)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--end", default=DEFAULT_END, help="Exclusive cutoff (UTC date)")
    args = parser.parse_args()
    end = date.fromisoformat(args.end)
    if end <= date.fromisoformat(START):
        raise ValueError("End must be after start")
    starts = [date.fromisoformat(START)]
    for y in range(2004, end.year + 1, 4):
        d = date(y,1,1)
        if d < end: starts.append(d)
    ends = starts[1:] + [end]
    with ThreadPoolExecutor(max_workers=4) as pool:
        pieces = list(pool.map(lambda p: fetch(*p), zip(starts, ends)))
    df = pd.concat([p[0] for p in pieces], ignore_index=True)
    df["time"] = pd.to_datetime(df.time, utc=True, format="mixed")
    df = df[(df.type == "earthquake") & (df.mag >= MIN_MAG) &
            (df.time >= pd.Timestamp(START, tz="UTC")) &
            (df.time < pd.Timestamp(end, tz="UTC")) &
            (df.latitude >= 24) & (df.latitude < 38) &
            (df.longitude >= 68) & (df.longitude < 98)]
    df = df.drop_duplicates("id").dropna(subset=["latitude","longitude","mag"]).sort_values("time")
    target = ROOT / "data"
    target.mkdir(exist_ok=True)
    df.to_csv(target/"earthquakes.csv", index=False)
    metadata = dict(source="USGS ComCat", documentation="https://earthquake.usgs.gov/fdsnws/event/1/",
                    start=START, cutoff_exclusive=str(end), minimum_magnitude=MIN_MAG,
                    bounds=BOUNDS, rows=len(df), retrieved_utc=pd.Timestamp.now(tz="UTC").isoformat(),
                    earliest_event=df.time.min().isoformat(), latest_event=df.time.max().isoformat(),
                    queries=[p[1] for p in pieces])
    (target/"catalog_metadata.json").write_text(json.dumps(metadata, indent=2))
    print(f"Saved {len(df):,} earthquakes.")
if __name__ == "__main__": main()
