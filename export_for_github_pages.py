import json
import os
import numpy as np
import pandas as pd

PRICE_CANDIDATES = [
    "brentcmdusd.csv",
    "brentcmdusd-m1-bid-2023-02-12-2026-06-06.csv",
]
EVENTS_CSV = "oil_events_step0_enriched.csv"
OUT_DIR = "site_data"
SPLIT_DATE = pd.Timestamp("2026-04-07")


def parse_utc_naive(series: pd.Series) -> pd.Series:
    if np.issubdtype(series.dtype, np.number):
        unit = "ms" if series.dropna().iloc[0] > 1e11 else "s"
        dt = pd.to_datetime(series, unit=unit, utc=True)
    else:
        dt = pd.to_datetime(series, utc=True)
    return dt.dt.tz_localize(None)


def resample_bars(df: pd.DataFrame, rule: str) -> list[dict]:
    if len(df) == 0:
        return []
    r = (
        df.set_index("ts")
        .resample(rule)
        .agg({"open": "first", "high": "max", "low": "min", "close": "last"})
        .dropna()
        .reset_index()
    )
    return [
        {
            "t": row["ts"].strftime("%Y-%m-%dT%H:%M:%S"),
            "o": round(float(row["open"]), 3),
            "h": round(float(row["high"]), 3),
            "l": round(float(row["low"]), 3),
            "c": round(float(row["close"]), 3),
        }
        for _, row in r.iterrows()
    ]


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    price_path = next((p for p in PRICE_CANDIDATES if os.path.exists(p)), None)
    if not price_path:
        raise FileNotFoundError(f"Missing price CSV. Checked: {PRICE_CANDIDATES}")
    if not os.path.exists(EVENTS_CSV):
        raise FileNotFoundError(f"Missing {EVENTS_CSV}")

    prices = pd.read_csv(price_path)
    prices.columns = [c.strip().lower() for c in prices.columns]
    ts_col = next(c for c in ["timestamp", "datetime", "date", "time"] if c in prices.columns)
    prices["ts"] = parse_utc_naive(prices[ts_col])
    prices = prices.sort_values("ts").drop_duplicates("ts").reset_index(drop=True)

    # 1. All-time overview bars (4h for whole history, 1h for recent/smooth zoom)
    all_4h = resample_bars(prices, "4h")
    all_1h = resample_bars(prices, "1h")
    with open(os.path.join(OUT_DIR, "prices_all.json"), "w", encoding="utf-8") as f:
        json.dump({"bars_4h": all_4h, "bars_1h": all_1h}, f, separators=(",", ":"))

    # 2. Events
    ev = pd.read_csv(EVENTS_CSV)
    ev["ts"] = parse_utc_naive(ev["ts"])
    ev = ev.sort_values("ts").reset_index(drop=True)

    lower_map = {c.lower(): c for c in ev.columns}
    text_col = next(
        (lower_map[k] for k in ["text", "headline", "message", "title", "content", "body", "news"] if k in lower_map),
        None,
    )
    chan_col = next(
        (lower_map[k] for k in ["channel", "source", "chat", "username", "channel_name"] if k in lower_map),
        None,
    )

    ev = pd.merge_asof(
        ev,
        prices[["ts", "close"]].rename(columns={"close": "event_price"}),
        on="ts",
        direction="nearest",
        tolerance=pd.Timedelta("30min"),
    ).dropna(subset=["event_price"]).reset_index(drop=True)

    ts_ns = prices["ts"].astype("int64").to_numpy()
    events_out = []
    windows_out = {}

    horizon_specs = [(1, "1min"), (2, "1min"), (4, "5min"), (24, "15min")]

    for idx, r in ev.iterrows():
        eid = int(idx)
        ev_ts = r["ts"]
        ign = None if pd.isna(r.get("ignition_ratio")) else round(float(r["ignition_ratio"]), 2)
        exc_1h = None if pd.isna(r.get("exc_1h")) else round(float(r["exc_1h"]), 2)
        exc_4h = None if pd.isna(r.get("exc_4h")) else round(float(r["exc_4h"]), 2)
        exc_24h = None if pd.isna(r.get("exc_24h")) else round(float(r["exc_24h"]), 2)
        r05 = None if pd.isna(r.get("abs_ret_0_5m_pct")) else round(float(r["abs_ret_0_5m_pct"]), 2)

        events_out.append(
            {
                "id": eid,
                "ts": ev_ts.strftime("%Y-%m-%dT%H:%M:%S"),
                "split": "test" if ev_ts >= SPLIT_DATE else "train",
                "channel": str(r[chan_col]) if chan_col else "unknown",
                "price": round(float(r["event_price"]), 3),
                "ign": ign,
                "r05": r05,
                "exc_1h": exc_1h,
                "exc_4h": exc_4h,
                "exc_24h": exc_24h,
                "med_1h_24h": None if pd.isna(r.get("med_1h_24h")) else round(float(r["med_1h_24h"]), 2),
                "med_1h_14d": None if pd.isna(r.get("med_1h_14d")) else round(float(r["med_1h_14d"]), 2),
                "med_1h_20d": None if pd.isna(r.get("med_1h_20d")) else round(float(r["med_1h_20d"]), 2),
                "med_1h_50d": None if pd.isna(r.get("med_1h_50d")) else round(float(r["med_1h_50d"]), 2),
                "text": str(r[text_col]) if text_col else "",
            }
        )

        w_map = {}
        for h, rule in horizon_specs:
            s_i = int(np.searchsorted(ts_ns, int((ev_ts - pd.Timedelta(hours=h)).value), side="left"))
            e_i = int(np.searchsorted(ts_ns, int((ev_ts + pd.Timedelta(hours=h)).value), side="right"))
            sub_p = prices.iloc[s_i:e_i]
            w_map[f"{h}h"] = resample_bars(sub_p, rule)
        windows_out[str(eid)] = w_map

    with open(os.path.join(OUT_DIR, "events.json"), "w", encoding="utf-8") as f:
        json.dump(events_out, f, separators=(",", ":"))

    with open(os.path.join(OUT_DIR, "event_windows.json"), "w", encoding="utf-8") as f:
        json.dump(windows_out, f, separators=(",", ":"))

    print("Exported site_data/prices_all.json, site_data/events.json, and site_data/event_windows.json")


if __name__ == "__main__":
    main()