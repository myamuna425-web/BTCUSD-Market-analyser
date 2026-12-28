# ============================================================
# STEP 9I.1 — PRACTICAL MARKET DATA ACQUISITION
# ============================================================

from pathlib import Path
import time
import hashlib
import json

import requests
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent

API_URL = (
    "https://api.india.delta.exchange"
    "/v2/history/candles"
)

SYMBOL = "BTCUSD"

HISTORY_BARS = 4096

BATCH_SIZE = 1500

INTERVAL_SECONDS = 900

COLUMNS = [
    "time",
    "open",
    "high",
    "low",
    "close",
    "volume"
]

START = time.perf_counter()


# ============================================================
# 01. VALIDATION HELPERS
# ============================================================

def require(condition, message):

    if not condition:

        raise RuntimeError(message)


# ============================================================
# 02. ORIGINAL DECISION BOUNDARY
# ============================================================

def get_decision_time():

    now = pd.Timestamp.now(tz="UTC")

    # Preserve the original hourly decision boundary.
    # Allow 30 seconds for exchange candle publication.

    decision = (
        now - pd.Timedelta(seconds=30)
    ).floor("h")

    return decision


# ============================================================
# 03. PUBLIC API REQUEST
# ============================================================

def fetch_batch(session, start, end):

    params = {

        "symbol": SYMBOL,

        "resolution": "15m",

        "start": int(start.timestamp()),

        "end": int(end.timestamp())

    }

    last_error = None

    for attempt in range(3):

        try:

            response = session.get(

                API_URL,

                params=params,

                headers={
                    "Accept": "application/json"
                },

                timeout=30

            )

            response.raise_for_status()

            payload = response.json()

            require(
                payload.get("success") is True,
                "Delta API returned unsuccessful response"
            )

            rows = payload.get("result")

            require(
                isinstance(rows, list) and len(rows) > 0,
                "Empty market data response"
            )

            frame = pd.DataFrame(rows)

            require(
                set(COLUMNS).issubset(frame.columns),
                "Required OHLCV columns missing"
            )

            return frame[COLUMNS].copy()

        except Exception as error:

            last_error = error

            if attempt < 2:

                time.sleep(2 ** attempt)

    raise RuntimeError(
        f"Market data request failed: {last_error}"
    )


# ============================================================
# 04. FETCH COMPLETE MARKET HISTORY
# ============================================================

def fetch_history(decision_time=None):

    decision = (

        get_decision_time()

        if decision_time is None

        else pd.Timestamp(decision_time)

    )

    require(
        decision.tzinfo is not None,
        "Decision timestamp must be timezone-aware"
    )

    decision = decision.tz_convert("UTC")

    require(
        decision == decision.floor("h"),
        "Original hourly decision boundary violated"
    )

    require(
        decision <= get_decision_time(),
        "Decision time is not yet available"
    )

    start = decision - pd.Timedelta(
        minutes=15 * HISTORY_BARS
    )

    frames = []

    batch_count = 0

    with requests.Session() as session:

        for offset in range(
            0, HISTORY_BARS, BATCH_SIZE
        ):

            count = min(

                BATCH_SIZE,

                HISTORY_BARS - offset

            )

            batch_start = start + pd.Timedelta(
                minutes=15 * offset
            )

            batch_end = batch_start + pd.Timedelta(
                minutes=15 * (count - 1)
            )

            frame = fetch_batch(

                session,

                batch_start,

                batch_end

            )

            frames.append(frame)

            batch_count += 1

            print(

                f"Batch {batch_count}: "
                f"{len(frame)} candles received"

            )

            time.sleep(0.25)

    history = pd.concat(
        frames,
        ignore_index=True
    )

    history["time"] = pd.to_datetime(

        pd.to_numeric(
            history["time"],
            errors="raise"
        ),

        unit="s",

        utc=True

    )

    for column in COLUMNS[1:]:

        history[column] = pd.to_numeric(

            history[column],

            errors="raise"

        )

    # Remove candles outside the requested interval.

    history = history.loc[

        (history["time"] >= start)

        &

        (
            history["time"]
            + pd.Timedelta(minutes=15)
            <= decision
        )

    ].copy()

    # Remove only identical duplicate records.

    history = history.drop_duplicates()

    require(
        not history["time"].duplicated().any(),
        "Conflicting duplicate candle timestamps"
    )

    history = history.sort_values(
        "time"
    ).reset_index(drop=True)

    return history, decision


# ============================================================
# 05. HIGHER TIMEFRAME VALIDATION
# ============================================================

def aggregate_completed(
    history,
    decision,
    timeframe_hours
):

    frame = history.copy()

    frequency = f"{timeframe_hours}h"

    frame["bucket"] = frame["time"].dt.floor(
        frequency
    )

    grouped = frame.groupby(
        "bucket",
        sort=True
    )

    result = grouped.agg(

        open=("open", "first"),

        high=("high", "max"),

        low=("low", "min"),

        close=("close", "last"),

        volume=("volume", "sum"),

        candle_count=("time", "size")

    ).reset_index()

    result["close_time"] = (

        result["bucket"]

        + pd.Timedelta(hours=timeframe_hours)

    )

    expected_count = timeframe_hours * 4

    result = result.loc[

        (result["candle_count"] == expected_count)

        &

        (result["close_time"] <= decision)

    ].copy()

    return result.reset_index(drop=True)


# ============================================================
# 06. MARKET DATA VALIDATION
# ============================================================

def validate_history(history, decision):

    checks = []

    def check(name, condition):

        require(
            bool(condition),
            f"FAIL: {name}"
        )

        checks.append(name)

    check(
        "Required columns",
        list(history.columns) == COLUMNS
    )

    check(
        "Required candle count",
        len(history) == HISTORY_BARS
    )

    check(
        "No missing values",
        not history.isna().any().any()
    )

    check(
        "Unique timestamps",
        history["time"].is_unique
    )

    check(
        "Chronological ordering",
        history["time"].is_monotonic_increasing
    )

    check(
        "Continuous 15M candles",
        history["time"].diff().dropna().eq(
            pd.Timedelta(minutes=15)
        ).all()
    )

    check(
        "15M timestamp alignment",
        history["time"].eq(
            history["time"].dt.floor("15min")
        ).all()
    )

    check(
        "UTC timestamps",
        str(history["time"].dt.tz) == "UTC"
    )

    check(
        "Exact history start",
        history.iloc[0]["time"]
        == decision - pd.Timedelta(
            minutes=15 * HISTORY_BARS
        )
    )

    check(
        "Exact decision endpoint",
        history.iloc[-1]["time"]
        + pd.Timedelta(minutes=15)
        == decision
    )

    check(
        "Completed candles only",
        (
            history["time"]
            + pd.Timedelta(minutes=15)
            <= decision
        ).all()
    )

    check(
        "Finite OHLCV values",
        np.isfinite(
            history[COLUMNS[1:]].to_numpy(
                dtype=float
            )
        ).all()
    )

    check(
        "Positive market prices",
        (
            history[
                ["open", "high", "low", "close"]
            ] > 0
        ).all().all()
    )

    check(
        "Valid candle highs",
        (
            history["high"]
            >= history[["open", "close"]].max(axis=1)
        ).all()
    )

    check(
        "Valid candle lows",
        (
            history["low"]
            <= history[["open", "close"]].min(axis=1)
        ).all()
    )

    check(
        "Non-negative volume",
        history["volume"].ge(0).all()
    )

    check(
        "Original hourly decision boundary",
        decision == decision.floor("h")
    )

    # --------------------------------------------------------
    # Reconstruct higher timeframes for validation.
    # The original feature engine remains unchanged.
    # --------------------------------------------------------

    hourly = aggregate_completed(
        history, decision, 1
    )

    four_hourly = aggregate_completed(
        history, decision, 4
    )

    check(
        "Complete 1H candles",
        len(hourly) == 1024
        and hourly["candle_count"].eq(4).all()
    )

    check(
        "Complete 4H candles",
        len(four_hourly) in (255, 256)
        and four_hourly["candle_count"].eq(16).all()
    )

    check(
        "1H endpoint",
        hourly.iloc[-1]["close_time"] == decision
    )

    check(
        "4H endpoint",
        four_hourly.iloc[-1]["close_time"]
        == decision.floor("4h")
    )

    check(
        "No future higher-timeframe candles",
        hourly["close_time"].le(decision).all()
        and four_hourly["close_time"].le(decision).all()
    )

    check(
        "Continuous higher timeframes",
        hourly["bucket"].diff().dropna().eq(
            pd.Timedelta(hours=1)
        ).all()
        and
        four_hourly["bucket"].diff().dropna().eq(
            pd.Timedelta(hours=4)
        ).all()
    )

    return {

        "checks": len(checks),

        "15M": history,

        "1H": hourly,

        "4H": four_hourly

    }


# ============================================================
# 07. SAVE INDEPENDENT MARKET SNAPSHOT
# ============================================================

def save_snapshot(history, decision):

    output_dir = ROOT / "Practical_Market_Test"

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    stamp = decision.strftime(
        "%Y%m%d_%H%M%S_UTC"
    )

    csv_path = output_dir / (
        f"BTCUSD_15M_{stamp}.csv"
    )

    metadata_path = output_dir / (
        f"BTCUSD_Metadata_{stamp}.json"
    )

    csv_data = history.to_csv(
        index=False
    ).encode("utf-8")

    fingerprint = hashlib.sha256(
        csv_data
    ).hexdigest()

    metadata = {

        "symbol": SYMBOL,

        "exchange": "Delta Exchange India",

        "price_type": "TRADED",

        "resolution": "15m",

        "decision_time": decision.isoformat(),

        "rows": len(history),

        "sha256": fingerprint,

        "completed_candles_only": True,

        "purpose": "PRACTICAL_DIAGNOSTIC",

        "trade_authorized": False

    }

    # Never overwrite an existing market snapshot.

    if csv_path.exists():

        require(
            csv_path.read_bytes() == csv_data,
            "Existing snapshot differs from new data"
        )

    else:

        csv_path.write_bytes(csv_data)

    if metadata_path.exists():

        existing = json.loads(
            metadata_path.read_text(
                encoding="utf-8"
            )
        )

        require(
            existing == metadata,
            "Existing snapshot metadata differs"
        )

    else:

        metadata_path.write_text(

            json.dumps(metadata, indent=2),

            encoding="utf-8"

        )

    return csv_path, fingerprint


# ============================================================
# 08. MAIN EXECUTION
# ============================================================

def main():

    print("=" * 65)

    print("STEP 9I.1 - PRACTICAL MARKET DATA")

    print("=" * 65)

    history, decision = fetch_history()

    validation = validate_history(
        history,
        decision
    )

    snapshot, fingerprint = save_snapshot(
        history,
        decision
    )

    hourly = validation["1H"]

    four_hourly = validation["4H"]

    print("\n" + "=" * 65)

    print("FINAL SUMMARY")

    print("=" * 65)

    print(
        f"Validation checks: "
        f"{validation['checks']}/23"
    )

    print("Exchange: Delta Exchange India")

    print("Symbol:", SYMBOL)

    print("Price type: TRADED")

    print("Decision time UTC:", decision)

    print(
        "Decision time IST:",
        decision.tz_convert("Asia/Kolkata")
    )

    print("15M candles:", len(history))

    print("1H candles:", len(hourly))

    print("4H candles:", len(four_hourly))

    print(
        "History start:",
        history.iloc[0]["time"]
    )

    print(
        "Last completed close:",
        history.iloc[-1]["close"]
    )

    print("Missing candles: 0")

    print("Duplicate timestamps: 0")

    print("Incomplete candles used: NO")

    print("Future candles used: NO")

    print("Original hourly boundary: PRESERVED")

    print("Snapshot:", snapshot.name)

    print("Snapshot SHA256:", fingerprint)

    print("Original research files modified: NO")

    print("Model inference performed: NO")

    print("New training: NO")

    print("Automatic trading: NO")

    print(
        "Runtime:",
        round(time.perf_counter() - START, 2),
        "seconds"
    )

    print("PRACTICAL MARKET DATA: PASSED")

    print("=" * 65)


if __name__ == "__main__":

    main()