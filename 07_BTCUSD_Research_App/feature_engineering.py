
"""
BTCUSD RESEARCH APP V3
============================================================
FILE 01: feature_engineering.py

Responsibilities:
    1. Validate historical BTCUSD OHLCV candles.
    2. Construct completed 15M, 1H and 4H candles.
    3. Generate Frozen25 features.
    4. Generate Lag140 features.
    5. Generate LagMomentum146 features.
    6. Construct provisional 64 x 38 DL sequences.
    7. Generate market context.
    8. Validate feature dimensions and causality.

Restrictions:
    - No model training.
    - No model weight modification.
    - No strategy modification.
    - No additional NO_TRADE filters.
    - No order execution.
    - DL inference requires original feature parity verification.
============================================================
"""

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import pandas as pd


# ============================================================
# 01. CONFIGURATION
# ============================================================

MODULE_VERSION = "3.0.0"

OHLCV = [
    "open",
    "high",
    "low",
    "close",
    "volume",
]

TIMEFRAMES = {
    "15M": ("15min", 1, 6),
    "1H": ("1h", 4, 12),
    "4H": ("4h", 16, 10),
}

DL_LOOKBACK = 64
DL_FEATURE_COUNT = 38

# Must not be treated as verified merely because shapes match.
DL_PARITY_VERIFIED = False


class FeatureEngineeringError(ValueError):
    """Invalid or insufficient market feature input."""


# ============================================================
# 02. FEATURE REGISTRIES
# ============================================================

FROZEN_FEATURE_GROUPS = {
    "15M": [
        "Candle_Range_ATR",
        "Candle_Body_ATR",
        "Upper_Wick_ATR",
        "Lower_Wick_ATR",
        "Volume_Ratio",
        "RSI14",
        "ATR_Percent",
        "Momentum_1H",
        "Momentum_2H",
        "Momentum_4H",
    ],
    "1H": [
        "Candle_Range_ATR",
        "Candle_Body_ATR",
        "Upper_Wick_ATR",
        "Lower_Wick_ATR",
        "Upper_Wick_Ratio",
        "Lower_Wick_Ratio",
        "Distance_To_Swing_High_ATR",
        "Distance_To_Swing_Low_ATR",
    ],
    "4H": [
        "ATR_Percent",
        "Upper_Wick_ATR",
        "Lower_Wick_ATR",
        "Efficiency_Ratio_24",
        "Plus_DI",
        "Minus_DI",
        "ADX14",
    ],
}

FROZEN25_FEATURES = [
    f"{tf}_{feature}"
    for tf, features in FROZEN_FEATURE_GROUPS.items()
    for feature in features
]

LAG_BASE_FEATURES = [
    "open_gap_pct",
    "high_move_pct",
    "low_move_pct",
    "close_move_pct",
    "log_volume_ratio",
]

LAG140_FEATURES = [
    f"{tf}_lag{lag:02d}_{feature}"
    for tf, (_, _, lookback) in TIMEFRAMES.items()
    for lag in range(lookback)
    for feature in LAG_BASE_FEATURES
]

MOMENTUM_PERIODS = {
    "S6_Momentum_Return_1H_Pct": 4,
    "S6_Momentum_Return_4H_Pct": 16,
    "S6_Momentum_Return_12H_Pct": 48,
    "S6_Momentum_Return_24H_Pct": 96,
}

MOMENTUM_FEATURES = list(MOMENTUM_PERIODS) + [
    "S6_Momentum_Change_1H_Pct",
    "S6_Momentum_Change_4H_Pct",
]

LAGMOMENTUM146_FEATURES = (
    LAG140_FEATURES + MOMENTUM_FEATURES
)

DL_15M_FEATURES = [
    "Return_1",
    "Range_ATR",
    "Body_ATR",
    "Upper_Wick_ATR",
    "Lower_Wick_ATR",
    "Volume_Ratio",
    "ATR_Percent",
    "Momentum_4",
    "Momentum_8",
    "Momentum_16",
]

DL_HTF_FEATURES = [
    "ATR_Percent",
    "Range_ATR",
    "Body_ATR",
    "Upper_Wick_ATR",
    "Lower_Wick_ATR",
    "Volume_Ratio",
    "Momentum_1",
    "Momentum_4",
    "Dist_Swing_High_ATR",
    "Dist_Swing_Low_ATR",
    "Efficiency_24",
    "Plus_DI",
    "Minus_DI",
    "ADX14",
]

DL_FEATURES = (
    [f"15M_{x}" for x in DL_15M_FEATURES]
    + [f"1H_{x}" for x in DL_HTF_FEATURES]
    + [f"4H_{x}" for x in DL_HTF_FEATURES]
)

assert len(FROZEN25_FEATURES) == 25
assert len(LAG140_FEATURES) == 140
assert len(LAGMOMENTUM146_FEATURES) == 146
assert len(DL_FEATURES) == 38


# ============================================================
# 03. OUTPUT CONTRACT
# ============================================================

@dataclass
class FeatureBundle:

    decision_time: pd.Timestamp

    source_times: Dict[str, pd.Timestamp]

    frozen25: pd.DataFrame

    lag140: pd.DataFrame

    lagmomentum146: pd.DataFrame

    dl_sequence: Optional[np.ndarray]

    dl_feature_names: list

    dl_sequence_times: Optional[pd.DatetimeIndex]

    market_context: dict

    candles: dict

    validation: dict


# ============================================================
# 04. TIMESTAMP VALIDATION
# ============================================================

def normalize_timestamp(value):

    timestamp = pd.Timestamp(value)

    if pd.isna(timestamp):
        raise FeatureEngineeringError(
            "Invalid decision timestamp."
        )

    if timestamp.tzinfo is None:
        raise FeatureEngineeringError(
            "Decision timestamp must include timezone."
        )

    return timestamp.tz_convert("UTC")


# ============================================================
# 05. HISTORICAL DATA VALIDATION
# ============================================================

def validate_candles(history, decision_time):

    if not isinstance(history, pd.DataFrame):
        raise FeatureEngineeringError(
            "History must be a pandas DataFrame."
        )

    required = ["time"] + OHLCV

    missing = set(required) - set(history.columns)

    if missing:
        raise FeatureEngineeringError(
            f"Missing columns: {sorted(missing)}"
        )

    decision_time = normalize_timestamp(decision_time)

    df = history[required].copy()

    df["time"] = pd.to_datetime(
        df["time"],
        utc=True,
        errors="raise",
    )

    if df["time"].isna().any():
        raise FeatureEngineeringError(
            "Missing candle timestamps."
        )

    df["close_time"] = (
        df["time"] + pd.Timedelta(minutes=15)
    )

    # Exclude all unfinished and future candles.
    df = df.loc[
        df["close_time"] <= decision_time
    ].copy()

    df = df.sort_values(
        "time"
    ).reset_index(drop=True)

    if df.empty:
        raise FeatureEngineeringError(
            "No completed candles available."
        )

    if df["time"].duplicated().any():
        raise FeatureEngineeringError(
            "Duplicate candle timestamps."
        )

    aligned = df["time"].eq(
        df["time"].dt.floor("15min")
    )

    if not aligned.all():
        raise FeatureEngineeringError(
            "Invalid 15M timestamp alignment."
        )

    for col in OHLCV:

        df[col] = pd.to_numeric(
            df[col],
            errors="raise",
        ).astype(float)

    if not np.isfinite(df[OHLCV].to_numpy()).all():
        raise FeatureEngineeringError(
            "Non-finite OHLCV values."
        )

    invalid_geometry = (
        (df["low"] <= 0)
        | (df["high"] < df["low"])
        | (
            df["high"]
            < df[["open", "close"]].max(axis=1)
        )
        | (
            df["low"]
            > df[["open", "close"]].min(axis=1)
        )
        | (df["volume"] < 0)
    )

    if invalid_geometry.any():
        raise FeatureEngineeringError(
            "Invalid OHLCV geometry."
        )

    gaps = df["time"].diff().dropna()

    if not gaps.eq(pd.Timedelta(minutes=15)).all():
        raise FeatureEngineeringError(
            "Missing historical candles detected."
        )

    expected_close = decision_time.floor("15min")

    if df["close_time"].iloc[-1] != expected_close:
        raise FeatureEngineeringError(
            "Latest completed 15M candle is missing."
        )

    return df


# ============================================================
# 06. TIMEFRAME AGGREGATION
# ============================================================

def aggregate_candles(df, timeframe):

    if timeframe not in TIMEFRAMES:
        raise FeatureEngineeringError(
            f"Unsupported timeframe: {timeframe}"
        )

    if timeframe == "15M":
        return df.copy()

    rule, expected_count, _ = TIMEFRAMES[timeframe]

    grouped = df.set_index("time").resample(
        rule,
        label="left",
        closed="left",
    )

    bars = grouped.agg({
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
    })

    counts = grouped["close"].count()

    bars = bars.loc[
        counts.eq(expected_count)
    ].copy()

    bars = bars.reset_index()

    bars["close_time"] = (
        bars["time"] + pd.Timedelta(rule)
    )

    if bars.empty:
        raise FeatureEngineeringError(
            f"Insufficient {timeframe} candles."
        )

    return bars


def build_timeframes(history, decision_time):

    df = validate_candles(
        history,
        decision_time,
    )

    return {
        tf: aggregate_candles(df, tf)
        for tf in TIMEFRAMES
    }


# ============================================================
# 07. INDICATOR UTILITIES
# ============================================================

def safe_divide(numerator, denominator):

    return numerator / denominator.replace(
        0, np.nan
    )


def true_range(frame):

    previous_close = frame["close"].shift(1)

    return pd.concat(
        [
            frame["high"] - frame["low"],
            (frame["high"] - previous_close).abs(),
            (frame["low"] - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)


def calculate_atr(frame, period=14):

    return true_range(frame).rolling(
        period,
        min_periods=period,
    ).mean()


def calculate_rsi(close, period=14):

    change = close.diff()

    average_gain = change.clip(
        lower=0
    ).ewm(
        alpha=1 / period,
        adjust=False,
        min_periods=period,
    ).mean()

    average_loss = (
        -change.clip(upper=0)
    ).ewm(
        alpha=1 / period,
        adjust=False,
        min_periods=period,
    ).mean()

    relative_strength = safe_divide(
        average_gain,
        average_loss,
    )

    return 100 - (
        100 / (1 + relative_strength)
    )


def calculate_di_adx(frame, period=14):

    tr = true_range(frame)

    up_move = frame["high"].diff()

    down_move = -frame["low"].diff()

    plus_dm = pd.Series(
        np.where(
            (up_move > down_move)
            & (up_move > 0),
            up_move,
            0.0,
        ),
        index=frame.index,
    )

    minus_dm = pd.Series(
        np.where(
            (down_move > up_move)
            & (down_move > 0),
            down_move,
            0.0,
        ),
        index=frame.index,
    )

    def smooth(series):

        return series.ewm(
            alpha=1 / period,
            adjust=False,
            min_periods=period,
        ).mean()

    smoothed_tr = smooth(tr)

    plus_di = 100 * safe_divide(
        smooth(plus_dm),
        smoothed_tr,
    )

    minus_di = 100 * safe_divide(
        smooth(minus_dm),
        smoothed_tr,
    )

    dx = 100 * safe_divide(
        (plus_di - minus_di).abs(),
        plus_di + minus_di,
    )

    adx = smooth(dx)

    return plus_di, minus_di, adx


def calculate_efficiency(close, period=24):

    net_change = (
        close - close.shift(period)
    ).abs()

    path_length = close.diff().abs().rolling(
        period,
        min_periods=period,
    ).sum()

    return safe_divide(
        net_change,
        path_length,
    )


# ============================================================
# 08. COMMON MARKET INDICATORS
# ============================================================

def build_indicators(frame):

    x = frame.sort_values(
        "time"
    ).reset_index(drop=True).copy()

    x["Candle_Range"] = (
        x["high"] - x["low"]
    )

    x["Candle_Body"] = (
        x["close"] - x["open"]
    ).abs()

    x["Signed_Body"] = (
        x["close"] - x["open"]
    )

    x["Upper_Wick"] = (
        x["high"]
        - x[["open", "close"]].max(axis=1)
    )

    x["Lower_Wick"] = (
        x[["open", "close"]].min(axis=1)
        - x["low"]
    )

    x["ATR14"] = calculate_atr(x)

    for col in [
        "Candle_Range",
        "Candle_Body",
        "Upper_Wick",
        "Lower_Wick",
    ]:

        x[col + "_ATR"] = safe_divide(
            x[col],
            x["ATR14"],
        )

    x["ATR_Percent"] = (
        x["ATR14"] / x["close"] * 100
    )

    prior_volume = (
        x["volume"]
        .rolling(20, min_periods=20)
        .mean()
        .shift(1)
    )

    x["Volume_Ratio"] = safe_divide(
        x["volume"],
        prior_volume,
    )

    x["RSI14"] = calculate_rsi(
        x["close"]
    )

    x["Upper_Wick_Ratio"] = safe_divide(
        x["Upper_Wick"],
        x["Candle_Range"],
    )

    x["Lower_Wick_Ratio"] = safe_divide(
        x["Lower_Wick"],
        x["Candle_Range"],
    )

    x["Swing_High_20"] = (
        x["high"]
        .rolling(20, min_periods=20)
        .max()
        .shift(1)
    )

    x["Swing_Low_20"] = (
        x["low"]
        .rolling(20, min_periods=20)
        .min()
        .shift(1)
    )

    x["Distance_To_Swing_High_ATR"] = (
        safe_divide(
            x["Swing_High_20"] - x["close"],
            x["ATR14"],
        )
    )

    x["Distance_To_Swing_Low_ATR"] = (
        safe_divide(
            x["close"] - x["Swing_Low_20"],
            x["ATR14"],
        )
    )

    x["Efficiency_Ratio_24"] = (
        calculate_efficiency(x["close"])
    )

    (
        x["Plus_DI"],
        x["Minus_DI"],
        x["ADX14"],
    ) = calculate_di_adx(x)

    return x


# ============================================================
# 09. FEATURE FRAME VALIDATION
# ============================================================

def validate_feature_frame(
    frame,
    expected_columns,
    model_name,
):

    if list(frame.columns) != list(expected_columns):

        raise FeatureEngineeringError(
            f"{model_name}: feature names or order mismatch."
        )

    expected_shape = (
        1,
        len(expected_columns),
    )

    if frame.shape != expected_shape:

        raise FeatureEngineeringError(
            f"{model_name}: expected {expected_shape}, "
            f"received {frame.shape}."
        )

    values = frame.to_numpy(dtype=float)

    if not np.isfinite(values).all():

        invalid = [
            col
            for col in frame.columns
            if not np.isfinite(
                frame[col].to_numpy(dtype=float)
            ).all()
        ]

        raise FeatureEngineeringError(
            f"{model_name}: invalid or insufficient "
            f"warm-up features: {invalid}"
        )

    return frame


# ============================================================
# 10. FROZEN25 FEATURE ENGINE
# ============================================================

def frozen25_from_indicators(indicators):

    values = {}

    for timeframe, columns in (
        FROZEN_FEATURE_GROUPS.items()
    ):

        x = indicators[timeframe].copy()

        if timeframe == "15M":

            for periods, name in [
                (4, "Momentum_1H"),
                (8, "Momentum_2H"),
                (16, "Momentum_4H"),
            ]:

                x[name] = (
                    x["close"].pct_change(
                        periods,
                        fill_method=None,
                    ) * 100
                )

        latest = x.iloc[-1]

        for col in columns:

            values[f"{timeframe}_{col}"] = float(
                latest[col]
            )

    frame = pd.DataFrame(
        [values],
        columns=FROZEN25_FEATURES,
    )

    return validate_feature_frame(
        frame,
        FROZEN25_FEATURES,
        "Frozen25",
    )


def build_frozen25(history, decision_time):

    candles = build_timeframes(
        history,
        decision_time,
    )

    indicators = {
        tf: build_indicators(frame)
        for tf, frame in candles.items()
    }

    return frozen25_from_indicators(
        indicators
    )


# ============================================================
# 11. LAG140 FEATURE ENGINE
# ============================================================

def make_lag_table(frame, timeframe, lookback):

    x = frame.sort_values(
        "time"
    ).reset_index(drop=True).copy()

    previous_close = x["close"].shift(1)

    source = pd.DataFrame(index=x.index)

    source["open_gap_pct"] = (
        safe_divide(
            x["open"],
            previous_close,
        ) - 1
    ) * 100

    source["high_move_pct"] = (
        safe_divide(
            x["high"],
            previous_close,
        ) - 1
    ) * 100

    source["low_move_pct"] = (
        safe_divide(
            x["low"],
            previous_close,
        ) - 1
    ) * 100

    source["close_move_pct"] = (
        safe_divide(
            x["close"],
            previous_close,
        ) - 1
    ) * 100

    prior_volume_mean = (
        x["volume"]
        .rolling(20, min_periods=20)
        .mean()
        .shift(1)
    )

    volume_ratio = safe_divide(
        x["volume"],
        prior_volume_mean,
    ).replace(0, np.nan)

    source["log_volume_ratio"] = np.log(
        volume_ratio
    )

    lag_data = {}

    for lag in range(lookback):

        for feature in LAG_BASE_FEATURES:

            name = (
                f"{timeframe}_lag"
                f"{lag:02d}_{feature}"
            )

            lag_data[name] = (
                source[feature].shift(lag)
            )

    result = pd.concat(
        [
            x[["close_time"]],
            pd.DataFrame(lag_data),
        ],
        axis=1,
    )

    return result, list(lag_data)


def lag140_from_candles(candles):

    values = {}

    for timeframe, (_, _, lookback) in (
        TIMEFRAMES.items()
    ):

        table, columns = make_lag_table(
            candles[timeframe],
            timeframe,
            lookback,
        )

        latest = table.iloc[-1]

        for col in columns:

            values[col] = float(
                latest[col]
            )

    frame = pd.DataFrame(
        [values],
        columns=LAG140_FEATURES,
    )

    return validate_feature_frame(
        frame,
        LAG140_FEATURES,
        "Lag140",
    )


def build_lag140(history, decision_time):

    candles = build_timeframes(
        history,
        decision_time,
    )

    return lag140_from_candles(candles)


# ============================================================
# 12. LAGMOMENTUM146 FEATURE ENGINE
# ============================================================

def build_momentum_features(frame):

    x = frame.sort_values(
        "time"
    ).reset_index(drop=True).copy()

    for name, periods in MOMENTUM_PERIODS.items():

        x[name] = (
            x["close"].pct_change(
                periods,
                fill_method=None,
            ) * 100
        )

    x["S6_Momentum_Change_1H_Pct"] = (
        x["S6_Momentum_Return_1H_Pct"]
        - x["S6_Momentum_Return_1H_Pct"].shift(4)
    )

    x["S6_Momentum_Change_4H_Pct"] = (
        x["S6_Momentum_Return_4H_Pct"]
        - x["S6_Momentum_Return_4H_Pct"].shift(16)
    )

    return x[MOMENTUM_FEATURES]


def lagmomentum146_from_candles(
    candles,
    lag140=None,
):

    if lag140 is None:

        lag140 = lag140_from_candles(
            candles
        )

    momentum = build_momentum_features(
        candles["15M"]
    ).tail(1).reset_index(drop=True)

    result = pd.concat(
        [
            lag140.reset_index(drop=True),
            momentum,
        ],
        axis=1,
    )

    return validate_feature_frame(
        result,
        LAGMOMENTUM146_FEATURES,
        "LagMomentum146",
    )


def build_lagmomentum146(
    history,
    decision_time,
):

    candles = build_timeframes(
        history,
        decision_time,
    )

    return lagmomentum146_from_candles(
        candles
    )


# ============================================================
# 13. PROVISIONAL DL FEATURE CONSTRUCTION
# ============================================================

def build_dl_timeframe_features(
    indicators,
    timeframe,
):

    """
    Candidate DL reconstruction.

    Exact training parity is not yet established.
    Do not pass these features to frozen RNN models
    until the original constructor has been verified.
    """

    x = indicators.copy()

    result = pd.DataFrame(
        index=x.index
    )

    result["close_time"] = x["close_time"]

    result["Range_ATR"] = (
        x["Candle_Range_ATR"]
    )

    result["Body_ATR"] = safe_divide(
        x["Signed_Body"],
        x["ATR14"],
    )

    result["Upper_Wick_ATR"] = (
        x["Upper_Wick_ATR"]
    )

    result["Lower_Wick_ATR"] = (
        x["Lower_Wick_ATR"]
    )

    result["Volume_Ratio"] = (
        x["Volume_Ratio"]
    )

    # Candidate fractional representation.
    result["ATR_Percent"] = (
        x["ATR_Percent"] / 100
    )

    if timeframe == "15M":

        result["Return_1"] = (
            x["close"].pct_change(
                1,
                fill_method=None,
            )
        )

        for period in [4, 8, 16]:

            result[f"Momentum_{period}"] = (
                x["close"].pct_change(
                    period,
                    fill_method=None,
                )
            )

        columns = DL_15M_FEATURES

    else:

        for period in [1, 4]:

            result[f"Momentum_{period}"] = (
                x["close"].pct_change(
                    period,
                    fill_method=None,
                )
            )

        result["Dist_Swing_High_ATR"] = (
            x["Distance_To_Swing_High_ATR"]
        )

        result["Dist_Swing_Low_ATR"] = (
            x["Distance_To_Swing_Low_ATR"]
        )

        result["Efficiency_24"] = (
            x["Efficiency_Ratio_24"]
        )

        # Fractional DI and ADX representation.
        result["Plus_DI"] = (
            x["Plus_DI"] / 100
        )

        result["Minus_DI"] = (
            x["Minus_DI"] / 100
        )

        result["ADX14"] = (
            x["ADX14"] / 100
        )

        columns = DL_HTF_FEATURES

    result = result[
        ["close_time"] + columns
    ].copy()

    result = result.rename(
        columns={
            col: f"{timeframe}_{col}"
            for col in columns
        }
    )

    return result


# ============================================================
# 14. CAUSAL MULTI-TIMEFRAME ALIGNMENT
# ============================================================

def align_dl_features(indicators):

    base = build_dl_timeframe_features(
        indicators["15M"],
        "15M",
    ).rename(
        columns={
            "close_time": "decision_time"
        }
    )

    base = base.sort_values(
        "decision_time"
    )

    for timeframe in ["1H", "4H"]:

        source_column = (
            f"{timeframe}_source_close_time"
        )

        higher = build_dl_timeframe_features(
            indicators[timeframe],
            timeframe,
        ).rename(
            columns={
                "close_time": source_column
            }
        )

        higher = higher.sort_values(
            source_column
        )

        base = pd.merge_asof(
            base,
            higher,
            left_on="decision_time",
            right_on=source_column,
            direction="backward",
            allow_exact_matches=True,
        )

        valid = base[source_column].notna()

        if (
            base.loc[valid, source_column]
            > base.loc[valid, "decision_time"]
        ).any():

            raise FeatureEngineeringError(
                "Future HTF candle detected."
            )

    return base


# ============================================================
# 15. DL SEQUENCE CONSTRUCTOR
# ============================================================

def dl_sequence_from_indicators(indicators):

    aligned = align_dl_features(
        indicators
    )

    if len(aligned) < DL_LOOKBACK:

        raise FeatureEngineeringError(
            "Insufficient DL sequence history."
        )

    # Never drop missing rows and accidentally
    # join non-contiguous sequence observations.
    window = aligned.tail(
        DL_LOOKBACK
    ).copy()

    timestamps = pd.DatetimeIndex(
        window["decision_time"]
    )

    gaps = timestamps.to_series().diff().dropna()

    if not gaps.eq(
        pd.Timedelta(minutes=15)
    ).all():

        raise FeatureEngineeringError(
            "Non-contiguous DL sequence."
        )

    matrix = window[DL_FEATURES].to_numpy(
        dtype=np.float32
    )

    if matrix.shape != (
        DL_LOOKBACK,
        DL_FEATURE_COUNT,
    ):

        raise FeatureEngineeringError(
            f"Invalid DL matrix shape: {matrix.shape}"
        )

    if not np.isfinite(matrix).all():

        raise FeatureEngineeringError(
            "DL sequence contains invalid values."
        )

    sequence = matrix.reshape(
        1,
        DL_LOOKBACK,
        DL_FEATURE_COUNT,
    )

    return sequence, timestamps


def build_dl_sequence(
    history,
    decision_time,
    diagnostic_only=True,
):

    if not diagnostic_only and not DL_PARITY_VERIFIED:

        raise FeatureEngineeringError(
            "DL inference blocked: original feature "
            "parity has not been verified."
        )

    candles = build_timeframes(
        history,
        decision_time,
    )

    indicators = {
        tf: build_indicators(frame)
        for tf, frame in candles.items()
    }

    sequence, timestamps = (
        dl_sequence_from_indicators(indicators)
    )

    return {
        "sequence": sequence,
        "timestamps": timestamps,
        "feature_names": DL_FEATURES.copy(),
        "shape": sequence.shape,
        "parity_verified": DL_PARITY_VERIFIED,
        "inference_ready": DL_PARITY_VERIFIED,
    }


# ============================================================
# 16. MARKET CONTEXT
# ============================================================

def optional_float(value):

    if pd.isna(value):
        return None

    value = float(value)

    return value if np.isfinite(value) else None


def build_market_context(indicators):

    context = {}

    for timeframe, frame in indicators.items():

        latest = frame.iloc[-1]

        context[timeframe] = {
            "source_close_time": latest["close_time"],
            "open": float(latest["open"]),
            "high": float(latest["high"]),
            "low": float(latest["low"]),
            "close": float(latest["close"]),
            "volume": float(latest["volume"]),
            "atr14": optional_float(latest["ATR14"]),
            "atr_percent": optional_float(
                latest["ATR_Percent"]
            ),
            "rsi14": optional_float(latest["RSI14"]),
            "adx14": optional_float(latest["ADX14"]),
            "plus_di": optional_float(latest["Plus_DI"]),
            "minus_di": optional_float(latest["Minus_DI"]),
            "upper_wick": float(latest["Upper_Wick"]),
            "lower_wick": float(latest["Lower_Wick"]),
            "body": float(latest["Candle_Body"]),
            "range": float(latest["Candle_Range"]),
            "volume_ratio": optional_float(
                latest["Volume_Ratio"]
            ),
            "support": optional_float(
                latest["Swing_Low_20"]
            ),
            "resistance": optional_float(
                latest["Swing_High_20"]
            ),
            "efficiency_ratio": optional_float(
                latest["Efficiency_Ratio_24"]
            ),
        }

    hourly = indicators["1H"]

    # Original strategy context:
    # 3-hour momentum derived from 1H candles.
    momentum_3h_atr = safe_divide(
        hourly["close"] - hourly["close"].shift(3),
        hourly["ATR14"],
    )

    context["1H"]["momentum_3h_atr"] = (
        optional_float(momentum_3h_atr.iloc[-1])
    )

    # Prior 720 hourly ATR observations.
    atr_reference = (
        hourly["ATR14"]
        .rolling(720, min_periods=720)
        .median()
        .shift(1)
    )

    context["1H"]["atr_reference_720"] = (
        optional_float(atr_reference.iloc[-1])
    )

    context["reference_price"] = (
        context["15M"]["close"]
    )

    return context


# ============================================================
# 17. UNIFIED FEATURE ENGINE
# ============================================================

def build_all_features(
    history,
    decision_time,
    include_dl_diagnostics=True,
):

    requested_time = normalize_timestamp(
        decision_time
    )

    candles = build_timeframes(
        history,
        requested_time,
    )

    effective_time = (
        candles["15M"]["close_time"].iloc[-1]
    )

    source_times = {
        tf: frame["close_time"].iloc[-1]
        for tf, frame in candles.items()
    }

    for tf, source_time in source_times.items():

        if source_time > effective_time:

            raise FeatureEngineeringError(
                f"Future candle detected: {tf}"
            )

    indicators = {
        tf: build_indicators(frame)
        for tf, frame in candles.items()
    }

    frozen25 = frozen25_from_indicators(
        indicators
    )

    lag140 = lag140_from_candles(
        candles
    )

    lagmomentum146 = (
        lagmomentum146_from_candles(
            candles,
            lag140,
        )
    )

    dl_sequence = None
    dl_sequence_times = None
    dl_error = None

    if include_dl_diagnostics:

        try:

            (
                dl_sequence,
                dl_sequence_times,
            ) = dl_sequence_from_indicators(
                indicators
            )

        except FeatureEngineeringError as exc:

            dl_error = str(exc)

    market_context = build_market_context(
        indicators
    )

    validation = {
        "module_version": MODULE_VERSION,
        "requested_time": requested_time,
        "effective_decision_time": effective_time,
        "completed_candles_only": True,
        "future_candles_used": False,
        "frozen25_shape": frozen25.shape,
        "lag140_shape": lag140.shape,
        "lagmomentum146_shape": lagmomentum146.shape,
        "dl_shape": (
            dl_sequence.shape
            if dl_sequence is not None
            else None
        ),
        "ml_structural_validation": True,
        "ml_numerical_parity_verified": False,
        "dl_parity_verified": DL_PARITY_VERIFIED,
        "dl_inference_ready": (
            DL_PARITY_VERIFIED
            and dl_sequence is not None
        ),
        "dl_diagnostic_error": dl_error,
        "models_modified": False,
        "strategies_modified": False,
        "training_performed": False,
        "additional_no_trade_filter": False,
    }

    return FeatureBundle(
        decision_time=effective_time,
        source_times=source_times,
        frozen25=frozen25,
        lag140=lag140,
        lagmomentum146=lagmomentum146,
        dl_sequence=dl_sequence,
        dl_feature_names=DL_FEATURES.copy(),
        dl_sequence_times=dl_sequence_times,
        market_context=market_context,
        candles=candles,
        validation=validation,
    )


# ============================================================
# 18. MODEL FEATURE SCHEMA CHECK
# ============================================================

def validate_model_schema(
    feature_frame,
    model,
):

    expected = getattr(
        model,
        "feature_names_in_",
        None,
    )

    if expected is None:

        raise FeatureEngineeringError(
            "Model does not expose feature names. "
            "Verify its original manifest."
        )

    expected = list(expected)

    actual = list(
        feature_frame.columns
    )

    if actual != expected:

        missing = sorted(
            set(expected) - set(actual)
        )

        extra = sorted(
            set(actual) - set(expected)
        )

        raise FeatureEngineeringError(
            f"Model schema mismatch. "
            f"Missing={missing}; Extra={extra}; "
            f"Order_match={actual == expected}"
        )

    return True


# ============================================================
# 19. NUMERICAL PARITY UTILITIES
# ============================================================

def compare_feature_parity(
    generated,
    reference,
    rtol=1e-7,
    atol=1e-9,
):

    if isinstance(generated, pd.DataFrame):

        if not isinstance(reference, pd.DataFrame):

            raise FeatureEngineeringError(
                "Reference must be a DataFrame."
            )

        if list(generated.columns) != list(
            reference.columns
        ):

            raise FeatureEngineeringError(
                "Reference feature schema mismatch."
            )

    actual = np.asarray(
        generated,
        dtype=np.float64,
    )

    expected = np.asarray(
        reference,
        dtype=np.float64,
    )

    if actual.shape != expected.shape:

        raise FeatureEngineeringError(
            f"Parity shape mismatch: "
            f"{actual.shape} vs {expected.shape}"
        )

    if actual.size == 0:

        raise FeatureEngineeringError(
            "Empty parity comparison."
        )

    if (
        not np.isfinite(actual).all()
        or not np.isfinite(expected).all()
    ):

        raise FeatureEngineeringError(
            "Non-finite parity inputs."
        )

    difference = np.abs(
        actual - expected
    )

    matched = np.isclose(
        actual,
        expected,
        rtol=rtol,
        atol=atol,
    )

    return {
        "shape": actual.shape,
        "matched_values": int(matched.sum()),
        "total_values": int(matched.size),
        "max_absolute_difference": float(
            difference.max()
        ),
        "mean_absolute_difference": float(
            difference.mean()
        ),
        "parity_passed": bool(matched.all()),
    }


# ============================================================
# 20. STRUCTURAL SELF-TEST
# ============================================================

def run_self_test():

    print("=" * 65)
    print("BTCUSD V3 — FEATURE ENGINEERING SELF-TEST")
    print("=" * 65)

    rng = np.random.default_rng(42)

    # Synthetic candles only.
    # No protected historical partition is accessed.
    n = 4096

    times = pd.date_range(
        "2026-01-01",
        periods=n,
        freq="15min",
        tz="UTC",
    )

    close = 70000 + np.cumsum(
        rng.normal(0, 35, n)
    )

    open_price = np.concatenate(
        [[close[0]], close[:-1]]
    )

    high = np.maximum(
        open_price,
        close,
    ) + rng.uniform(5, 60, n)

    low = np.minimum(
        open_price,
        close,
    ) - rng.uniform(5, 60, n)

    volume = rng.uniform(
        100,
        5000,
        n,
    )

    history = pd.DataFrame({
        "time": times,
        "open": open_price,
        "high": high,
        "low": low,
        "close": close,
        "volume": volume,
    })

    decision_time = (
        times[-1] + pd.Timedelta(minutes=15)
    )

    bundle = build_all_features(
        history,
        decision_time,
    )

    checks = {
        "Frozen25 dimensions": (
            bundle.frozen25.shape == (1, 25)
        ),
        "Lag140 dimensions": (
            bundle.lag140.shape == (1, 140)
        ),
        "LagMomentum146 dimensions": (
            bundle.lagmomentum146.shape == (1, 146)
        ),
        "DL diagnostic dimensions": (
            bundle.dl_sequence is not None
            and bundle.dl_sequence.shape == (1, 64, 38)
        ),
        "Completed candle alignment": all(
            timestamp <= bundle.decision_time
            for timestamp in bundle.source_times.values()
        ),
        "Lag140 preserved in LagMomentum146": (
            np.array_equal(
                bundle.lag140.to_numpy(),
                bundle.lagmomentum146[
                    LAG140_FEATURES
                ].to_numpy(),
            )
        ),
        "DL inference safety": (
            not bundle.validation["dl_inference_ready"]
        ),
    }

    # Causality test:
    # Adding future candles must not change
    # the features at an earlier decision time.
    earlier_time = (
        decision_time - pd.Timedelta(hours=8)
    )

    truncated = history.loc[
        history["time"]
        + pd.Timedelta(minutes=15)
        <= earlier_time
    ].copy()

    earlier_full = build_all_features(
        history,
        earlier_time,
    )

    earlier_truncated = build_all_features(
        truncated,
        earlier_time,
    )

    checks["Frozen25 future isolation"] = (
        np.array_equal(
            earlier_full.frozen25.to_numpy(),
            earlier_truncated.frozen25.to_numpy(),
        )
    )

    checks["Lag146 future isolation"] = (
        np.array_equal(
            earlier_full.lagmomentum146.to_numpy(),
            earlier_truncated.lagmomentum146.to_numpy(),
        )
    )

    checks["DL future isolation"] = (
        earlier_full.dl_sequence is not None
        and earlier_truncated.dl_sequence is not None
        and np.array_equal(
            earlier_full.dl_sequence,
            earlier_truncated.dl_sequence,
        )
    )

    # Missing-candle validation.
    broken = history.drop(
        index=100
    ).reset_index(drop=True)

    try:

        validate_candles(
            broken,
            decision_time,
        )

        checks["Missing candle detection"] = False

    except FeatureEngineeringError:

        checks["Missing candle detection"] = True

    print()

    for name, passed in checks.items():

        status = "PASS" if passed else "FAIL"

        print(f"[{status}] {name}")

    passed_count = sum(
        bool(value)
        for value in checks.values()
    )

    print()
    print("-" * 65)
    print("Frozen25:", bundle.frozen25.shape)
    print("Lag140:", bundle.lag140.shape)
    print("LagMomentum146:", bundle.lagmomentum146.shape)

    print(
        "DL sequence:",
        bundle.validation["dl_shape"],
    )

    print("Decision time:", bundle.decision_time)

    for tf, timestamp in bundle.source_times.items():

        print(f"{tf} source close:", timestamp)

    print("-" * 65)

    print(
        f"Structural checks: "
        f"{passed_count}/{len(checks)}"
    )

    print("Original numerical parity: PENDING")
    print("DL inference authorized: NO")
    print("Original models modified: NO")
    print("Original strategies modified: NO")
    print("New training performed: NO")
    print("Additional NO_TRADE filters: NO")

    if not all(checks.values()):

        raise FeatureEngineeringError(
            "Structural self-test failed."
        )

    print("STRUCTURAL SELF-TEST: PASSED")
    print("=" * 65)

    return checks


# ============================================================
# 21. DIRECT EXECUTION
# ============================================================

if __name__ == "__main__":

    run_self_test()
