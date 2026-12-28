    
from pathlib import Path
import ast
import json
import hashlib

import numpy as np
import pandas as pd
import joblib

from original_dl_preprocessing import transform_features


ROOT = Path(__file__).resolve().parent

NOTEBOOK = ROOT / "BTCUSD_DL_Entry_Optimization.ipynb"

PREPROCESSOR = (
    ROOT / "Original_DL_Preprocessing_62_Diagnostic.joblib"
)

WINDOWS = [4, 8, 12, 24, 48]
ATR_WINDOW = 14
VOLUME_WINDOW = 20
REGIME_WINDOW = 96

INTERVAL = pd.Timedelta(minutes=15)
LOOKBACK = 64

RAW_COLUMNS = [
    "time", "open", "high",
    "low", "close", "volume"
]

EXPECTED_FUNCTIONS = {
    "safe_sequence_divide": (
        "f19484e612f84a3feca202f0933abf861"
        "6414fe3cfe555a2b1159fd7a206839e"
    ),
    "build_causal_sequence_features": (
        "d092c82b8ea14cbc10ba1147678da8dfc"
        "ac5f329b9aa7ae42f52f12985dbdc5c"
    ),
    "build_corrected_sequence_features": (
        "b9eee6b1af4d2a686e8f438bdcd963b"
        "5594d4a74c82bd2967b53833132ef13ac"
    ),
    "reconstruct_context_features": (
        "6b11e221a67ed43e946f4a1aef34ce71"
        "7ba97c9977903d9687b0ed56af02129d"
    ),
    "reconstruct_context_categories": (
        "0cf54f92a05dbb06edfa9a3299a2e396"
        "2f8469f74d635997fb07e63466147ebc"
    )
}


def load_original_functions():

    notebook = json.loads(
        NOTEBOOK.read_text(encoding="utf-8")
    )

    recovered = {}

    for cell in notebook["cells"]:

        if cell.get("cell_type") != "code":
            continue

        source = "".join(cell.get("source", []))

        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue

        for node in tree.body:

            if not isinstance(node, ast.FunctionDef):
                continue

            if node.name not in EXPECTED_FUNCTIONS:
                continue

            function_source = ast.get_source_segment(
                source, node
            )

            fingerprint = hashlib.sha256(
                function_source.encode("utf-8")
            ).hexdigest()

            if fingerprint != EXPECTED_FUNCTIONS[node.name]:
                raise RuntimeError(
                    f"Original source mismatch: {node.name}"
                )

            recovered[node.name] = function_source

    if set(recovered) != set(EXPECTED_FUNCTIONS):
        raise RuntimeError(
            "Incomplete original function recovery."
        )

    namespace = {
        "np": np,
        "pd": pd,
        "WINDOWS": WINDOWS,
        "ATR_WINDOW": ATR_WINDOW,
        "VOLUME_WINDOW": VOLUME_WINDOW,
        "REGIME_WINDOW": REGIME_WINDOW
    }

    for name in EXPECTED_FUNCTIONS:

        exec(
            compile(
                recovered[name],
                f"<original:{name}>",
                "exec"
            ),
            namespace
        )

        print(f"[PASS] Original fingerprint: {name}")

    return namespace


def validate_history(history, decision_time):

    decision = pd.Timestamp(decision_time)

    if decision.tzinfo is None:
        raise ValueError(
            "Decision time must be timezone-aware."
        )

    decision = decision.tz_convert("UTC")

    if decision != decision.floor("15min"):
        raise ValueError(
            "Decision must be on a 15-minute boundary."
        )

    missing = set(RAW_COLUMNS) - set(history.columns)

    if missing:
        raise ValueError(
            f"Missing candle columns: {sorted(missing)}"
        )

    frame = history[RAW_COLUMNS].copy()

    if pd.api.types.is_numeric_dtype(frame["time"]):
        frame["time"] = pd.to_datetime(
            frame["time"], unit="s", utc=True
        )
    else:
        frame["time"] = pd.to_datetime(
            frame["time"], utc=True
        )

    if frame["time"].isna().any():
        raise ValueError("Invalid candle timestamps.")

    frame = frame.loc[
        frame["time"] + INTERVAL <= decision
    ].sort_values("time").reset_index(drop=True)

    if len(frame) < LOOKBACK:
        raise ValueError("Insufficient candle history.")

    if frame["time"].duplicated().any():
        raise ValueError("Duplicate candle timestamps.")

    if not frame["time"].eq(
        frame["time"].dt.floor("15min")
    ).all():
        raise ValueError("Misaligned 15M candles.")

    if not frame["time"].diff().dropna().eq(
        INTERVAL
    ).all():
        raise ValueError("Historical candle gap detected.")

    if frame["time"].iloc[-1] + INTERVAL != decision:
        raise ValueError("Latest completed candle missing.")

    for column in RAW_COLUMNS[1:]:
        frame[column] = pd.to_numeric(
            frame[column], errors="raise"
        ).astype(float)

    if not np.isfinite(
        frame[RAW_COLUMNS[1:]].to_numpy()
    ).all():
        raise ValueError("Nonfinite OHLCV values.")

    valid_geometry = (
        frame["high"].ge(
            frame[["open", "close"]].max(axis=1)
        )
        & frame["low"].le(
            frame[["open", "close"]].min(axis=1)
        )
        & frame["low"].gt(0)
        & frame["volume"].ge(0)
    )

    if not valid_geometry.all():
        raise ValueError("Invalid candle geometry.")

    frame["close_time"] = frame["time"] + INTERVAL
    frame["Decision_Time"] = frame["close_time"]
    frame["Segment_ID"] = 0

    return frame, decision


def aggregate_completed_candles(
    raw, rule, expected_count, decision
):

    indexed = raw.set_index("time")

    resampler = indexed.resample(
        rule,
        label="left",
        closed="left",
        origin="epoch"
    )

    candles = resampler.agg({
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum"
    })

    counts = resampler["close"].count()

    candles = candles.loc[
        counts.eq(expected_count)
    ].reset_index()

    candles["Source_Close"] = (
        candles["time"] + pd.Timedelta(rule)
    )

    candles = candles.loc[
        candles["Source_Close"].le(decision)
    ].reset_index(drop=True)

    if candles.empty:
        raise ValueError(
            f"No completed {rule} candles."
        )

    return candles


class OriginalDLFeatureEngine:

    def __init__(self):

        self.functions = load_original_functions()

        # Load only your own trusted local artifact.
        self.package = joblib.load(PREPROCESSOR)

        if self.package["lookback"] != 64:
            raise RuntimeError("Lookback mismatch.")

        if self.package["input_width"] != 62:
            raise RuntimeError("Encoded width mismatch.")

        if len(self.package["numeric_features"]) != 48:
            raise RuntimeError("Numerical width mismatch.")

        if len(self.package["categorical_features"]) != 5:
            raise RuntimeError("Categorical width mismatch.")

    def build_sequence(self, history, decision_time):

        raw, decision = validate_history(
            history, decision_time
        )

        frame = self.functions[
            "build_corrected_sequence_features"
        ](raw)

        context_counts = {}

        for tf, rule, count in [
            ("1H", "1h", 4),
            ("4H", "4h", 16)
        ]:

            candles = aggregate_completed_candles(
                raw, rule, count, decision
            )

            context_counts[tf] = len(candles)

            context = self.functions[
                "reconstruct_context_features"
            ](candles, tf)

            source_column = f"{tf}_Source_Close"

            frame = pd.merge_asof(
                frame.sort_values("Decision_Time"),
                context.sort_values(source_column),
                left_on="Decision_Time",
                right_on=source_column,
                direction="backward",
                allow_exact_matches=True
            )

        frame = self.functions[
            "reconstruct_context_categories"
        ](frame)

        required = self.package["raw_features"]

        missing = set(required) - set(frame.columns)

        if missing:
            raise RuntimeError(
                f"Original features missing: {sorted(missing)}"
            )

        # Never skip invalid rows to manufacture
        # a continuous 64-bar sequence.

        selected = frame.tail(LOOKBACK).copy()

        if len(selected) != LOOKBACK:
            raise RuntimeError("Incomplete sequence.")

        if not selected["Decision_Time"].diff().dropna().eq(
            INTERVAL
        ).all():
            raise RuntimeError("Sequence continuity failed.")

        if selected["Decision_Time"].iloc[-1] != decision:
            raise RuntimeError("Sequence endpoint mismatch.")

        numeric = selected[
            self.package["numeric_features"]
        ].to_numpy(dtype=float)

        if not np.isfinite(numeric).all():
            raise RuntimeError(
                "Insufficient warm-up or invalid indicators."
            )

        for feature in self.package["categorical_features"]:

            if selected[feature].isin([
                "WARMUP", "UNAVAILABLE"
            ]).any():
                raise RuntimeError(
                    f"Unavailable categorical feature: {feature}"
                )

        for tf, rule in [
            ("1H", "1h"),
            ("4H", "4h")
        ]:

            source = selected[f"{tf}_Source_Close"]

            expected = selected["Decision_Time"].dt.floor(
                rule
            )

            if source.isna().any():
                raise RuntimeError(
                    f"{tf} source timestamps unavailable."
                )

            if not source.eq(expected).all():
                raise RuntimeError(
                    f"{tf} completed candle alignment failed."
                )

        raw_features = selected[required].copy()

        encoded = transform_features(
            raw_features, self.package
        )

        sequence = encoded[np.newaxis, :, :]

        if sequence.shape != (1, 64, 62):
            raise RuntimeError("DL sequence shape mismatch.")

        if not np.isfinite(sequence).all():
            raise RuntimeError("Nonfinite encoded sequence.")

        unknown_categories = {}

        for feature in self.package["categorical_features"]:

            unknown_categories[feature] = int(
                (~selected[feature].isin(
                    self.package["categories"][feature]
                )).sum()
            )

        return {
            "sequence": sequence,
            "raw_features": raw_features,
            "sequence_times": selected[
                "Decision_Time"
            ].tolist(),
            "source_times": selected[[
                "Decision_Time",
                "1H_Source_Close",
                "4H_Source_Close"
            ]].copy(),
            "encoded_feature_names":
                self.package["encoded_features"],
            "history_rows": len(raw),
            "context_counts": context_counts,
            "unknown_categories": unknown_categories,
            "decision_time": decision,
            "diagnostic_only": True,
            "exact_parity_verified": False,
            "production_ready": False
        }


def synthetic_history():

    rng = np.random.default_rng(42)

    size = 4096

    times = pd.date_range(
        end=pd.Timestamp("2026-12-01 11:45:00", tz="UTC"),
        periods=size,
        freq="15min"
    )

    close = 80000 + np.cumsum(
        rng.normal(0, 80, size)
    )

    op = np.r_[close[0] - 20, close[:-1]]

    return pd.DataFrame({
        "time": times,
        "open": op,
        "high": np.maximum(op, close)
                + rng.uniform(5, 60, size),
        "low": np.minimum(op, close)
               - rng.uniform(5, 60, size),
        "close": close,
        "volume": rng.uniform(100, 1000, size)
    })


def self_test():

    print("=" * 70)
    print("ORIGINAL DL MARKET FEATURE ENGINE")
    print("=" * 70)

    engine = OriginalDLFeatureEngine()

    history = synthetic_history()

    decision = (
        history["time"].iloc[-1] + INTERVAL
    )

    result = engine.build_sequence(
        history, decision
    )

    sequence = result["sequence"]

    checks = {}

    checks["Original 53 raw features"] = (
        result["raw_features"].shape == (64, 53)
    )

    checks["Original 64 x 62 input"] = (
        sequence.shape == (1, 64, 62)
    )

    checks["Float32 sequence"] = (
        sequence.dtype == np.float32
    )

    checks["Finite encoded values"] = (
        np.isfinite(sequence).all()
    )

    checks["Original feature order"] = (
        list(result["raw_features"].columns)
        == engine.package["raw_features"]
    )

    checks["Latest completed 15M candle"] = (
        result["sequence_times"][-1] == decision
    )

    checks["Completed 1H alignment"] = (
        result["source_times"]["1H_Source_Close"].eq(
            result["source_times"]["Decision_Time"]
            .dt.floor("1h")
        ).all()
    )

    checks["Completed 4H alignment"] = (
        result["source_times"]["4H_Source_Close"].eq(
            result["source_times"]["Decision_Time"]
            .dt.floor("4h")
        ).all()
    )

    # Historical prefix test.
    # Compare a historical decision calculated
    # with and without subsequent candles.

    earlier_decision = decision - pd.Timedelta(minutes=45)

    prefix = history.loc[
        history["time"] + INTERVAL <= earlier_decision
    ].copy()

    a = engine.build_sequence(
        history, earlier_decision
    )

    b = engine.build_sequence(
        prefix, earlier_decision
    )

    checks["Future candles excluded"] = (
        np.array_equal(a["sequence"], b["sequence"])
    )

    checks["Future feature values excluded"] = (
        a["raw_features"].equals(b["raw_features"])
    )

    # Verify rejection of broken candle history.

    broken = history.drop(
        history.index[-20]
    ).copy()

    try:
        engine.build_sequence(broken, decision)
        checks["Candle gaps rejected"] = False
    except ValueError:
        checks["Candle gaps rejected"] = True

    duplicate = pd.concat(
        [history, history.tail(1)],
        ignore_index=True
    )

    try:
        engine.build_sequence(duplicate, decision)
        checks["Duplicate candles rejected"] = False
    except ValueError:
        checks["Duplicate candles rejected"] = True

    checks["Production inference remains disabled"] = (
        not result["production_ready"]
    )

    print("\n--- FEATURE ENGINE VALIDATION ---")

    for name, passed in checks.items():
        print(f"[{'PASS' if passed else 'FAIL'}] {name}")

    print("\n--- LATEST RAW FEATURE VALUES ---")

    print(
        result["raw_features"].tail(1).T.to_string(
            header=False
        )
    )

    print("\n--- COMPLETED CANDLE ALIGNMENT ---")

    print(
        result["source_times"].tail(5).to_string(
            index=False
        )
    )

    print("\n--- UNKNOWN CATEGORIES ---")

    print(result["unknown_categories"])

    print("\n--- FINAL SUMMARY ---")

    print("History rows:", result["history_rows"])
    print("Context candles:", result["context_counts"])
    print("Raw features:", result["raw_features"].shape)
    print("Encoded sequence:", sequence.shape)
    print("Original functions verified: 5 / 5")

    print(
        "Validation checks:",
        sum(bool(value) for value in checks.values()),
        "/", len(checks)
    )

    print("Test data: SYNTHETIC OHLCV")
    print("Notebook cells executed: NO")
    print("Original formulas modified: NO")
    print("Models retrained: NO")
    print("Original strategies modified: NO")
    print("Historical numerical parity: PENDING")
    print("Production inference authorized: NO")

    if not all(checks.values()):
        raise RuntimeError("Feature engine validation failed.")

    print("STATUS: DIAGNOSTIC FEATURE ENGINE PASSED")


if __name__ == "__main__":
    self_test()
