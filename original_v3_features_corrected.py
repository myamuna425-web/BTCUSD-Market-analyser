from cloud_registration import manifest_relative
import numpy as np
import pandas as pd

def aggregate_htf_17B(market, hours):

    required_bars = hours * 4

    frame = market.set_index("Open_Time")

    grouped = frame.resample(
        f"{hours}h",
        label="left",
        closed="left",
        origin="epoch"
    )

    result = grouped.agg({

        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
        "Volume": "sum",

        "Close_Time": "max"
    })

    result["Source_Bars"] = grouped[
        "Close"
    ].count()

    result = result.reset_index()

    result["Expected_Close"] = (
        result["Open_Time"]
        + pd.Timedelta(hours=hours)
    )

    result = result[
        result["Source_Bars"].eq(required_bars)
        &
        result["Close_Time"].eq(
            result["Expected_Close"]
        )
    ].copy()

    return result.reset_index(drop=True)

def htf_features_17B(frame, prefix):

    frame = frame.copy()

    prev_close = frame["Close"].shift(1)

    tr = pd.concat(
        [
            frame["High"] - frame["Low"],
            (frame["High"] - prev_close).abs(),
            (frame["Low"] - prev_close).abs()
        ],
        axis=1
    ).max(axis=1)

    atr = tr.rolling(
        14, min_periods=14
    ).mean()

    up = frame["High"].diff()
    down = -frame["Low"].diff()

    plus_dm = pd.Series(
        np.where(
            (up > down) & (up > 0),
            up, 0.0
        ),
        index=frame.index
    )

    minus_dm = pd.Series(
        np.where(
            (down > up) & (down > 0),
            down, 0.0
        ),
        index=frame.index
    )

    plus_di = (
        100
        * plus_dm.rolling(14).mean()
        / atr
    )

    minus_di = (
        100
        * minus_dm.rolling(14).mean()
        / atr
    )

    di_sum = plus_di + minus_di

    dx = (
        100
        * (plus_di - minus_di).abs()
        / di_sum.replace(0, np.nan)
    )

    dx = dx.mask(di_sum.eq(0), 0.0)

    efficiency = (
        frame["Close"].diff(24).abs()
        /
        frame["Close"]
        .diff()
        .abs()
        .rolling(24)
        .sum()
        .replace(0, np.nan)
    )

    swing_high = frame[
        "High"
    ].rolling(20).max()

    swing_low = frame[
        "Low"
    ].rolling(20).min()

    features = pd.DataFrame({

        f"{prefix}_ATR_Percent":
            atr / frame["Close"],

        f"{prefix}_Range_ATR":
            (frame["High"] - frame["Low"]) / atr,

        f"{prefix}_Body_ATR":
            (frame["Close"] - frame["Open"]) / atr,

        f"{prefix}_Upper_Wick_ATR":
            (
                frame["High"]
                - frame[["Open", "Close"]].max(axis=1)
            ) / atr,

        f"{prefix}_Lower_Wick_ATR":
            (
                frame[["Open", "Close"]].min(axis=1)
                - frame["Low"]
            ) / atr,

        f"{prefix}_Volume_Ratio":
            frame["Volume"]
            / frame["Volume"].rolling(20).mean(),

        f"{prefix}_Momentum_1":
            frame["Close"].pct_change(),

        f"{prefix}_Momentum_4":
            frame["Close"].pct_change(4),

        f"{prefix}_Dist_Swing_High_ATR":
            (swing_high - frame["Close"]) / atr,

        f"{prefix}_Dist_Swing_Low_ATR":
            (frame["Close"] - swing_low) / atr,

        f"{prefix}_Efficiency_24":
            efficiency,

        f"{prefix}_Plus_DI":
            plus_di / 100,

        f"{prefix}_Minus_DI":
            minus_di / 100,

        f"{prefix}_ADX14":
            dx.rolling(14).mean() / 100
    })

    feature_names = features.columns.tolist()

    features[
        f"{prefix}_Source_Close"
    ] = frame["Close_Time"]

    return features, feature_names

def build_features(history, decision_time):
    market_17A = history.copy()
    decision = pd.Timestamp(decision_time)
    if decision.tzinfo is None:
        raise ValueError("Timezone-aware decision required")
    decision = decision.tz_convert("UTC")
    for col in ["Open_Time", "Close_Time"]:
        market_17A[col] = pd.to_datetime(market_17A[col], utc=True)
    market_17A = market_17A.loc[market_17A.Close_Time <= decision].sort_values("Open_Time").reset_index(drop=True)
    step = pd.Timedelta(minutes=15)
    if len(market_17A)<64 or market_17A.Close_Time.iloc[-1]!=decision or not market_17A.Open_Time.diff().dropna().eq(step).all() or not (market_17A.Close_Time-market_17A.Open_Time).eq(step).all():
        raise ValueError("Incomplete or discontinuous history")
    cols = ["Open","High","Low","Close","Volume"]
    market_17A[cols] = market_17A[cols].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(market_17A[cols].to_numpy()).all():
        raise ValueError("Nonfinite history")
    market_17A["Previous_Close"] = (
        market_17A["Close"].shift(1)
    )
    market_17A["True_Range"] = pd.concat(
        [
            market_17A["High"] - market_17A["Low"],
            (
                market_17A["High"]
                - market_17A["Previous_Close"]
            ).abs(),
            (
                market_17A["Low"]
                - market_17A["Previous_Close"]
            ).abs()
        ],
        axis=1
    ).max(axis=1)
    market_17A["ATR14"] = (
        market_17A["True_Range"]
        .rolling(14, min_periods=14)
        .mean()
    )
    market_17A["Return_1"] = (
        market_17A["Close"].pct_change()
    )
    market_17A["Range_ATR"] = (
        market_17A["High"] - market_17A["Low"]
    ) / market_17A["ATR14"]
    market_17A["Body_ATR"] = (
        market_17A["Close"] - market_17A["Open"]
    ) / market_17A["ATR14"]
    market_17A["Upper_Wick_ATR"] = (
        market_17A["High"]
        - market_17A[["Open", "Close"]].max(axis=1)
    ) / market_17A["ATR14"]
    market_17A["Lower_Wick_ATR"] = (
        market_17A[["Open", "Close"]].min(axis=1)
        - market_17A["Low"]
    ) / market_17A["ATR14"]
    market_17A["Volume_Ratio"] = (
        market_17A["Volume"]
        / market_17A["Volume"].rolling(20).mean()
    )
    market_17A["ATR_Percent"] = (
        market_17A["ATR14"]
        / market_17A["Close"]
    )
    for bars in [4, 8, 16]:
    
        market_17A[f"Momentum_{bars}"] = (
            market_17A["Close"].pct_change(bars)
        )
    FEATURES_17A = [
        "Return_1",
        "Range_ATR",
        "Body_ATR",
        "Upper_Wick_ATR",
        "Lower_Wick_ATR",
        "Volume_Ratio",
        "ATR_Percent",
        "Momentum_4",
        "Momentum_8",
        "Momentum_16"
    ]
    aligned = market_17A[["Close_Time"]].copy()
    names = list(FEATURES_17A)
    for hours in (1,4):
        prefix = f"{hours}H"
        features, feature_names = htf_features_17B(aggregate_htf_17B(market_17A,hours),prefix)
        source = prefix+"_Source_Close"
        aligned = pd.merge_asof(aligned,features.sort_values(source),left_on="Close_Time",right_on=source,direction="backward",allow_exact_matches=True)
        age = aligned.Close_Time-aligned[source]
        if not (age.tail(64).ge(pd.Timedelta(0)) & age.tail(64).lt(pd.Timedelta(hours=hours))).all():
            raise ValueError("Invalid HTF alignment")
        names.extend(feature_names)
    sequence = np.concatenate([market_17A[FEATURES_17A].tail(64).to_numpy(dtype=np.float32),aligned[names[10:]].tail(64).to_numpy(dtype=np.float32)],axis=1)
    if sequence.shape != (64,38) or not np.isfinite(sequence).all():
        raise ValueError("Invalid sequence or insufficient warmup")
    return {"sequence":sequence,"feature_names":names,"reference_price":float(market_17A.Close.iloc[-1]),"reference_atr15":float(market_17A.ATR14.iloc[-1])}

def historical_test(root="."):
    from pathlib import Path
    import hashlib
    import json
    import joblib
    root = Path(root).resolve()
    def load(cell, filename):
        manifest = json.loads((root/"BTCUSD_V3_Integration"/"06_Configuration"/f"Cell{cell}_Checkpoint_Manifest.json").read_text(encoding="utf-8"))
        assert manifest[f"Cell{cell}_Passed"]
        matches = [a for a in manifest["Artifacts"] if manifest_relative(a["Path"]).name == filename]
        assert len(matches)==1
        p = (root/ matches[0]["Path"]).resolve()
        assert p.is_relative_to(root)
        with p.open("rb") as f:
            assert hashlib.file_digest(f,"sha256").hexdigest()==matches[0]["SHA256"]
        return joblib.load(p)
    market = load("08","V3_TRAIN_Market_Candles.joblib")
    ready = load("17B1","V3_TRAIN_Entry_Learning_Inputs.joblib")
    ref = ready["X_Sequences"]
    assert ref.shape == (5269,64,38)
    situations = ready["Situation_Index"]
    errors = np.zeros(38)
    # Spread diagnostic checks across the saved TRAIN population.
    indices = np.linspace(0,5268,12,dtype=int)
    for i in indices:
        row = situations.loc[situations.Situation_Row.eq(i)].iloc[0]
        result = build_features(market,row.Decision_Time)
        assert result["feature_names"] == list(ready["Feature_Names"])
        errors = np.maximum(errors,np.max(np.abs(result["sequence"]-ref[i]),axis=0))
        np.testing.assert_allclose(result["reference_price"],row.Reference_Price,rtol=0,atol=1e-6)
        np.testing.assert_allclose(result["reference_atr15"],row.Reference_ATR15,rtol=0,atol=1e-6)
        print("Checked situation:",i,flush=True)
    for name,error in zip(ready["Feature_Names"],errors):
        print(f"{name:32s} {error:.9g}")
    passed = bool((errors<=1e-6).all())
    print("Features within tolerance:",int((errors<=1e-6).sum()),"/38")
    print("Sampled historical parity:","PASSED" if passed else "FAILED")
    print("Full population parity verified: NO")
    print("Production ready: NO")
    if not passed:
        raise RuntimeError("Feature parity failed")

if __name__ == "__main__":
    historical_test()
