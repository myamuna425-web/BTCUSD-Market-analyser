from cloud_registration import manifest_relative
"""Read-only candidate construction from reviewed Cell 16B.
No model inference, training, outcome loading or production authorization.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

def generate_candidates(row, window):
    row = dict(row)
    required = ("Signal_ID","Decision_Time","Strategy","Original_Direction",
                "Original_Entry","Original_Stop","Original_Target","Original_Risk",
                "Original_Validity_Bars","Market_Close")
    if not set(required).issubset(row):
        raise ValueError("Missing original setup fields")
    if row["Original_Direction"] not in ("BUY","SELL"):
        raise ValueError("Invalid direction")
    if row["Strategy"] not in ("ORIGINAL_WICK","CONTINUATION","PULLBACK","REVERSAL","IMPULSE_PULLBACK"):
        raise ValueError("Invalid strategy")
    row["Decision_Time"] = pd.Timestamp(row["Decision_Time"])
    if row["Decision_Time"].tzinfo is None:
        raise ValueError("Decision must be timezone-aware")
    row["Decision_Time"] = row["Decision_Time"].tz_convert("UTC")
    window = window.copy()
    for col in ("Open_Time","Close_Time"):
        window[col] = pd.to_datetime(window[col], utc=True)
    if not (window["Close_Time"] - window["Open_Time"]).eq(pd.Timedelta(minutes=15)).all():
        raise ValueError("Invalid candle duration")
    if not np.isfinite([float(row[k]) for k in ("Original_Entry","Original_Stop","Original_Target","Original_Risk","Market_Close")]).all():
        raise ValueError("Nonfinite original setup")
    if float(row["Original_Risk"]) <= 0 or int(row["Original_Validity_Bars"]) <= 0:
        raise ValueError("Invalid risk or validity")
    windows_16B = {64: {row["Signal_ID"]: window}}
    GEOMETRY_BUDGET_16B = 96
    SEED_16B = 1602
    candidate_rows_16B = []
    sampling_rows_16B = []
    def market_context_16B(row):

        signal_id = row["Signal_ID"]
        decision = pd.Timestamp(row["Decision_Time"])

        if signal_id not in windows_16B[64]:
            raise RuntimeError(
                f"Missing causal window: {signal_id}"
            )

        w = windows_16B[64][signal_id].copy()

        w["Open_Time"] = pd.to_datetime(
            w["Open_Time"], utc=True
        )

        w["Close_Time"] = pd.to_datetime(
            w["Close_Time"], utc=True
        )

        w = w.sort_values("Open_Time").reset_index(
            drop=True
        )

        if len(w) != 64:
            raise RuntimeError("Invalid causal lookback.")

        if w["Close_Time"].max() != decision:
            raise RuntimeError(
                "Causal window does not end at decision."
            )

        if (w["Close_Time"] > decision).any():
            raise RuntimeError("Future candle detected.")

        expected = pd.date_range(
            end=decision,
            periods=64,
            freq="15min"
        )

        if not pd.DatetimeIndex(
            w["Close_Time"]
        ).equals(expected):
            raise RuntimeError(
                "Non-contiguous causal candles."
            )

        o = w["Open"].to_numpy(dtype=float)
        h = w["High"].to_numpy(dtype=float)
        l = w["Low"].to_numpy(dtype=float)
        c = w["Close"].to_numpy(dtype=float)

        if not np.isfinite(
            np.column_stack([o, h, l, c])
        ).all():
            raise RuntimeError("Invalid market prices.")

        if (
            (h < np.maximum(o, c)).any()
            or (l > np.minimum(o, c)).any()
            or (h < l).any()
            or (l <= 0).any()
        ):
            raise RuntimeError("Invalid OHLC geometry.")

        previous_close = np.r_[o[0], c[:-1]]

        true_range = np.maximum.reduce([
            h - l,
            np.abs(h - previous_close),
            np.abs(l - previous_close)
        ])

        atr15 = float(np.mean(true_range[-14:]))

        # Aggregate completed 1H candles only.
        indexed = w.set_index("Open_Time")

        hourly = indexed.resample(
            "1h",
            label="left",
            closed="left"
        ).agg({
            "Open": "first",
            "High": "max",
            "Low": "min",
            "Close": "last"
        })

        counts = indexed["Close"].resample("1h").count()

        hourly = hourly.loc[
            counts.eq(4)
            & (
                hourly.index + pd.Timedelta(hours=1)
                <= decision
            )
        ]

        if len(hourly) < 14:
            raise RuntimeError(
                "Insufficient completed hourly candles."
            )

        hh = hourly["High"].to_numpy(float)
        hl = hourly["Low"].to_numpy(float)
        hc = hourly["Close"].to_numpy(float)
        ho = hourly["Open"].to_numpy(float)

        hp = np.r_[ho[0], hc[:-1]]

        hourly_tr = np.maximum.reduce([
            hh - hl,
            np.abs(hh - hp),
            np.abs(hl - hp)
        ])

        atr1h = float(np.mean(hourly_tr[-14:]))

        sign = (
            1.0
            if row["Original_Direction"] == "BUY"
            else -1.0
        )

        if sign == 1:
            pullbacks = np.maximum(
                previous_close - l, 0
            )

            adverse_wicks = np.minimum(o, c) - l

        else:
            pullbacks = np.maximum(
                h - previous_close, 0
            )

            adverse_wicks = h - np.maximum(o, c)

        path = float(np.abs(np.diff(c[-17:])).sum())

        efficiency = (
            abs(c[-1] - c[-17]) / path
            if path > 0 else 0.0
        )

        result = {
            "Signal_ID": signal_id,
            "Decision_Time": decision,
            "Market_Close": float(c[-1]),
            "ATR15_Local": atr15,
            "ATR1H_Local": atr1h,
            "Pullback_Q25": float(
                np.quantile(pullbacks[-32:], 0.25)
            ),
            "Pullback_Q50": float(
                np.quantile(pullbacks[-32:], 0.50)
            ),
            "Pullback_Q75": float(
                np.quantile(pullbacks[-32:], 0.75)
            ),
            "Adverse_Wick_Q75": float(
                np.quantile(adverse_wicks[-32:], 0.75)
            ),
            "Swing_Low_16": float(l[-16:].min()),
            "Swing_High_16": float(h[-16:].max()),
            "Swing_Low_64": float(l.min()),
            "Swing_High_64": float(h.max()),
            "Range_1H": float(
                h[-4:].max() - l[-4:].min()
            ),
            "Range_4H": float(
                h[-16:].max() - l[-16:].min()
            ),
            "Directional_Momentum_1H": float(
                sign * (c[-1] - c[-5])
            ),
            "Directional_Momentum_4H": float(
                sign * (c[-1] - c[-17])
            ),
            "Efficiency_4H": efficiency,
            "Last_Feature_Close": w["Close_Time"].max()
        }

        return result

    def entries_16B(row, ctx):

        original_entry = float(row["Original_Entry"])
        risk = float(row["Original_Risk"])
        market = float(ctx["Market_Close"])

        sign = (
            1.0
            if row["Original_Direction"] == "BUY"
            else -1.0
        )

        swing = (
            ctx["Swing_Low_16"]
            if sign == 1
            else ctx["Swing_High_16"]
        )

        # Each candidate is market-dependent.
        # These are research anchors, not fixed entry rules.

        offsets = {
            "ORIGINAL": 0.0,

            "SHALLOW_PULLBACK":
                ctx["Pullback_Q25"],

            "NORMAL_PULLBACK":
                ctx["Pullback_Q50"],

            "DEEP_PULLBACK":
                ctx["Pullback_Q75"],

            "VOLATILITY_PULLBACK":
                0.50 * ctx["ATR1H_Local"],

            "STRUCTURAL_PULLBACK":
                max(
                    0.0,
                    sign * (original_entry - swing)
                    - 0.10 * ctx["ATR15_Local"]
                )
        }

        candidates = []

        for name, offset in offsets.items():

            offset = max(float(offset), 0.0)

            # Bound the exploratory entry distance.
            # This is a search bound, not a live rule.
            offset = min(offset, risk)

            entry = original_entry - sign * offset

            if entry <= 0:
                continue

            candidates.append({
                "Entry_Method": name,
                "Entry": entry,
                "Entry_Improvement": offset
            })

        return candidates

    def stops_16B(row, ctx, entry):

        sign = (
            1.0
            if row["Original_Direction"] == "BUY"
            else -1.0
        )

        original_risk = float(row["Original_Risk"])
        original_stop = float(row["Original_Stop"])

        swing = (
            ctx["Swing_Low_16"]
            if sign == 1
            else ctx["Swing_High_16"]
        )

        buffer = max(
            0.10 * ctx["ATR15_Local"],
            0.25 * ctx["Adverse_Wick_Q75"]
        )

        structural_stop = swing - sign * buffer

        distances = {
            "ORIGINAL_STOP":
                sign * (entry - original_stop),

            "LOCAL_VOLATILITY":
                ctx["ATR15_Local"]
                + ctx["Adverse_Wick_Q75"],

            "HOURLY_VOLATILITY":
                ctx["ATR1H_Local"],

            "STRUCTURAL_STOP":
                sign * (entry - structural_stop),

            "MAXIMUM_ORIGINAL_RISK":
                original_risk
        }

        candidates = []

        for name, distance in distances.items():

            distance = float(distance)

            if not np.isfinite(distance):
                continue

            if distance <= 0:
                continue

            # Do not expand the approved original risk.
            distance = min(distance, original_risk)

            stop = entry - sign * distance

            if stop <= 0:
                continue

            candidates.append({
                "Stop_Method": name,
                "Stop": stop,
                "Risk_Points": distance
            })

        return candidates

    def targets_16B(row, ctx, entry):

        sign = (
            1.0
            if row["Original_Direction"] == "BUY"
            else -1.0
        )

        original_target = float(row["Original_Target"])

        swing16 = (
            ctx["Swing_High_16"]
            if sign == 1
            else ctx["Swing_Low_16"]
        )

        swing64 = (
            ctx["Swing_High_64"]
            if sign == 1
            else ctx["Swing_Low_64"]
        )

        # Targets are independent of stop distance.
        # No compulsory reward-to-risk ratio.

        distances = {
            "ORIGINAL_TARGET":
                sign * (original_target - entry),

            "LOCAL_VOLATILITY":
                ctx["ATR15_Local"],

            "HOURLY_VOLATILITY":
                ctx["ATR1H_Local"],

            "RECENT_STRUCTURE":
                sign * (swing16 - entry),

            "EXTENDED_STRUCTURE":
                sign * (swing64 - entry),

            "FOUR_HOUR_RANGE":
                ctx["Range_4H"],

            "PREFERRED_300":
                300.0
        }

        candidates = []

        for name, distance in distances.items():

            distance = float(distance)

            if not np.isfinite(distance):
                continue

            if distance <= 0:
                continue

            target = entry + sign * distance

            if target <= 0:
                continue

            candidates.append({
                "Target_Method": name,
                "Target": target,
                "Reward_Points": distance
            })

        return candidates

    def covers_16B(ctx, reward):

        # Cost assumption consistent with conservative
        # TT1 research:
        # Taker 0.05%, GST 18% on fee,
        # slippage 1 basis point per side.

        rate = 0.00069

        candidates = [{
            "Cover_Method": "NO_COVER",
            "Cover_Enabled": False,
            "Cover_Activation_Points": 0.0,
            "Cover_Lock_Points": 0.0,
            "Cover_Cost_Adjusted_BE": False,
            "Cover_Execution_Cost_Rate": rate
        }]

        activation_levels = {
            "EARLY_VOLATILITY":
                0.75 * ctx["ATR15_Local"],

            "HOURLY_VOLATILITY":
                0.50 * ctx["ATR1H_Local"],

            "TARGET_PROGRESS":
                0.60 * reward,

            "LEGACY_300":
                300.0
        }

        for name, activation in activation_levels.items():

            activation = float(activation)

            # Cover must activate before the target.
            if not 0 < activation < reward:
                continue

            for protection in ["COST_BE", "PROFIT_LOCK"]:

                lock = (
                    0.0
                    if protection == "COST_BE"
                    else 0.25 * activation
                )

                candidates.append({
                    "Cover_Method":
                        f"{name}_{protection}",

                    "Cover_Enabled": True,

                    "Cover_Activation_Points":
                        activation,

                    "Cover_Lock_Points":
                        lock,

                    "Cover_Cost_Adjusted_BE": True,

                    "Cover_Execution_Cost_Rate":
                        rate
                })

        return candidates

    def stable_seed_16B(signal_id):

        digest = hashlib.sha256(
            str(signal_id).encode("utf-8")
        ).hexdigest()

        return (
            int(digest[:8], 16) + SEED_16B
        ) % (2**32)

    def append_candidate_16B(
        row,
        geometry,
        cover,
        candidate_id,
        exact_original=False
    ):

        entry = float(geometry["Entry"])
        stop = float(geometry["Stop"])
        target = float(geometry["Target"])

        sign = (
            1.0
            if row["Original_Direction"] == "BUY"
            else -1.0
        )

        risk = sign * (entry - stop)
        reward = sign * (target - entry)

        if not (
            risk > 0
            and reward > 0
            and risk <= float(row["Original_Risk"]) + 1e-8
        ):
            raise RuntimeError(
                f"Invalid candidate geometry: {candidate_id}"
            )

        result = {
            **row,

            "Candidate_ID": candidate_id,

            "Entry_Method": geometry["Entry_Method"],
            "Stop_Method": geometry["Stop_Method"],
            "Target_Method": geometry["Target_Method"],

            "Replay_Entry": entry,
            "Replay_Stop": stop,
            "Replay_Target": target,

            "Replay_Validity_Bars":
                int(row["Original_Validity_Bars"]),

            "Candidate_Entry": entry,
            "Candidate_Stop": stop,
            "Candidate_Target": target,

            "Candidate_Risk_Points": risk,
            "Candidate_Reward_Points": reward,

            "Candidate_Gross_RR": reward / risk,

            "Candidate_Risk_R":
                risk / float(row["Original_Risk"]),

            "Entry_Improvement_Points":
                sign * (
                    float(row["Original_Entry"]) - entry
                ),

            "Reward_300_Plus": reward >= 300,

            **cover,

            "Is_Exact_Original_Control":
                exact_original,

            "Future_Outcome_Used": False,
            "DL_Direction_Override": False,
            "Additional_NO_TRADE_Gate": False,
            "Trade_Authorized": False,
            "Outcome_Label_Available": False
        }

        candidate_rows_16B.append(result)

    ctx = market_context_16B(row)
    if min(ctx["ATR15_Local"], ctx["ATR1H_Local"]) <= 0:
        raise ValueError("Nonpositive ATR")
    if not np.isclose(float(row["Market_Close"]),ctx["Market_Close"],rtol=0,atol=1e-6):
        raise ValueError("Market close mismatch")
    original_16B = pd.DataFrame([row])
    context_map_16B = {row["Signal_ID"]: ctx}
    for signal_number, row in enumerate(
        original_16B.to_dict("records")
    ):

        signal_id = row["Signal_ID"]
        ctx = context_map_16B[signal_id]

        original_geometry = {
            "Entry_Method": "ORIGINAL",
            "Stop_Method": "ORIGINAL",
            "Target_Method": "ORIGINAL",

            "Entry": float(row["Original_Entry"]),
            "Stop": float(row["Original_Stop"]),
            "Target": float(row["Original_Target"])
        }

        # Exact original control always retained.
        append_candidate_16B(
            row,
            original_geometry,
            covers_16B(ctx, 1.0)[0],
            f"{signal_id}::ORIGINAL_CONTROL",
            exact_original=True
        )

        geometries = {}

        for e in entries_16B(row, ctx):

            for s in stops_16B(
                row, ctx, e["Entry"]
            ):

                for t in targets_16B(
                    row, ctx, e["Entry"]
                ):

                    g = {**e, **s, **t}

                    key = tuple(
                        round(float(g[name]), 8)
                        for name in [
                            "Entry", "Stop", "Target"
                        ]
                    )

                    if key not in geometries:
                        geometries[key] = g

        geometry_list = list(geometries.values())

        rng = np.random.default_rng(
            stable_seed_16B(signal_id)
        )

        # Guarantee representation of every available
        # component method before random joint sampling.

        selected_positions = set()

        for field in [
            "Entry_Method",
            "Stop_Method",
            "Target_Method"
        ]:

            methods = sorted({
                g[field] for g in geometry_list
            })

            for method in methods:

                positions = [
                    i for i, g in enumerate(geometry_list)
                    if g[field] == method
                ]

                selected_positions.add(
                    int(rng.choice(positions))
                )

        remaining = sorted(
            set(range(len(geometry_list)))
            - selected_positions
        )

        extra_count = min(
            max(
                GEOMETRY_BUDGET_16B
                - len(selected_positions),
                0
            ),
            len(remaining)
        )

        if extra_count:

            selected_positions.update(
                rng.choice(
                    remaining,
                    size=extra_count,
                    replace=False
                ).tolist()
            )

        selected_geometries = [
            geometry_list[i]
            for i in sorted(selected_positions)
        ]

        seen = {
            (
                round(original_geometry["Entry"], 8),
                round(original_geometry["Stop"], 8),
                round(original_geometry["Target"], 8),
                False, 0.0, 0.0, False
            )
        }

        count = 0

        # Include original geometry for dynamic cover
        # research as well as new geometries.

        for g in [
            original_geometry,
            *selected_geometries
        ]:

            sign = (
                1.0
                if row["Original_Direction"] == "BUY"
                else -1.0
            )

            reward = sign * (
                g["Target"] - g["Entry"]
            )

            for cover in covers_16B(ctx, reward):

                key = (
                    round(g["Entry"], 8),
                    round(g["Stop"], 8),
                    round(g["Target"], 8),
                    cover["Cover_Enabled"],
                    round(
                        cover["Cover_Activation_Points"], 8
                    ),
                    round(
                        cover["Cover_Lock_Points"], 8
                    ),
                    cover["Cover_Cost_Adjusted_BE"]
                )

                if key in seen:
                    continue

                seen.add(key)
                count += 1

                append_candidate_16B(
                    row,
                    g,
                    cover,
                    f"{signal_id}::DYN_{count:04d}"
                )

        sampling_rows_16B.append({
            "Signal_ID": signal_id,
            "Strategy": row["Strategy"],
            "Available_Geometries": len(geometry_list),
            "Sampled_Geometries": len(
                selected_geometries
            ),
            "Dynamic_Candidates": count
        })



    result = pd.DataFrame(candidate_rows_16B)
    if not result.Candidate_ID.is_unique or result.Is_Exact_Original_Control.sum() != 1:
        raise RuntimeError("Candidate identity failure")
    if len(result) <= 1:
        raise RuntimeError("No dynamic alternatives")
    return result, ctx, sampling_rows_16B[0]

def historical_test(root):
    import joblib
    root = Path(root).resolve()
    def load(cell, name):
        manifest = json.loads((root/"BTCUSD_V3_Integration"/"06_Configuration"/f"Cell{cell}_Checkpoint_Manifest.json").read_text(encoding="utf-8-sig"))
        if not manifest.get(f"Cell{cell}_Passed"):
            raise RuntimeError("Checkpoint not passed")
        records = [r for r in manifest["Artifacts"] if manifest_relative(r["Path"]).name == name]
        if len(records) != 1:
            raise RuntimeError("Artifact resolution failed: "+name)
        path = (root/manifest_relative(records[0]["Path"])).resolve()
        if not path.is_relative_to(root):
            raise RuntimeError("Artifact outside project")
        with path.open("rb") as f:
            digest = hashlib.file_digest(f,"sha256").hexdigest()
        if digest != records[0]["SHA256"]:
            raise RuntimeError("Hash mismatch: "+name)
        return joblib.load(path)
    original = load("04","V3_TRAIN_Original_Arm_Inputs.joblib")
    windows = load("08","V3_TRAIN_Causal_Raw_Windows.joblib")
    reference = load("16B","V3_TRAIN_Dynamic_Candidate_Library.joblib")
    assert len(original)==637 and len(reference)==478375
    groups = reference.groupby("Signal_ID",sort=False)
    total = 0
    for i,row in enumerate(original.to_dict("records"),1):
        generated,_,_ = generate_candidates(row,windows[64][row["Signal_ID"]])
        expected = groups.get_group(row["Signal_ID"])
        generated = generated.set_index("Candidate_ID").sort_index()
        expected = expected.set_index("Candidate_ID").sort_index()
        pd.testing.assert_index_equal(generated.index,expected.index)
        cols = ["Candidate_Entry","Candidate_Stop","Candidate_Target","Candidate_Risk_Points","Candidate_Reward_Points","Candidate_Gross_RR","Cover_Activation_Points","Cover_Lock_Points","Cover_Execution_Cost_Rate"]
        np.testing.assert_allclose(generated[cols],expected[cols],rtol=0,atol=1e-8)
        for col in ["Entry_Method","Stop_Method","Target_Method","Cover_Method","Cover_Enabled","Cover_Cost_Adjusted_BE","Is_Exact_Original_Control","Original_Direction","Strategy","Replay_Validity_Bars"]:
            np.testing.assert_array_equal(generated[col],expected[col])
        total += len(generated)
        if i%100==0: print(f"Verified {i}/637 opportunities",flush=True)
    assert total==478375
    print("Historical candidate generation parity: PASSED")
    print(f"Opportunities: {len(original)}; matching candidates: {total}")
    print("Fresh scoring verified: NO; production ready: NO")

if __name__ == "__main__":
    historical_test(Path(__file__).resolve().parent)
