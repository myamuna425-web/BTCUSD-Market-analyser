def validate_replay_input_137B(

    direction,

    entry,

    stop,

    target,

    original_risk,

    validity_bars,

    decision_time,

    candles
):

    direction = str(direction).upper()

    if direction not in ["BUY", "SELL"]:

        raise ValueError("Invalid direction.")

    prices = np.asarray(

        [entry, stop, target, original_risk],

        dtype=float
    )

    if not np.isfinite(prices).all():

        raise ValueError("Non-finite setup values.")

    if (prices <= 0).any():

        raise ValueError("Non-positive setup values.")

    if direction == "BUY":

        geometry = stop < entry < target

    else:

        geometry = target < entry < stop

    if not geometry:

        raise ValueError("Invalid entry/SL/TP geometry.")

    if validity_bars not in [1, 2, 4]:

        raise ValueError("Invalid entry validity.")

    decision_time = pd.to_datetime(

        decision_time,

        utc=True
    )

    if pd.isna(decision_time):

        raise ValueError("Invalid decision timestamp.")

    required = [

        "Decision_Time",

        "open",

        "high",

        "low",

        "close"
    ]

    if not set(required).issubset(candles.columns):

        raise ValueError("Missing OHLC columns.")

    window = candles[required].copy(deep=True)

    window["Decision_Time"] = pd.to_datetime(

        window["Decision_Time"],

        utc=True
    )

    if len(window) != HORIZON_BARS_137B:

        raise ValueError(
            "Exactly 48 future candles required."
        )

    expected_times = pd.date_range(

        start=decision_time + pd.Timedelta(minutes=15),

        periods=HORIZON_BARS_137B,

        freq="15min"
    )

    actual_times = pd.DatetimeIndex(

        window["Decision_Time"]
    )

    if not actual_times.equals(expected_times):

        raise ValueError(
            "Future candles missing, duplicated, "
            "out of order or non-causal."
        )

    values = window[

        ["open", "high", "low", "close"]

    ].to_numpy(dtype=float)

    if not np.isfinite(values).all():

        raise ValueError("Non-finite OHLC.")

    if (values <= 0).any():

        raise ValueError("Non-positive OHLC.")

    o, h, l, c = values.T

    valid_ohlc = (

        (h >= np.maximum(o, c))

        & (l <= np.minimum(o, c))

        & (h >= l)
    )

    if not valid_ohlc.all():

        raise ValueError("Invalid OHLC geometry.")

    return decision_time, window


def replay_setup_137B(

    direction,

    entry,

    stop,

    target,

    original_risk,

    validity_bars,

    decision_time,

    candles,

    slippage_bps=1
):

    direction = str(direction).upper()

    entry = float(entry)
    stop = float(stop)
    target = float(target)
    original_risk = float(original_risk)

    if slippage_bps not in [0, 1, 2]:

        raise ValueError("Unapproved slippage.")

    decision_time, window = (

        validate_replay_input_137B(

            direction,

            entry,

            stop,

            target,

            original_risk,

            validity_bars,

            decision_time,

            candles
        )
    )

    validity_bars = int(validity_bars)

    sign = 1.0 if direction == "BUY" else -1.0

    filled = False

    fill_price = np.nan
    fill_time = pd.NaT
    fill_bar = None

    exit_price = np.nan
    exit_time = pd.NaT
    exit_bar = None

    outcome = None
    reason = None

    release_time = pd.NaT

    entry_bar_target_ignored = False

    mfe_points = 0.0
    mae_points = 0.0

    deadline = (

        decision_time

        + pd.Timedelta(

            minutes=48 * 15
        )
    )

    for bar_number, row in enumerate(

        window.itertuples(index=False),

        start=1
    ):

        timestamp = row.Decision_Time

        o = float(row.open)
        h = float(row.high)
        l = float(row.low)
        c = float(row.close)

        if direction == "BUY":

            open_stop = o <= stop
            open_target = o >= target

            stop_hit = l <= stop
            target_hit = h >= target

            entry_touch = l <= entry
            favorable_open = o <= entry

        else:

            open_stop = o >= stop
            open_target = o <= target

            stop_hit = h >= stop
            target_hit = l <= target

            entry_touch = h >= entry
            favorable_open = o >= entry

        # ----------------------------------------------------
        # A. PENDING ORDER
        # ----------------------------------------------------

        if not filled:

            if bar_number > validity_bars:

                raise RuntimeError(
                    "Pending order exceeded validity."
                )

            # Opening gap beyond the original setup.

            if open_stop:

                outcome = "CANCELLED"

                reason = "PRE_ENTRY_STOP_GAP"

                release_time = timestamp

                break

            if open_target:

                outcome = "CANCELLED"

                reason = "PRE_ENTRY_TARGET_GAP"

                release_time = timestamp

                break

            # Opening fill is causally observable.

            if favorable_open:

                filled = True

                fill_price = o

                fill_time = timestamp

                fill_bar = bar_number

            elif entry_touch:

                # Intrabar entry + stop:
                # stop priority, conservatively.

                if target_hit and not stop_hit:

                    outcome = "CANCELLED"

                    reason = (
                        "AMBIGUOUS_ENTRY_TARGET_ORDER"
                    )

                    release_time = timestamp

                    break

                filled = True

                fill_price = entry

                fill_time = timestamp

                fill_bar = bar_number

            elif target_hit:

                outcome = "CANCELLED"

                reason = "TARGET_BEFORE_ENTRY"

                release_time = timestamp

                break

            elif stop_hit:

                outcome = "CANCELLED"

                reason = "STOP_BEFORE_ENTRY"

                release_time = timestamp

                break

            # Order remains pending.

            if not filled:

                if bar_number == validity_bars:

                    outcome = "UNFILLED"

                    reason = "ENTRY_VALIDITY_EXPIRED"

                    release_time = timestamp

                    break

                continue

            # ------------------------------------------------
            # ENTRY BAR
            #
            # Stop active.
            # No target credited on entry bar.
            # Full entry-bar excursion is not observable.
            # ------------------------------------------------

            if stop_hit:

                outcome = "STOP"

                reason = "ENTRY_BAR_STOP"

                exit_price = stop

                exit_time = timestamp

                exit_bar = bar_number

                release_time = timestamp

                mae_points = abs(

                    fill_price - stop
                )

                break

            if target_hit:

                entry_bar_target_ignored = True

            # Only close relative to entry is used for
            # entry-bar excursion diagnostics.

            close_move = sign * (

                c - fill_price
            )

            mfe_points = max(

                mfe_points,

                close_move,

                0.0
            )

            mae_points = max(

                mae_points,

                -close_move,

                0.0
            )

            continue

        # ----------------------------------------------------
        # B. EXISTING OPEN POSITION
        # ----------------------------------------------------

        if open_stop:

            outcome = "STOP"

            reason = "POST_ENTRY_STOP_GAP"

            exit_price = o

        elif open_target:

            outcome = "TARGET"

            reason = "POST_ENTRY_TARGET_GAP"

            exit_price = target

        elif stop_hit:

            outcome = "STOP"

            reason = (

                "SAME_BAR_STOP_PRIORITY"

                if target_hit

                else "STOP_TOUCHED"
            )

            exit_price = stop

        elif target_hit:

            outcome = "TARGET"

            reason = "TARGET_TOUCHED"

            exit_price = target

        # Avoid using full terminal-bar high/low
        # after the position may already have exited.

        if outcome is not None:

            terminal_move = sign * (

                exit_price - fill_price
            )

            mfe_points = max(

                mfe_points,

                terminal_move,

                0.0
            )

            mae_points = max(

                mae_points,

                -terminal_move,

                0.0
            )

            exit_time = timestamp

            exit_bar = bar_number

            release_time = timestamp

            break

        if direction == "BUY":

            favorable = h - fill_price

            adverse = fill_price - l

        else:

            favorable = fill_price - l

            adverse = h - fill_price

        mfe_points = max(

            mfe_points,

            favorable,

            0.0
        )

        mae_points = max(

            mae_points,

            adverse,

            0.0
        )

        # ----------------------------------------------------
        # C. COMMON EXECUTION DEADLINE
        # ----------------------------------------------------

        if bar_number == HORIZON_BARS_137B:

            outcome = "TIMEOUT"

            reason = "COMMON_DEADLINE_CLOSE"

            exit_price = c

            exit_time = timestamp

            exit_bar = bar_number

            release_time = timestamp

            break

    if outcome is None:

        raise RuntimeError(
            "Replay ended without a terminal outcome."
        )

    if pd.isna(release_time):

        raise RuntimeError("Missing release time.")

    if release_time > deadline:

        raise RuntimeError(
            "Execution exceeded common deadline."
        )

    # --------------------------------------------------------
    # D. ECONOMIC OUTCOME
    # --------------------------------------------------------

    if filled:

        if not np.isfinite(exit_price):

            raise RuntimeError(
                "Filled trade missing exit price."
            )

        gross_points = sign * (

            exit_price - fill_price
        )

        cost = estimated_execution_cost_137A(

            fill_price,

            exit_price,

            slippage_bps=slippage_bps
        )

        net_points = (

            gross_points

            - cost["Total_Cost_Points"]
        )

        actual_risk = abs(

            fill_price - stop
        )

        actual_reward = abs(

            target - fill_price
        )

        holding_bars = (

            int(exit_bar - fill_bar + 1)
        )

    else:

        gross_points = 0.0

        net_points = 0.0

        actual_risk = np.nan

        actual_reward = np.nan

        holding_bars = 0

        cost = {

            "Fee_Points": 0.0,

            "GST_Points": 0.0,

            "Slippage_Points": 0.0,

            "Total_Cost_Points": 0.0,

            "Funding_Included": False
        }

    return {

        "Direction": direction,

        "Decision_Time": decision_time,

        "Planned_Entry": entry,

        "Original_Stop": stop,

        "Original_Target": target,

        "Original_Risk": original_risk,

        "Validity_Bars": validity_bars,

        "Common_Deadline": deadline,

        "Outcome": outcome,

        "Reason": reason,

        "Filled": bool(filled),

        "Fill_Price": fill_price,

        "Fill_Time": fill_time,

        "Fill_Bar": fill_bar,

        "Exit_Price": exit_price,

        "Exit_Time": exit_time,

        "Exit_Bar": exit_bar,

        "Release_Time": release_time,

        "Holding_Bars_Inclusive": holding_bars,

        "Actual_Risk_Points": actual_risk,

        "Actual_Reward_Points": actual_reward,

        "Actual_Risk_Retention": (

            actual_risk / original_risk

            if filled else np.nan
        ),

        "Gross_Points": gross_points,

        **cost,

        "Net_Points": net_points,

        "Gross_R": gross_points / original_risk,

        "Net_R": net_points / original_risk,

        "Slippage_BPS": slippage_bps,

        "MFE_Points_Observed": mfe_points,

        "MAE_Points_Observed": mae_points,

        "Entry_Bar_Target_Ignored":
            entry_bar_target_ignored,

        "Excursion_Exact": False,

        "Funding_Verified": False,

        "Mark_Trigger_Verified": False
    }


def replay_portfolio_137B(

    setups,

    window_provider,

    slippage_bps=1
):

    required = [

        "Signal_ID",

        "Partition",

        "Arm",

        "Decision_Time",

        "Original_Direction",

        "Original_Risk",

        "Replay_Entry",

        "Replay_Stop",

        "Replay_Target",

        "Replay_Validity_Bars"
    ]

    if not set(required).issubset(setups.columns):

        raise ValueError(
            "Portfolio input schema incomplete."
        )

    frame = setups.copy(deep=True)

    if frame.empty:

        raise ValueError("Empty replay population.")

    if frame["Partition"].nunique() != 1:

        raise ValueError(
            "Replay one partition at a time."
        )

    partition = frame["Partition"].iloc[0]

    if partition not in ["TRAIN", "VALIDATION"]:

        raise ValueError("Protected partition rejected.")

    if frame["Arm"].nunique() != 1:

        raise ValueError("Replay one arm at a time.")

    if not frame["Signal_ID"].is_unique:

        raise ValueError("Duplicate signal IDs.")

    frame["Decision_Time"] = pd.to_datetime(

        frame["Decision_Time"],

        utc=True
    )

    if frame["Decision_Time"].duplicated().any():

        raise ValueError(
            "Multiple simultaneous signals require "
            "an explicit priority rule."
        )

    frame = frame.sort_values(

        ["Decision_Time", "Signal_ID"]

    ).reset_index(drop=True)

    busy_until = None

    results = []

    for row in frame.to_dict("records"):

        decision = row["Decision_Time"]

        # A signal at the previous resolution candle close
        # may submit a new order for the next candle.

        if (

            busy_until is not None

            and decision < busy_until
        ):

            results.append({

                "Signal_ID": row["Signal_ID"],

                "Partition": partition,

                "Arm": row["Arm"],

                "Decision_Time": decision,

                "Direction":
                    row["Original_Direction"],

                "Planned_Entry":
                    row["Replay_Entry"],

                "Original_Stop":
                    row["Replay_Stop"],

                "Original_Target":
                    row["Replay_Target"],

                "Original_Risk":
                    row["Original_Risk"],

                "Outcome": "BLOCKED",

                "Reason": "ACTIVE_ORDER_OR_POSITION",

                "Filled": False,

                "Fill_Price": np.nan,

                "Exit_Price": np.nan,

                "Fill_Time": pd.NaT,

                "Exit_Time": pd.NaT,

                "Release_Time": busy_until,

                "Gross_Points": 0.0,

                "Net_Points": 0.0,

                "Gross_R": 0.0,

                "Net_R": 0.0,

                "Fee_Points": 0.0,

                "GST_Points": 0.0,

                "Slippage_Points": 0.0,

                "Total_Cost_Points": 0.0,

                "Funding_Included": False,

                "Slippage_BPS": slippage_bps
            })

            continue

        candles = window_provider(row)

        result = replay_setup_137B(

            direction=row["Original_Direction"],

            entry=row["Replay_Entry"],

            stop=row["Replay_Stop"],

            target=row["Replay_Target"],

            original_risk=row["Original_Risk"],

            validity_bars=row["Replay_Validity_Bars"],

            decision_time=decision,

            candles=candles,

            slippage_bps=slippage_bps
        )

        busy_until = result["Release_Time"]

        results.append({

            "Signal_ID": row["Signal_ID"],

            "Partition": partition,

            "Arm": row["Arm"],

            "Entry_Source": row.get(

                "Entry_Source",

                "UNSPECIFIED"
            ),

            **result
        })

    output = pd.DataFrame(results)

    if len(output) != len(frame):

        raise RuntimeError(
            "Portfolio opportunity retention failed."
        )

    if set(output["Signal_ID"]) != set(frame["Signal_ID"]):

        raise RuntimeError(
            "Portfolio signal parity failed."
        )

    return output


def summarize_replay_137B(results):

    if results.empty:

        raise ValueError("Empty replay results.")

    if results["Partition"].nunique() != 1:

        raise ValueError("Mixed partitions.")

    if results["Arm"].nunique() != 1:

        raise ValueError("Mixed arms.")

    if not results["Signal_ID"].is_unique:

        raise ValueError("Duplicate result IDs.")

    filled = results.loc[

        results["Filled"].astype(bool)

    ].copy()

    if not np.isfinite(

        results["Net_R"].to_numpy(dtype=float)

    ).all():

        raise ValueError("Non-finite net returns.")

    # Realized equity changes occur at exit time.

    filled = filled.sort_values(

        ["Exit_Time", "Signal_ID"]
    )

    net_r = filled["Net_R"].to_numpy(dtype=float)

    equity = np.r_[

        0.0,

        np.cumsum(net_r)
    ]

    peak = np.maximum.accumulate(equity)

    max_drawdown = float(

        np.max(peak - equity)
    )

    positive = net_r[net_r > 0].sum()

    negative = -net_r[net_r < 0].sum()

    profit_factor = (

        float(positive / negative)

        if negative > 0

        else (

            np.inf if positive > 0 else np.nan
        )
    )

    n = len(results)

    n_filled = len(filled)

    return {

        "Partition":
            results["Partition"].iloc[0],

        "Arm":
            results["Arm"].iloc[0],

        "Opportunities": n,

        "Filled": n_filled,

        "Blocked": int(

            results["Outcome"].eq("BLOCKED").sum()
        ),

        "Unfilled": int(

            results["Outcome"].eq("UNFILLED").sum()
        ),

        "Cancelled": int(

            results["Outcome"].eq("CANCELLED").sum()
        ),

        "Targets": int(

            results["Outcome"].eq("TARGET").sum()
        ),

        "Stops": int(

            results["Outcome"].eq("STOP").sum()
        ),

        "Timeouts": int(

            results["Outcome"].eq("TIMEOUT").sum()
        ),

        "Fill_Rate_Pct":
            n_filled / n * 100,

        "Net_Win_Rate_Pct": (

            float((net_r > 0).mean() * 100)

            if n_filled else np.nan
        ),

        "Total_Gross_R":

            float(results["Gross_R"].sum()),

        "Total_Net_R":

            float(results["Net_R"].sum()),

        "Net_R_Per_Opportunity":

            float(results["Net_R"].sum() / n),

        "Net_R_Per_Fill": (

            float(net_r.mean())

            if n_filled else np.nan
        ),

        "Total_Cost_Points":

            float(results["Total_Cost_Points"].sum()),

        "Max_Drawdown_R": max_drawdown,

        "Profit_Factor": profit_factor
    }


def build_simple_arm_137B(

    partition,

    offset_points,

    validity_bars
):

    if partition not in ["TRAIN", "VALIDATION"]:

        raise ValueError("Protected partition rejected.")

    if offset_points not in [0, 25, 50, 100, 150, 200, 300]:

        raise ValueError("Unapproved offset.")

    if validity_bars not in [1, 2, 4]:

        raise ValueError("Unapproved validity.")

    base = (

        stage15_common_replay_population_137B_df.loc[

            stage15_common_replay_population_137B_df[
                "Partition"
            ].eq(partition)

        ].copy()
    )

    candidate_source = (

        stage15_entry_candidates_136_df
    )

    candidate = candidate_source.loc[

        candidate_source["Partition"].eq(partition)

        & candidate_source["Offset_Points"]
        .eq(offset_points)

        & candidate_source["Validity_Bars"]
        .eq(validity_bars),

        [

            "Signal_ID",

            "Candidate_Entry",

            "Research_Candidate_Eligible"
        ]

    ].copy()

    result = base.merge(

        candidate,

        on="Signal_ID",

        how="left",

        validate="one_to_one",

        indicator=True
    )

    if not result["_merge"].eq("both").all():

        raise RuntimeError(
            "Missing frozen simple candidates."
        )

    if result["Research_Candidate_Eligible"].isna().any():

        raise RuntimeError(
            "Missing candidate eligibility."
        )

    eligible = result[
        "Research_Candidate_Eligible"
    ].astype(bool)

    result["Arm"] = "SIMPLE_PULLBACK"

    result["Replay_Entry"] = np.where(

        eligible,

        result["Candidate_Entry"],

        result["Original_Entry"]
    )

    result["Replay_Stop"] = result["Original_Stop"]

    result["Replay_Target"] = result["Original_Target"]

    result["Replay_Validity_Bars"] = np.where(

        eligible,

        validity_bars,

        result["Original_Validity_Bars"]
    ).astype(int)

    result["Entry_Source"] = np.where(

        eligible,

        "SIMPLE_PULLBACK",

        "ORIGINAL_ENTRY_FALLBACK"
    )

    result["Benchmark_Offset_Points"] = offset_points

    result["Benchmark_Validity_Bars"] = validity_bars

    return result.drop(columns="_merge")


def select_simple_benchmark_137B(summary):

    required = [

        "Partition",

        "Offset_Points",

        "Validity_Bars",

        "Opportunities",

        "Net_R_Per_Opportunity",

        "Max_Drawdown_R"
    ]

    if not set(required).issubset(summary.columns):

        raise ValueError(
            "Benchmark summary schema incomplete."
        )

    if summary.empty:

        raise ValueError("Empty benchmark summary.")

    if set(summary["Partition"]) != {"TRAIN"}:

        raise ValueError(
            "Benchmark selection must use TRAIN only."
        )

    if summary["Opportunities"].nunique() != 1:

        raise ValueError(
            "Benchmark populations are unequal."
        )

    if summary.duplicated(

        ["Offset_Points", "Validity_Bars"]

    ).any():

        raise ValueError(
            "Duplicate benchmark configuration."
        )

    if not np.isfinite(

        summary[[

            "Net_R_Per_Opportunity",

            "Max_Drawdown_R"

        ]].to_numpy(dtype=float)

    ).all():

        raise ValueError(
            "Non-finite benchmark metrics."
        )

    if not summary["Offset_Points"].isin(

        [0, 25, 50, 100, 150, 200, 300]

    ).all():

        raise ValueError("Unapproved benchmark offset.")

    if not summary["Validity_Bars"].isin(

        [1, 2, 4]

    ).all():

        raise ValueError("Unapproved benchmark validity.")

    ranked = summary.sort_values(

        [

            "Net_R_Per_Opportunity",

            "Max_Drawdown_R",

            "Validity_Bars",

            "Offset_Points"
        ],

        ascending=[False, True, True, True],

        kind="stable"
    ).reset_index(drop=True)

    return ranked.iloc[0].to_dict(), ranked
