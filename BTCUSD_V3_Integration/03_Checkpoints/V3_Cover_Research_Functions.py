def break_even_price_10C(
    direction,
    fill_price,
    cost_rate
):

    fill_price = float(fill_price)
    cost_rate = float(cost_rate)

    if direction not in ["BUY", "SELL"]:

        raise ValueError("Invalid direction")

    if (
        not np.isfinite(fill_price)
        or fill_price <= 0
        or not np.isfinite(cost_rate)
        or not 0 <= cost_rate < 1
    ):

        raise ValueError("Invalid price or cost rate")

    if direction == "BUY":

        return (

            fill_price * (1 + cost_rate)

            / (1 - cost_rate)
        )

    return (

        fill_price * (1 - cost_rate)

        / (1 + cost_rate)
    )


def calculate_cost_10C(
    entry_price,
    exit_price,
    entry_rate,
    exit_rate,
    bps
):

    fees = (

        entry_price * entry_rate

        + exit_price * exit_rate
    )

    gst = fees * GST_RATE_10C

    slippage = (

        (entry_price + exit_price)

        * bps / 10000
    )

    return {

        "Fee_Points": fees,

        "GST_Points": gst,

        "Slippage_Points": slippage,

        "Total_Cost_Points":
            fees + gst + slippage
    }


def protected_stop_10C(
    direction,
    fill_price,
    initial_stop,
    target,
    policy
):

    if policy == "CONTROL":

        return None

    if policy not in POLICIES_10C:

        raise ValueError("Unknown policy")

    sign = 1.0 if direction == "BUY" else -1.0

    if policy == "BE_300":

        protection = float(fill_price)

    else:

        protection = break_even_price_10C(

            direction,

            fill_price,

            COST_RATE_10C
        )

    valid = (

        sign * (protection - initial_stop) > 0

        and sign * (
            protection - fill_price
        ) < ACTIVATION_POINTS_10C

        and sign * (
            target - protection
        ) > 0
    )

    return float(protection) if valid else None


def scan_protection_10C(
    direction,
    fill_price,
    initial_stop,
    target,
    candles,
    fill_bar,
    base_exit_bar,
    policy
):

    sign = 1.0 if direction == "BUY" else -1.0

    output = {

        "Cover_Activated": False,

        "Cover_Activation_Time": pd.NaT,

        "Cover_Active_From": pd.NaT,

        "Protective_Stop": np.nan,

        "Protection_Exit": False,

        "Protection_Fallback": False,

        "Protection_Exit_Price": np.nan,

        "Protection_Exit_Bar": None,

        "Protection_Exit_Time": pd.NaT,

        "Protection_Exit_Reason": None
    }

    if policy == "CONTROL":

        return output

    protection = protected_stop_10C(

        direction,

        fill_price,

        initial_stop,

        target,

        policy
    )

    if protection is None:

        output["Protection_Fallback"] = True

        return output

    active = False

    # Bar numbers are one-based.
    # Start AFTER the entry candle.

    for bar_number in range(

        int(fill_bar) + 1,

        int(base_exit_bar) + 1
    ):

        candle = candles.iloc[
            bar_number - 1
        ]

        timestamp = pd.Timestamp(
            candle["Decision_Time"]
        )

        open_price = float(candle["open"])
        high_price = float(candle["high"])
        low_price = float(candle["low"])
        close_price = float(candle["close"])

        if active:

            gap_stop = (

                sign * (
                    open_price - protection
                ) <= 0
            )

            stop_touched = (

                low_price <= protection

                if direction == "BUY"

                else high_price >= protection
            )

            # Opening target takes precedence
            # over later intrabar movement.

            gap_target = (

                sign * (
                    open_price - target
                ) >= 0
            )

            if gap_stop:

                exit_price = open_price

                reason = "PROTECTIVE_STOP_GAP"

            elif gap_target:

                return output

            elif stop_touched:

                exit_price = protection

                reason = "PROTECTIVE_STOP_TOUCH"

            else:

                exit_price = None

                reason = None

            if exit_price is not None:

                output.update({

                    "Protection_Exit": True,

                    "Protection_Exit_Price":
                        float(exit_price),

                    "Protection_Exit_Bar":
                        bar_number,

                    "Protection_Exit_Time":
                        timestamp,

                    "Protection_Exit_Reason":
                        reason
                })

                return output

        # The original trade already resolves on
        # this bar. Do not activate protection.

        if bar_number >= int(base_exit_bar):

            break

        # Check original stop and target before
        # considering activation.

        initial_stop_touched = (

            low_price <= initial_stop

            if direction == "BUY"

            else high_price >= initial_stop
        )

        target_touched = (

            high_price >= target

            if direction == "BUY"

            else low_price <= target
        )

        if initial_stop_touched or target_touched:

            break

        close_profit = sign * (
            close_price - fill_price
        )

        if (

            not active

            and close_profit >= ACTIVATION_POINTS_10C
        ):

            active = True

            output.update({

                "Cover_Activated": True,

                "Cover_Activation_Time":
                    timestamp,

                "Cover_Active_From":

                    timestamp
                    + pd.Timedelta(minutes=15),

                "Protective_Stop":
                    protection
            })

    return output


def replay_cover_setup_10C(
    row,
    candles,
    policy,
    base=None
):

    if base is None:

        base = replay_setup_10C(

            direction=row["Original_Direction"],

            entry=row["Replay_Entry"],

            stop=row["Replay_Stop"],

            target=row["Replay_Target"],

            original_risk=row["Original_Risk"],

            validity_bars=row["Replay_Validity_Bars"],

            decision_time=row["Decision_Time"],

            candles=candles,

            slippage_bps=1
        )

    result = dict(base)

    result.update({

        "Cover_Policy": policy,

        "Cover_Activated": False,

        "Cover_Activation_Time": pd.NaT,

        "Cover_Active_From": pd.NaT,

        "Protective_Stop": np.nan,

        "Protection_Exit": False,

        "Protection_Fallback": False,

        "Unmanaged_Outcome": base["Outcome"],

        "Unmanaged_Net_R": base["Net_R"]
    })

    if policy == "CONTROL" or not base["Filled"]:

        return result

    direction = row["Original_Direction"]

    sign = 1.0 if direction == "BUY" else -1.0

    fill_price = float(base["Fill_Price"])

    original_risk = float(
        row["Original_Risk"]
    )

    protection = scan_protection_10C(

        direction=direction,

        fill_price=fill_price,

        initial_stop=float(row["Replay_Stop"]),

        target=float(row["Replay_Target"]),

        candles=candles,

        fill_bar=int(base["Fill_Bar"]),

        base_exit_bar=int(base["Exit_Bar"]),

        policy=policy
    )

    result.update(protection)

    if not protection["Protection_Exit"]:

        return result

    exit_price = float(
        protection["Protection_Exit_Price"]
    )

    exit_bar = int(
        protection["Protection_Exit_Bar"]
    )

    exit_time = protection[
        "Protection_Exit_Time"
    ]

    gross_points = sign * (
        exit_price - fill_price
    )

    costs = calculate_cost_10C(

        fill_price,

        exit_price,

        TAKER_RATE_10C,

        TAKER_RATE_10C,

        1
    )

    net_points = (

        gross_points

        - costs["Total_Cost_Points"]
    )

    result.update({

        "Outcome": "PROTECTED_EXIT",

        "Reason": protection[
            "Protection_Exit_Reason"
        ],

        "Exit_Price": exit_price,

        "Exit_Time": exit_time,

        "Exit_Bar": exit_bar,

        "Release_Time": exit_time,

        "Holding_Bars_Inclusive":

            exit_bar - int(base["Fill_Bar"]) + 1,

        "Gross_Points": gross_points,

        "Gross_R": gross_points / original_risk,

        "Net_Points": net_points,

        "Net_R": net_points / original_risk,

        **costs,

        # Do not retain future excursion values
        # from the longer unmanaged trade.

        "MFE_Points_Observed": np.nan,

        "MAE_Points_Observed": np.nan,

        "Excursion_Exact": False
    })

    assert exit_bar <= int(base["Exit_Bar"])

    assert pd.Timestamp(exit_time) <= pd.Timestamp(
        base["Exit_Time"]
    )

    return result


def replay_cover_portfolio_10C(
    setups,
    policy,
    base_cache
):

    ordered = setups.sort_values(

        ["Decision_Time", "Signal_ID"]
    )

    assert ordered["Signal_ID"].is_unique

    assert ordered["Partition"].eq("TRAIN").all()

    records = []

    busy_until = None

    for row in ordered.to_dict("records"):

        decision = pd.Timestamp(
            row["Decision_Time"]
        )

        if (

            busy_until is not None

            and decision < busy_until
        ):

            records.append({

                "Signal_ID": row["Signal_ID"],

                "Partition": "TRAIN",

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

                "Reason":
                    "ACTIVE_ORDER_OR_POSITION",

                "Filled": False,

                "Fill_Price": np.nan,

                "Exit_Price": np.nan,

                "Fill_Time": pd.NaT,

                "Exit_Time": pd.NaT,

                "Release_Time": busy_until,

                "Gross_Points": 0.0,

                "Gross_R": 0.0,

                "Net_Points": 0.0,

                "Net_R": 0.0,

                "Fee_Points": 0.0,

                "GST_Points": 0.0,

                "Slippage_Points": 0.0,

                "Total_Cost_Points": 0.0,

                "Cover_Policy": policy,

                "Cover_Activated": False,

                "Protection_Exit": False,

                "Protection_Fallback": False,

                "Funding_Included": False
            })

            continue

        candles = guarded_provider_10C(row)

        result = replay_cover_setup_10C(

            row,

            candles,

            policy,

            base=base_cache[row["Signal_ID"]]
        )

        busy_until = pd.Timestamp(
            result["Release_Time"]
        )

        records.append({

            **result,

            "Signal_ID": row["Signal_ID"],

            "Partition": "TRAIN",

            "Arm": row["Arm"],

            "Cover_Policy": policy
        })

    output = pd.DataFrame(records)

    assert len(output) == len(setups)

    assert output["Signal_ID"].is_unique

    return output
