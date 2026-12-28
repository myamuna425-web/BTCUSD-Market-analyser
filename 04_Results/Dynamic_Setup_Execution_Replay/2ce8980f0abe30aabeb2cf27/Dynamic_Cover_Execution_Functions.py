def protective_price_16C(
    direction,
    fill_price,
    lock_points,
    cost_adjusted=True
):

    fill_price = float(fill_price)
    lock_points = float(lock_points)

    if direction not in ["BUY", "SELL"]:
        raise ValueError("Invalid direction.")

    if lock_points < 0:
        raise ValueError("Negative profit lock.")

    if not cost_adjusted:

        return (
            fill_price + lock_points
            if direction == "BUY"
            else fill_price - lock_points
        )

    c = COST_RATE_16C

    # Solve for a desired net locked profit
    # after entry and exit transaction costs.

    if direction == "BUY":

        return (
            fill_price * (1 + c)
            + lock_points
        ) / (1 - c)

    return (
        fill_price * (1 - c)
        - lock_points
    ) / (1 + c)


def scan_dynamic_cover_16C(
    direction,
    fill_price,
    initial_stop,
    target,
    fill_bar,
    base_exit_bar,
    activation,
    lock_points,
    cost_adjusted,
    prices,
    times
):

    sign = 1.0 if direction == "BUY" else -1.0

    result = {
        "Cover_Activated": False,
        "Cover_Activation_Time": pd.NaT,
        "Cover_Active_From": pd.NaT,
        "Protective_Stop": np.nan,
        "Protection_Exit": False,
        "Protection_Fallback": False,
        "Protection_Exit_Price": np.nan,
        "Protection_Exit_Bar": np.nan,
        "Protection_Exit_Time": pd.NaT,
        "Protection_Exit_Reason": None
    }

    protective = protective_price_16C(
        direction,
        fill_price,
        lock_points,
        cost_adjusted
    )

    if not (
        np.isfinite(protective)
        and protective > 0
        and sign * (
            protective - initial_stop
        ) > 0
        and sign * (
            target - protective
        ) > 0
    ):

        result["Protection_Fallback"] = True
        return result

    active = False

    # fill_bar and base_exit_bar are one-based.
    # Start after the entry candle.
    #
    # The original engine controls the entry candle.
    # Cover cannot activate retrospectively.

    for bar in range(
        int(fill_bar) + 1,
        int(base_exit_bar) + 1
    ):

        i = bar - 1

        o, h, l, c = prices[i]
        timestamp = times[i]

        if active:

            # Preserve opening target-gap precedence.
            target_gap = (
                o >= target
                if direction == "BUY"
                else o <= target
            )

            if target_gap:
                return result

            stop_gap = (
                o <= protective
                if direction == "BUY"
                else o >= protective
            )

            stop_touch = (
                l <= protective
                if direction == "BUY"
                else h >= protective
            )

            if stop_gap or stop_touch:

                result.update({
                    "Protection_Exit": True,

                    "Protection_Exit_Price":
                        float(o if stop_gap else protective),

                    "Protection_Exit_Bar": bar,

                    "Protection_Exit_Time": timestamp,

                    "Protection_Exit_Reason":
                        "PROTECTIVE_STOP_GAP"
                        if stop_gap
                        else "PROTECTIVE_STOP_TOUCH"
                })

                return result

        # Do not activate cover on the candle
        # where the original trade already exits.

        if bar >= int(base_exit_bar):
            break

        if not active:

            favorable_close = sign * (
                c - fill_price
            )

            # Activation must also leave the
            # protective stop behind current price.

            valid_position = sign * (
                c - protective
            ) > 0

            if (
                favorable_close >= activation
                and valid_position
            ):

                active = True

                result.update({

                    "Cover_Activated": True,

                    "Cover_Activation_Time":
                        timestamp,

                    "Cover_Active_From":
                        timestamp,

                    "Protective_Stop":
                        float(protective)
                })

    return result


def apply_cover_16C(row, base):

    result = dict(base)

    result.update({
        "Cover_Activated": False,
        "Cover_Activation_Time": pd.NaT,
        "Cover_Active_From": pd.NaT,
        "Protective_Stop": np.nan,
        "Protection_Exit": False,
        "Protection_Fallback": False,
        "Protection_Exit_Price": np.nan,
        "Protection_Exit_Bar": np.nan,
        "Protection_Exit_Time": pd.NaT,
        "Protection_Exit_Reason": None,

        "Unmanaged_Outcome":
            base["Outcome"],

        "Unmanaged_Net_R":
            float(base["Net_R"])
    })

    if (
        not bool(row["Cover_Enabled"])
        or not bool(base["Filled"])
    ):
        return result

    sid = row["Signal_ID"]

    direction = row["Original_Direction"]

    fill = float(base["Fill_Price"])

    stop = float(row["Candidate_Stop"])
    target = float(row["Candidate_Target"])

    arrays = array_cache_16C[sid]

    protection = scan_dynamic_cover_16C(
        direction=direction,
        fill_price=fill,
        initial_stop=stop,
        target=target,
        fill_bar=int(base["Fill_Bar"]),
        base_exit_bar=int(base["Exit_Bar"]),
        activation=float(
            row["Cover_Activation_Points"]
        ),
        lock_points=float(
            row["Cover_Lock_Points"]
        ),
        cost_adjusted=bool(
            row["Cover_Cost_Adjusted_BE"]
        ),
        prices=arrays["Prices"],
        times=arrays["Times"]
    )

    result.update(protection)

    if not protection["Protection_Exit"]:
        return result

    exit_price = float(
        protection["Protection_Exit_Price"]
    )

    sign = 1.0 if direction == "BUY" else -1.0

    gross_points = sign * (
        exit_price - fill
    )

    costs = cost_function_16C(
        fill,
        exit_price,
        slippage_bps=SLIPPAGE_BPS_16C
    )

    total_cost = float(
        costs["Total_Cost_Points"]
    )

    net_points = gross_points - total_cost

    original_risk = float(
        row["Original_Risk"]
    )

    result.update(costs)

    result.update({

        "Outcome": "PROTECTED_EXIT",

        "Reason":
            protection["Protection_Exit_Reason"],

        "Exit_Price": exit_price,

        "Exit_Time":
            protection["Protection_Exit_Time"],

        "Exit_Bar":
            int(protection["Protection_Exit_Bar"]),

        "Release_Time":
            protection["Protection_Exit_Time"],

        "Holding_Bars_Inclusive":
            int(protection["Protection_Exit_Bar"])
            - int(base["Fill_Bar"]) + 1,

        "Gross_Points": gross_points,

        "Net_Points": net_points,

        "Gross_R":
            gross_points / original_risk,

        "Net_R":
            net_points / original_risk,

        "MFE_Points_Observed": np.nan,

        "MAE_Points_Observed": np.nan,

        "Excursion_Exact": False
    })

    return result
