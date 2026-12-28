import numpy as np

STRATEGIES_06 = ('ORIGINAL_WICK', 'CONTINUATION', 'PULLBACK', 'REVERSAL', 'IMPULSE_PULLBACK')

def validate_setup_06(setup, direction):

    if setup is None:

        return False

    try:

        if setup["Direction"] != direction:
            return False

        if setup["Strategy"] not in STRATEGIES_06:
            return False

        entry = float(setup["Entry"])
        stop = float(setup["Stop"])
        target = float(setup["Target"])

        values = np.array(
            [entry, stop, target],
            dtype=float
        )

        if not np.isfinite(values).all():
            return False

        if (values <= 0).any():
            return False

        if direction == "BUY":

            return bool(stop < entry < target)

        if direction == "SELL":

            return bool(target < entry < stop)

        return False

    except (KeyError, TypeError, ValueError):

        return False


def select_ml_direction_06(
    probabilities,
    buy_setup=None,
    sell_setup=None,
    buy_evaluated=False,
    sell_evaluated=False
):

    result = {

        "Decision": None,

        "Decision_Status": "INSUFFICIENT_DATA",

        "Reason": None,

        "BUY_Valid": False,

        "SELL_Valid": False,

        "Selected_Setup": None,

        "DL_Optimization_Required": False,

        "Trade_Authorized": False
    }

    # Both directions must be evaluated before
    # a final directional decision can be assigned.

    if not (buy_evaluated and sell_evaluated):

        result["Reason"] = (
            "Both directions must be evaluated"
        )

        return result

    try:

        p_buy = float(probabilities["BUY"])
        p_sell = float(probabilities["SELL"])
        p_no_trade = float(probabilities["NO_TRADE"])

    except (KeyError, TypeError, ValueError):

        result["Reason"] = (
            "Required ML probabilities unavailable"
        )

        return result

    p = np.array(
        [p_buy, p_sell, p_no_trade],
        dtype=float
    )

    if (

        not np.isfinite(p).all()

        or (p < 0).any()

        or (p > 1).any()

        or not np.isclose(
            p.sum(), 1.0, atol=1e-6, rtol=0
        )
    ):

        result["Reason"] = "Invalid ML probabilities"

        return result

    # Malformed supplied candidates are treated as
    # data errors, not as confirmed invalid strategies.

    if buy_setup is not None:

        if not validate_setup_06(buy_setup, "BUY"):

            result["Reason"] = "Invalid BUY geometry"

            return result

    if sell_setup is not None:

        if not validate_setup_06(sell_setup, "SELL"):

            result["Reason"] = "Invalid SELL geometry"

            return result

    buy_valid = validate_setup_06(
        buy_setup, "BUY"
    )

    sell_valid = validate_setup_06(
        sell_setup, "SELL"
    )

    result["BUY_Valid"] = buy_valid
    result["SELL_Valid"] = sell_valid

    # --------------------------------------------------------
    # CASE 1: ONLY BUY IS VALID
    # --------------------------------------------------------

    if buy_valid and not sell_valid:

        direction = "BUY"
        selected = buy_setup

        reason = "Only BUY strategy is valid"

    # --------------------------------------------------------
    # CASE 2: ONLY SELL IS VALID
    # --------------------------------------------------------

    elif sell_valid and not buy_valid:

        direction = "SELL"
        selected = sell_setup

        reason = "Only SELL strategy is valid"

    # --------------------------------------------------------
    # CASE 3: BOTH DIRECTIONS ARE VALID
    # --------------------------------------------------------

    elif buy_valid and sell_valid:

        if np.isclose(
            p_buy, p_sell,
            atol=1e-12,
            rtol=0
        ):

            result["Decision_Status"] = (
                "DIRECTION_TIE"
            )

            result["Reason"] = (
                "Equal directional probabilities; "
                "additional causal evidence required"
            )

            return result

        if p_buy > p_sell:

            direction = "BUY"
            selected = buy_setup

        else:

            direction = "SELL"
            selected = sell_setup

        reason = (
            "Both valid; stronger ML directional probability"
        )

    # --------------------------------------------------------
    # CASE 4: NEITHER DIRECTION IS VALID
    # --------------------------------------------------------

    else:

        result.update({

            "Decision": "NO_TRADE",

            "Decision_Status": "RESOLVED",

            "Reason": (
                "Neither BUY nor SELL strategy is valid"
            )
        })

        return result

    # --------------------------------------------------------
    # RETURN ONE SELECTED DIRECTION
    # --------------------------------------------------------

    result.update({

        "Decision": direction,

        "Decision_Status": "RESOLVED",

        "Reason": reason,

        "Selected_Setup": dict(selected),

        "DL_Optimization_Required": True
    })

    return result
