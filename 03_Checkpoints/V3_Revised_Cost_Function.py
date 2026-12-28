import numpy as np

def execution_cost_10A(
    entry_price,
    exit_price,
    entry_type="TAKER",
    exit_type="TAKER",
    entry_slippage_bps=1,
    exit_slippage_bps=1
):

    entry_price = float(entry_price)
    exit_price = float(exit_price)

    if (
        not np.isfinite(entry_price)
        or not np.isfinite(exit_price)
        or entry_price <= 0
        or exit_price <= 0
    ):

        raise ValueError("Invalid execution prices.")

    fee_rates = {
        "MAKER": 0.0002,
        "TAKER": 0.0005
    }

    if entry_type not in fee_rates:

        raise ValueError("Invalid entry fee type.")

    if exit_type not in fee_rates:

        raise ValueError("Invalid exit fee type.")

    if entry_slippage_bps not in [0, 1, 2]:

        raise ValueError("Invalid entry slippage.")

    if exit_slippage_bps not in [0, 1, 2]:

        raise ValueError("Invalid exit slippage.")

    entry_fee = (
        entry_price * fee_rates[entry_type]
    )

    exit_fee = (
        exit_price * fee_rates[exit_type]
    )

    fees = entry_fee + exit_fee

    gst = fees * 0.18

    slippage = (
        entry_price * entry_slippage_bps / 10000
        + exit_price * exit_slippage_bps / 10000
    )

    total_cost = fees + gst + slippage

    return {

        "Entry_Fee_Points": entry_fee,

        "Exit_Fee_Points": exit_fee,

        "Fee_Points": fees,

        "GST_Points": gst,

        "Slippage_Points": slippage,

        "Total_Cost_Points": total_cost,

        "Funding_Included": False
    }
