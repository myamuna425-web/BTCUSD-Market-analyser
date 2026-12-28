# ============================================================
# STEP 9H.6B — ORIGINAL COVER EXECUTION
# ============================================================

from pathlib import Path
import ast
import hashlib
import math

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent

SOURCE_PATH = ROOT / "Original_Cell16C_Source.txt"

COST_RATE = 0.00069

REQUIRED_FUNCTIONS = (
    "protective_price_16C",
    "scan_dynamic_cover_16C"
)


# ============================================================
# 01. RECOVER ORIGINAL FUNCTIONS
# ============================================================

def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def load_original_cover():

    require(
        SOURCE_PATH.is_file(),
        f"Source file missing: {SOURCE_PATH}"
    )

    source = SOURCE_PATH.read_text(
        encoding="utf-8-sig"
    )

    tree = ast.parse(source)

    functions = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name in REQUIRED_FUNCTIONS
    ]

    require(
        len(functions) == 2
        and {node.name for node in functions}
        == set(REQUIRED_FUNCTIONS),
        "Original cover functions missing or duplicated"
    )

    constants = [
        node.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name)
            and target.id == "COST_RATE_16C"
            for target in node.targets
        )
    ]

    require(
        len(constants) == 1,
        "Original cost constant missing"
    )

    require(
        ast.literal_eval(constants[0]) == COST_RATE,
        "Original cost rate mismatch"
    )

    module = ast.Module(
        body=functions,
        type_ignores=[]
    )

    namespace = {
        "np": np,
        "pd": pd,
        "COST_RATE_16C": COST_RATE
    }

    exec(
        compile(
            module,
            str(SOURCE_PATH),
            "exec"
        ),
        namespace
    )

    return (
        namespace["protective_price_16C"],
        namespace["scan_dynamic_cover_16C"]
    )


protective_price, scan_dynamic_cover = (
    load_original_cover()
)


# ============================================================
# 02. PLANNED COVER CALCULATION
# ============================================================

def build_cover_plan(candidate, fill_price=None):

    direction = candidate["Original_Direction"]

    entry = float(candidate["Candidate_Entry"])

    stop = float(candidate["Candidate_Stop"])

    target = float(candidate["Candidate_Target"])

    enabled = bool(candidate["Cover_Enabled"])

    adjusted = bool(
        candidate["Cover_Cost_Adjusted_BE"]
    )

    activation = float(
        candidate["Cover_Activation_Points"]
    )

    lock = float(
        candidate["Cover_Lock_Points"]
    )

    rate = float(
        candidate["Cover_Execution_Cost_Rate"]
    )

    actual_fill_available = fill_price is not None

    fill = (
        float(fill_price)
        if actual_fill_available
        else entry
    )

    require(
        direction in ("BUY", "SELL"),
        "Invalid direction"
    )

    require(
        np.isfinite([
            entry, stop, target, fill,
            activation, lock, rate
        ]).all(),
        "Non-finite cover parameters"
    )

    require(
        min(entry, stop, target, fill) > 0,
        "Invalid price"
    )

    require(
        activation >= 0 and lock >= 0,
        "Invalid cover parameters"
    )

    if enabled and adjusted:

        require(
            math.isclose(
                rate,
                COST_RATE,
                rel_tol=0,
                abs_tol=1e-12
            ),
            "Cover cost rate mismatch"
        )

    sign = 1 if direction == "BUY" else -1

    result = {

        "Cover_Enabled": enabled,

        "Cover_Method": candidate["Cover_Method"],

        "Cover_Activation_Points": activation,

        "Cover_Lock_Points": lock,

        "Cover_Cost_Adjusted_BE": adjusted,

        "Cover_Execution_Cost_Rate": rate,

        "Reference_Fill_Price": fill,

        "Actual_Fill_Available":
            actual_fill_available,

        "Estimated_Only":
            not actual_fill_available,

        "Cover_Trigger": None,

        "Protective_Stop": None,

        "Effective_Stop": stop,

        "Protection_Fallback": False,

        "Protection_Valid": False,

        "Cover_Activated": False,

        "Requires_Completed_Candle": True,

        "Effective_From_Next_Bar": True,

        "Additional_NO_TRADE_Gate": False,

        "Direction_Override": False,

        "Trade_Authorized": False,

        "Production_Ready": False
    }

    if not enabled:

        result["Status"] = "COVER_DISABLED"

        return result

    protective = protective_price(
        direction,
        fill,
        lock,
        adjusted
    )

    valid = (

        np.isfinite(protective)

        and protective > 0

        and sign * (protective - stop) > 0

        and sign * (target - protective) > 0

    )

    if not valid:

        result["Status"] = "PROTECTION_FALLBACK"

        result["Protection_Fallback"] = True

        return result

    result.update({

        "Status": "COVER_PLAN_READY",

        "Cover_Trigger":
            fill + sign * activation,

        "Protective_Stop":
            float(protective),

        "Protection_Valid": True

    })

    return result


# ============================================================
# 03. VALIDATION
# ============================================================

def self_test():

    print("=" * 65)

    print("STEP 9H.6B - ORIGINAL COVER EXECUTION")

    print("=" * 65)

    checks = []

    source_hash_before = hashlib.sha256(
        SOURCE_PATH.read_bytes()
    ).hexdigest()

    def check(name, condition):

        require(condition, f"FAIL: {name}")

        checks.append(name)

    times = list(
        pd.date_range(
            "2026-01-01 00:15",
            periods=5,
            freq="15min",
            tz="UTC"
        )
    )

    buy_prices = np.array([

        [70000, 70080, 69980, 70020],

        [70020, 70380, 70000, 70350],

        [70350, 70400, 70050, 70100],

        [70100, 70200, 69900, 70000],

        [70000, 70100, 69600, 69700]

    ], dtype=float)

    sell_prices = np.array([

        [70000, 70020, 69920, 69980],

        [69980, 70000, 69620, 69650],

        [69650, 69950, 69600, 69900],

        [69900, 70100, 69800, 70000],

        [70000, 70400, 69900, 70300]

    ], dtype=float)

    # --------------------------------------------------------
    # A. Original synthetic execution tests
    # --------------------------------------------------------

    buy = scan_dynamic_cover(

        "BUY", 70000, 69600, 71000,

        1, 5, 300, 50, True,

        buy_prices, times

    )

    check(
        "BUY completed-candle activation",
        buy["Cover_Activated"]
        and buy["Cover_Activation_Time"] == times[1]
    )

    check(
        "BUY next-bar protection",
        buy["Protection_Exit"]
        and buy["Protection_Exit_Bar"] == 3
    )

    sell = scan_dynamic_cover(

        "SELL", 70000, 70400, 69000,

        1, 5, 300, 50, True,

        sell_prices, times

    )

    check(
        "SELL dynamic protection",
        sell["Cover_Activated"]
        and sell["Protection_Exit"]
        and sell["Protection_Exit_Bar"] == 3
    )

    for direction in ("BUY", "SELL"):

        sign = 1 if direction == "BUY" else -1

        protected = protective_price(
            direction, 70000, 50, True
        )

        net = (

            sign * (protected - 70000)

            - COST_RATE * (70000 + protected)

        )

        check(
            f"{direction} exact cost-adjusted lock",
            math.isclose(
                net, 50,
                rel_tol=0,
                abs_tol=1e-8
            )
        )

    entry_only = scan_dynamic_cover(

        "BUY", 70000, 69600, 71000,

        1, 1, 10, 0, True,

        buy_prices, times

    )

    check(
        "No entry-candle activation",
        not entry_only["Cover_Activated"]
    )

    exit_only = scan_dynamic_cover(

        "BUY", 70000, 69600, 71000,

        1, 2, 300, 0, True,

        buy_prices, times

    )

    check(
        "No original exit-candle activation",
        not exit_only["Cover_Activated"]
    )

    gap_prices = buy_prices.copy()

    gap_prices[2] = [
        69900, 70000, 69800, 69950
    ]

    gap = scan_dynamic_cover(

        "BUY", 70000, 69600, 71000,

        1, 5, 300, 50, True,

        gap_prices, times

    )

    check(
        "Adverse opening gap",
        gap["Protection_Exit"]
        and gap["Protection_Exit_Price"] == 69900
    )

    target_gap_prices = buy_prices.copy()

    target_gap_prices[2] = [
        71100, 71200, 70000, 70500
    ]

    target_gap = scan_dynamic_cover(

        "BUY", 70000, 69600, 71000,

        1, 3, 300, 50, True,

        target_gap_prices, times

    )

    check(
        "Opening target-gap precedence",
        not target_gap["Protection_Exit"]
    )

    fallback = scan_dynamic_cover(

        "BUY", 70000, 69600, 70050,

        1, 5, 20, 0, True,

        buy_prices, times

    )

    check(
        "Invalid protection fallback",
        fallback["Protection_Fallback"]
        and not fallback["Protection_Exit"]
    )

    # --------------------------------------------------------
    # B. Consolidated analyzer cover-plan tests
    # --------------------------------------------------------

    candidate = {

        "Original_Direction": "BUY",

        "Candidate_Entry": 70000.0,

        "Candidate_Stop": 69600.0,

        "Candidate_Target": 71000.0,

        "Cover_Enabled": True,

        "Cover_Method": "SYNTHETIC_TEST",

        "Cover_Activation_Points": 300.0,

        "Cover_Lock_Points": 50.0,

        "Cover_Cost_Adjusted_BE": True,

        "Cover_Execution_Cost_Rate": COST_RATE

    }

    snapshot = dict(candidate)

    plan = build_cover_plan(candidate)

    check(
        "Valid planned cover",
        plan["Protection_Valid"]
    )

    check(
        "Estimated fill identified",
        plan["Estimated_Only"]
        and not plan["Actual_Fill_Available"]
    )

    check(
        "BUY planned trigger",
        plan["Cover_Trigger"] == 70300
    )

    check(
        "Original formula preserved",
        plan["Protective_Stop"]
        == protective_price(
            "BUY", 70000, 50, True
        )
    )

    check(
        "Initial SL remains effective",
        plan["Effective_Stop"] == 69600
        and not plan["Cover_Activated"]
    )

    actual = build_cover_plan(
        candidate,
        fill_price=69950
    )

    check(
        "Actual fill recalculation",
        actual["Actual_Fill_Available"]
        and not actual["Estimated_Only"]
        and actual["Cover_Trigger"] == 70250
        and actual["Protective_Stop"]
        == protective_price(
            "BUY", 69950, 50, True
        )
    )

    sell_candidate = dict(
        candidate,
        Original_Direction="SELL",
        Candidate_Stop=70400,
        Candidate_Target=69000
    )

    sell_plan = build_cover_plan(
        sell_candidate
    )

    check(
        "SELL planned cover",
        sell_plan["Protection_Valid"]
        and sell_plan["Cover_Trigger"] == 69700
    )

    disabled = build_cover_plan(
        dict(candidate, Cover_Enabled=False)
    )

    check(
        "Disabled cover preserves SL",
        disabled["Status"] == "COVER_DISABLED"
        and disabled["Effective_Stop"] == 69600
        and disabled["Protective_Stop"] is None
    )

    invalid = build_cover_plan(
        dict(candidate, Candidate_Target=70050)
    )

    check(
        "Invalid cover preserves opportunity",
        invalid["Protection_Fallback"]
        and invalid["Effective_Stop"] == 69600
        and not invalid["Additional_NO_TRADE_Gate"]
    )

    gross_plan = build_cover_plan(
        dict(
            candidate,
            Cover_Cost_Adjusted_BE=False
        )
    )

    check(
        "Non-cost-adjusted cover preserved",
        gross_plan["Protective_Stop"] == 70050
    )

    check(
        "Original candidate unchanged",
        candidate == snapshot
    )

    check(
        "No direction override or additional filter",
        not plan["Direction_Override"]
        and not plan["Additional_NO_TRADE_Gate"]
    )

    check(
        "Trading authorization protected",
        not plan["Trade_Authorized"]
        and not plan["Production_Ready"]
    )

    check(
        "Original source unchanged",
        hashlib.sha256(
            SOURCE_PATH.read_bytes()
        ).hexdigest() == source_hash_before
    )

    # --------------------------------------------------------
    # C. Compact final summary
    # --------------------------------------------------------

    print("\nBUY cover stop:", round(
        plan["Protective_Stop"], 2
    ))

    print("SELL cover stop:", round(
        sell_plan["Protective_Stop"], 2
    ))

    print("\n" + "=" * 65)

    print("FINAL SUMMARY")

    print("=" * 65)

    print(f"Validation checks: {len(checks)}/24")

    print("Original cover functions: 2/2")

    print("Original synthetic checks: 10/10")

    print("Cover plan checks: 14/14")

    print("Cost-adjusted formula: VERIFIED")

    print("Actual fill recalculation: ENABLED")

    print("Completed-candle activation: PRESERVED")

    print("Next-bar protection: PRESERVED")

    print("Invalid cover fallback: PRESERVED")

    print("Original opportunities rejected: NO")

    print("Additional NO_TRADE filters: NO")

    print("Direction override: NO")

    print("New training: NO")

    print("Automatic trading: NO")

    print("Profitability verified: NO")

    print("Production ready: NO")

    print("COVER EXECUTION MODULE: PASSED")

    print("=" * 65)


if __name__ == "__main__":

    self_test()