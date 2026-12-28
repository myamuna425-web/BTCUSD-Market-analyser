# ================================================================
# CELL 19A.4 — STRATEGY-WISE ROOT CAUSE DIAGNOSIS
# ================================================================

import hashlib
import json
import time
from pathlib import Path
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd

START_19A4 = time.perf_counter()

print("=" * 78)
print("CELL 19A.4 — STRATEGY-WISE ROOT CAUSE DIAGNOSIS")
print("=" * 78)

# ================================================================
# 1. PROJECT RECOVERY
# ================================================================

ROOT_19A4 = Path(
    globals().get(
        "V3_ROOT_19A3",
        Path.cwd() / "BTCUSD_V3_Integration"
    )
).resolve()

PROJECT_19A4 = ROOT_19A4.parent
CONFIG_19A4 = ROOT_19A4 / "06_Configuration"

CHECKS_19A4 = []
SOURCE_HASHES_19A4 = {}
ARTIFACTS_19A4 = []

def check_19A4(name, condition):

    passed = bool(condition)

    CHECKS_19A4.append({
        "Check": name,
        "Passed": passed
    })

    if not passed:
        raise AssertionError(f"[FAIL] {name}")

    print(f"[PASS] {name}")


def sha_19A4(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()


def require_19A4(df, columns, name):

    check_19A4(
        f"{name}: DataFrame",
        isinstance(df, pd.DataFrame)
    )

    missing = sorted(
        set(columns) - set(df.columns)
    )

    check_19A4(
        f"{name}: required columns; missing={missing}",
        not missing
    )


def pct_19A4(numerator, denominator):

    return (
        100.0 * numerator / denominator
        if denominator > 0
        else np.nan
    )


def pf_19A4(values):

    values = np.asarray(values, dtype=float)

    gains = values[values > 0].sum()
    losses = -values[values < 0].sum()

    if losses > 0:
        return float(gains / losses)

    return np.inf if gains > 0 else np.nan


check_19A4(
    "Project directory exists",
    ROOT_19A4.is_dir()
)

# ================================================================
# 2. VERIFY PREVIOUS CHECKPOINTS
# ================================================================

MANIFESTS_19A4 = {}

for cell in [
    "04",
    "08",
    "09A",
    "16C",
    "18C",
    "19A1",
    "19A2",
    "19A3"
]:

    path = CONFIG_19A4 / (
        f"Cell{cell}_Checkpoint_Manifest.json"
    )

    check_19A4(
        f"Cell {cell}: manifest exists",
        path.is_file()
    )

    SOURCE_HASHES_19A4[str(path)] = sha_19A4(path)

    manifest = json.loads(
        path.read_text(encoding="utf-8")
    )

    check_19A4(
        f"Cell {cell}: checkpoint passed",
        manifest.get(f"Cell{cell}_Passed") is True
    )

    MANIFESTS_19A4[cell] = manifest


# ================================================================
# 3. VERIFIED ARTIFACT LOADER
# ================================================================

def artifact_19A4(cell, filename):

    records = MANIFESTS_19A4[cell].get(
        "Artifacts", []
    )

    matches = [
        record for record in records
        if Path(record.get("Path", "")).name
        == filename
    ]

    check_19A4(
        f"{filename}: unique manifest record",
        len(matches) == 1
    )

    record = matches[0]
    raw_path = Path(record["Path"])

    candidates = (
        [raw_path]
        if raw_path.is_absolute()
        else [
            PROJECT_19A4 / raw_path,
            ROOT_19A4 / raw_path
        ]
    )

    existing = list(dict.fromkeys(
        p.resolve()
        for p in candidates
        if p.is_file()
    ))

    check_19A4(
        f"{filename}: unique existing file",
        len(existing) == 1
    )

    path = existing[0]

    check_19A4(
        f"{filename}: inside project",
        path.is_relative_to(PROJECT_19A4)
    )

    actual_hash = sha_19A4(path)

    check_19A4(
        f"{filename}: SHA256 verified",
        actual_hash.lower()
        == str(record["SHA256"]).lower()
    )

    SOURCE_HASHES_19A4[str(path)] = actual_hash

    if path.suffix == ".joblib":
        return joblib.load(path)

    if path.suffix == ".csv":
        return pd.read_csv(path)

    if path.suffix == ".json":
        return json.loads(
            path.read_text(encoding="utf-8")
        )

    raise ValueError(
        f"Unsupported artifact: {path}"
    )


DIRECTION_19A4 = artifact_19A4(
    "19A2",
    "V3_TRAIN_Primary_Direction_Evidence.joblib"
)

ORIGINAL_19A4 = artifact_19A4(
    "04",
    "V3_TRAIN_Original_Arm_Inputs.joblib"
)

REPLAY_19A4 = artifact_19A4(
    "09A",
    "V3_TRAIN_Verified_Replay_Results.joblib"
)

DYNAMIC_19A4 = artifact_19A4(
    "16C",
    "V3_TRAIN_Dynamic_Isolated_Outcomes.joblib"
)

PORTFOLIO_19A4 = artifact_19A4(
    "18C",
    "V3_TRAIN_Final_Four_Arm_Portfolio.joblib"
)

ISOLATED_19A4 = artifact_19A4(
    "18C",
    "V3_TRAIN_Final_Four_Arm_Isolated.joblib"
)

COVER_19A4 = artifact_19A4(
    "18C",
    "Final_Cover_Effectiveness.csv"
)

WINDOWS_19A4 = artifact_19A4(
    "08",
    "V3_TRAIN_Execution_Windows_LABEL_ONLY.joblib"
)

print("\n--- RECOVERED EVIDENCE ---")

for name, df in {
    "Direction": DIRECTION_19A4,
    "Original": ORIGINAL_19A4,
    "Replay": REPLAY_19A4,
    "Dynamic": DYNAMIC_19A4,
    "Portfolio": PORTFOLIO_19A4,
    "Isolated": ISOLATED_19A4,
    "Cover": COVER_19A4
}.items():

    print(f"{name}: {df.shape}")


# ================================================================
# 4. SCHEMA NORMALIZATION
# ================================================================

def alias_19A4(df, target, alternatives):

    df = df.copy()

    if target in df.columns:
        return df

    available = [
        c for c in alternatives
        if c in df.columns
    ]

    check_19A4(
        f"Resolve {target}: {available}",
        len(available) == 1
    )

    df[target] = df[available[0]].copy()

    return df


PORTFOLIO_19A4 = alias_19A4(
    PORTFOLIO_19A4,
    "Arm",
    ["Research_Arm"]
)

ISOLATED_19A4 = alias_19A4(
    ISOLATED_19A4,
    "Arm",
    ["Research_Arm"]
)

for column in [
    "Filled",
    "Outcome",
    "Gross_Points",
    "Total_Cost_Points",
    "Net_Points"
]:

    ISOLATED_19A4 = alias_19A4(
        ISOLATED_19A4,
        column,
        [f"Isolated_{column}"]
    )


for name, df in {
    "Direction": DIRECTION_19A4,
    "Original": ORIGINAL_19A4,
    "Replay": REPLAY_19A4,
    "Dynamic": DYNAMIC_19A4,
    "Portfolio": PORTFOLIO_19A4,
    "Isolated": ISOLATED_19A4
}.items():

    require_19A4(
        df,
        ["Signal_ID", "Partition"],
        name
    )

    check_19A4(
        f"{name}: TRAIN only",
        set(df["Partition"].unique()) == {"TRAIN"}
    )


require_19A4(
    ORIGINAL_19A4,
    [
        "Signal_ID",
        "Strategy",
        "Original_Direction",
        "Original_Entry",
        "Original_Stop",
        "Original_Target",
        "Original_Risk",
        "Original_Reward"
    ],
    "Original setups"
)

require_19A4(
    REPLAY_19A4,
    [
        "Signal_ID",
        "Arm",
        "Filled",
        "Outcome",
        "Gross_Points",
        "Total_Cost_Points",
        "Net_Points"
    ],
    "Verified replay"
)

require_19A4(
    DIRECTION_19A4,
    ["Signal_ID", "Direction_Evidence"],
    "Independent direction"
)

require_19A4(
    DYNAMIC_19A4,
    ["Signal_ID", "Filled", "Net_Points"],
    "Dynamic outcomes"
)


# ================================================================

# 5. RECOVER PRIMARY DIRECTION EVIDENCE
# ================================================================

PRIMARY_COUNTS_19A4 = {
    "ADVERSE_FIRST_LATER_RECOVERY": 113,
    "ADVERSE_FIRST_NO_CORRECT_CLOSE": 189,
    "AMBIGUOUS_SEQUENCE": 12,
    "FAVOURABLE_FIRST_ECONOMIC_CLOSE": 187,
    "FAVOURABLE_FIRST_NONPOSITIVE_CLOSE": 135,
    "NEITHER_300_POINT_BARRIER": 1
}

SIGNAL_IDS_19A4 = set(
    ORIGINAL_19A4["Signal_ID"]
)

# Recover the exact verified evidence from Cell 19A.3.

VERIFIED_EXECUTION_19A4 = artifact_19A4(
    "19A3",
    "V3_TRAIN_Execution_Failure_Evidence.joblib"
)

require_19A4(
    VERIFIED_EXECUTION_19A4,
    [
        "Signal_ID",
        "Partition",
        "Original_Direction",
        "Strategy",
        "Prediction",
        "Direction_Evidence"
    ],
    "Verified Cell 19A.3 evidence"
)

check_19A4(
    "Verified evidence contains 637 rows",
    len(VERIFIED_EXECUTION_19A4) == 637
)

check_19A4(
    "Verified evidence signal IDs unique",
    VERIFIED_EXECUTION_19A4["Signal_ID"].is_unique
)

check_19A4(
    "Verified evidence TRAIN only",
    set(
        VERIFIED_EXECUTION_19A4["Partition"]
    ) == {"TRAIN"}
)

check_19A4(
    "Verified signal population parity",
    set(
        VERIFIED_EXECUTION_19A4["Signal_ID"]
    ) == SIGNAL_IDS_19A4
)

PRIMARY_19A4 = VERIFIED_EXECUTION_19A4[
    [
        "Signal_ID",
        "Partition",
        "Strategy",
        "Original_Direction",
        "Prediction",
        "Direction_Evidence"
    ]
].copy()

PRIMARY_DESCRIPTION_19A4 = (
    "Direct recovery from SHA256-verified "
    "Cell19A3 execution failure evidence"
)

check_19A4(
    "637 primary direction observations",
    len(PRIMARY_19A4) == 637
)

check_19A4(
    "Original direction and prediction parity",
    PRIMARY_19A4["Original_Direction"].eq(
        PRIMARY_19A4["Prediction"]
    ).all()
)

check_19A4(
    "Primary direction category counts reconcile",
    PRIMARY_19A4["Direction_Evidence"]
    .value_counts()
    .to_dict() == PRIMARY_COUNTS_19A4
)

# Validate the frozen direction research contract.

DIRECTION_CONTRACT_19A4 = (
    MANIFESTS_19A4["19A2"]["Research_Contract"]
)

check_19A4(
    "Primary horizon remains 48 bars",
    DIRECTION_CONTRACT_19A4[
        "Primary_Horizon_Bars"
    ] == 48
)

check_19A4(
    "Primary barrier remains 300 points",
    DIRECTION_CONTRACT_19A4[
        "Primary_Barrier_Points"
    ] == 300
)

# Cross-check against the verified Cell 19A.2 artifact.
# Identify the original source using the exact
# signal-level evidence, not aggregate counts.

REFERENCE_19A4 = PRIMARY_19A4.set_index(
    "Signal_ID"
).sort_index()

MATCHED_SOURCES_19A4 = []

for source_name, group in DIRECTION_19A4.groupby(
    "Source",
    dropna=False
):

    if len(group) != 637:
        continue

    if not group["Signal_ID"].is_unique:
        continue

    if set(group["Signal_ID"]) != SIGNAL_IDS_19A4:
        continue

    ordered = group.set_index(
        "Signal_ID"
    ).sort_index()

    columns = [
        "Direction_Evidence",
        "Prediction",
        "Original_Direction",
        "Strategy"
    ]

    parity = all(
        np.array_equal(
            ordered[column].astype(str).to_numpy(),
            REFERENCE_19A4[column].astype(str).to_numpy()
        )
        for column in columns
    )

    if parity:
        MATCHED_SOURCES_19A4.append(
            str(source_name)
        )

check_19A4(
    "Cell19A2 signal-level direction parity",
    len(MATCHED_SOURCES_19A4) >= 1
)

print("\n--- VERIFIED PRIMARY POPULATION ---")
print("Rows:", len(PRIMARY_19A4))
print("Matched sources:", MATCHED_SOURCES_19A4)

print(
    PRIMARY_19A4["Direction_Evidence"]
    .value_counts()
)

print(
    "Recovery method:",
    PRIMARY_DESCRIPTION_19A4
)

# ================================================================
# 6. CONSTRUCT MASTER STRATEGY AUDIT
# ================================================================

BASE_REPLAY_19A4 = REPLAY_19A4.loc[
    REPLAY_19A4["Arm"].eq(
        "ORIGINAL_BASELINE"
    )
].copy()

check_19A4(
    "637 original replay observations",
    len(BASE_REPLAY_19A4) == 637
)

check_19A4(
    "Original replay signal IDs unique",
    BASE_REPLAY_19A4["Signal_ID"].is_unique
)

check_19A4(
    "Original setup signal IDs unique",
    ORIGINAL_19A4["Signal_ID"].is_unique
)

REPLAY_COLUMNS_19A4 = [
    "Signal_ID",
    "Filled",
    "Outcome",
    "Gross_Points",
    "Total_Cost_Points",
    "Net_Points"
]

MASTER_19A4 = ORIGINAL_19A4.merge(
    BASE_REPLAY_19A4[REPLAY_COLUMNS_19A4],
    on="Signal_ID",
    how="left",
    validate="one_to_one"
).merge(
    PRIMARY_19A4[[
        "Signal_ID",
        "Direction_Evidence"
    ]],
    on="Signal_ID",
    how="left",
    validate="one_to_one"
)

check_19A4(
    "Master audit contains 637 signals",
    len(MASTER_19A4) == 637
)

check_19A4(
    "No missing direction or execution evidence",
    not MASTER_19A4[[
        "Filled",
        "Outcome",
        "Net_Points",
        "Direction_Evidence"
    ]].isna().any().any()
)

MASTER_19A4["Executed"] = (
    MASTER_19A4["Filled"].astype(bool)
)

MASTER_19A4["Net_Winner"] = (
    MASTER_19A4["Executed"]
    & MASTER_19A4["Net_Points"].gt(0)
)

MASTER_19A4["Net_Loser"] = (
    MASTER_19A4["Executed"]
    & MASTER_19A4["Net_Points"].lt(0)
)

MASTER_19A4["Stopped"] = (
    MASTER_19A4["Outcome"].eq("STOP")
)

MASTER_19A4["Target_Hit"] = (
    MASTER_19A4["Outcome"].eq("TARGET")
)

MASTER_19A4["Blocked"] = (
    MASTER_19A4["Outcome"].eq("BLOCKED")
)

MASTER_19A4["Not_Filled"] = (
    ~MASTER_19A4["Executed"]
    & ~MASTER_19A4["Blocked"]
)

MASTER_19A4["Favourable_First"] = (
    MASTER_19A4["Direction_Evidence"]
    .str.startswith("FAVOURABLE_FIRST")
)

MASTER_19A4["Adverse_First"] = (
    MASTER_19A4["Direction_Evidence"]
    .str.startswith("ADVERSE_FIRST")
)

MASTER_19A4["Adverse_No_Recovery_Close"] = (
    MASTER_19A4["Direction_Evidence"].eq(
        "ADVERSE_FIRST_NO_CORRECT_CLOSE"
    )
)

MASTER_19A4["Adverse_Later_Recovery"] = (
    MASTER_19A4["Direction_Evidence"].eq(
        "ADVERSE_FIRST_LATER_RECOVERY"
    )
)

MASTER_19A4["Favourable_Economic_Close"] = (
    MASTER_19A4["Direction_Evidence"].eq(
        "FAVOURABLE_FIRST_ECONOMIC_CLOSE"
    )
)

MASTER_19A4["Planned_RR"] = (
    MASTER_19A4["Original_Reward"]
    / MASTER_19A4["Original_Risk"]
)

check_19A4(
    "Positive planned risk",
    MASTER_19A4["Original_Risk"].gt(0).all()
)

check_19A4(
    "Positive planned reward",
    MASTER_19A4["Original_Reward"].gt(0).all()
)

for column, expected in {
    "Executed": 254,
    "Net_Winner": 163,
    "Net_Loser": 91,
    "Stopped": 87,
    "Target_Hit": 163,
    "Blocked": 188,
    "Not_Filled": 195,
    "Favourable_First": 322,
    "Adverse_First": 302
}.items():

    check_19A4(
        f"{column}: reconciles to previous audit",
        MASTER_19A4[column].sum() == expected
    )

check_19A4(
    "Original net points reconcile",
    np.isclose(
        MASTER_19A4["Net_Points"].sum(),
        -24064.300783,
        atol=1e-5,
        rtol=0
    )
)


# ================================================================
# 7. DYNAMIC SETUP FEASIBILITY
# ================================================================

DYNAMIC_WORK_19A4 = DYNAMIC_19A4[[
    "Signal_ID",
    "Filled",
    "Net_Points"
]].copy()

DYNAMIC_WORK_19A4["Profitable"] = (
    DYNAMIC_WORK_19A4["Filled"].astype(bool)
    & DYNAMIC_WORK_19A4["Net_Points"].gt(0)
)

DYNAMIC_FEASIBILITY_19A4 = (
    DYNAMIC_WORK_19A4
    .groupby("Signal_ID", as_index=False)
    .agg(
        Tested_Candidates=("Profitable", "size"),
        Profitable_Candidates=("Profitable", "sum"),
        Best_Isolated_Net_Points=("Net_Points", "max")
    )
)

DYNAMIC_FEASIBILITY_19A4[
    "Profitable_Candidate_Exists"
] = (
    DYNAMIC_FEASIBILITY_19A4[
        "Profitable_Candidates"
    ].gt(0)
)

DYNAMIC_FEASIBILITY_19A4[
    "Profitable_Candidate_Rate_Pct"
] = (
    100
    * DYNAMIC_FEASIBILITY_19A4[
        "Profitable_Candidates"
    ]
    / DYNAMIC_FEASIBILITY_19A4[
        "Tested_Candidates"
    ]
)

MASTER_19A4 = MASTER_19A4.merge(
    DYNAMIC_FEASIBILITY_19A4,
    on="Signal_ID",
    how="left",
    validate="one_to_one"
)

check_19A4(
    "Dynamic feasibility covers all 637 signals",
    MASTER_19A4["Tested_Candidates"]
    .notna().all()
)

check_19A4(
    "53 original losses have profitable alternatives",
    (
        MASTER_19A4["Net_Loser"]
        & MASTER_19A4[
            "Profitable_Candidate_Exists"
        ]
    ).sum() == 53
)

check_19A4(
    "49 original stops have profitable alternatives",
    (
        MASTER_19A4["Stopped"]
        & MASTER_19A4[
            "Profitable_Candidate_Exists"
        ]
    ).sum() == 49
)


# ================================================================
# 8. STRATEGY-WISE DIRECTION DIAGNOSIS
# ================================================================

DIRECTION_ROWS_19A4 = []

for strategy, group in MASTER_19A4.groupby(
    "Strategy", observed=True
):

    n = len(group)
    fav = int(group["Favourable_First"].sum())
    adv = int(group["Adverse_First"].sum())

    DIRECTION_ROWS_19A4.append({

        "Strategy": strategy,

        "Opportunities": n,

        "BUY": int(
            group["Original_Direction"].eq("BUY").sum()
        ),

        "SELL": int(
            group["Original_Direction"].eq("SELL").sum()
        ),

        "Favourable_First": fav,

        "Adverse_First": adv,

        "Unresolved": n - fav - adv,

        "Favourable_First_Pct": pct_19A4(fav, n),

        "Adverse_First_Pct": pct_19A4(adv, n),

        "Adverse_No_Recovery_Close": int(
            group["Adverse_No_Recovery_Close"].sum()
        ),

        "Adverse_Later_Recovery": int(
            group["Adverse_Later_Recovery"].sum()
        ),

        "Favourable_Economic_Close": int(
            group["Favourable_Economic_Close"].sum()
        ),

        "Favourable_Economic_Close_Pct": pct_19A4(
            group["Favourable_Economic_Close"].sum(),
            n
        ),

        "Direction_Evidence_Is_Retrospective": True

    })

STRATEGY_DIRECTION_19A4 = pd.DataFrame(
    DIRECTION_ROWS_19A4
)

print("\n" + "=" * 78)
print("A. STRATEGY-WISE DIRECTION EVIDENCE")
print("=" * 78)

display(
    STRATEGY_DIRECTION_19A4.round(4)
)


# ================================================================
# 9. STRATEGY-WISE EXECUTION ECONOMICS
# ================================================================

EXECUTION_ROWS_19A4 = []

for strategy, group in MASTER_19A4.groupby(
    "Strategy", observed=True
):

    trades = group.loc[group["Executed"]]
    winners = trades.loc[trades["Net_Winner"]]
    losers = trades.loc[trades["Net_Loser"]]

    n = len(group)
    executions = len(trades)

    gross = trades["Gross_Points"].sum()
    costs = trades["Total_Cost_Points"].sum()
    net = trades["Net_Points"].sum()

    mean_win = winners["Net_Points"].mean()
    mean_loss = -losers["Net_Points"].mean()

    empirical_be = (
        100 * mean_loss / (mean_win + mean_loss)
        if pd.notna(mean_win)
        and pd.notna(mean_loss)
        and mean_win + mean_loss > 0
        else np.nan
    )

    EXECUTION_ROWS_19A4.append({

        "Strategy": strategy,
        "Opportunities": n,
        "Executions": executions,

        "Execution_Rate_Pct": pct_19A4(
            executions, n
        ),

        "Winners": len(winners),
        "Losers": len(losers),

        "Win_Rate_Pct": pct_19A4(
            len(winners), executions
        ),

        "Stops": int(group["Stopped"].sum()),

        "Targets": int(group["Target_Hit"].sum()),

        "Blocked": int(group["Blocked"].sum()),

        "Not_Filled": int(group["Not_Filled"].sum()),

        "Mean_Planned_Risk": (
            trades["Original_Risk"].mean()
        ),

        "Mean_Planned_Reward": (
            trades["Original_Reward"].mean()
        ),

        "Mean_Planned_RR": (
            trades["Planned_RR"].mean()
        ),

        "Mean_Net_Winner": mean_win,
        "Mean_Net_Loser_Abs": mean_loss,

        "Empirical_Breakeven_Win_Rate_Pct": (
            empirical_be
        ),

        "Gross_Points": gross,
        "Cost_Points": costs,
        "Net_Points": net,

        "Mean_Cost_Per_Execution": (
            costs / executions
            if executions else np.nan
        ),

        "Net_Points_Per_Execution": (
            net / executions
            if executions else np.nan
        ),

        "Profit_Factor_Points": pf_19A4(
            trades["Net_Points"]
        ),

        "Gross_Positive": bool(gross > 0),

        "Net_Positive": bool(net > 0)

    })

STRATEGY_EXECUTION_19A4 = pd.DataFrame(
    EXECUTION_ROWS_19A4
)

print("\n" + "=" * 78)
print("B. STRATEGY-WISE EXECUTION ECONOMICS")
print("=" * 78)

display(
    STRATEGY_EXECUTION_19A4.round(4)
)


# ================================================================
# 10. STRATEGY-WISE LOSS ATTRIBUTION
# ================================================================

LOSS_ROWS_19A4 = []

TOTAL_LOSS_POINTS_19A4 = (
    -MASTER_19A4.loc[
        MASTER_19A4["Net_Loser"],
        "Net_Points"
    ].sum()
)

for strategy, group in MASTER_19A4.groupby(
    "Strategy", observed=True
):

    losses = group.loc[group["Net_Loser"]]

    adverse_losses = losses.loc[
        losses["Adverse_First"]
    ]

    favourable_losses = losses.loc[
        losses["Favourable_First"]
    ]

    no_recovery_losses = losses.loc[
        losses["Adverse_No_Recovery_Close"]
    ]

    recovery_losses = losses.loc[
        losses["Adverse_Later_Recovery"]
    ]

    loss_points = -losses["Net_Points"].sum()

    LOSS_ROWS_19A4.append({

        "Strategy": strategy,

        "Loss_Trades": len(losses),

        "Total_Loss_Points_Abs": loss_points,

        "Share_Of_All_Loss_Points_Pct": pct_19A4(
            loss_points,
            TOTAL_LOSS_POINTS_19A4
        ),

        "Adverse_First_Losers": len(adverse_losses),

        "Adverse_First_Loss_Pct": pct_19A4(
            len(adverse_losses), len(losses)
        ),

        "Adverse_No_Recovery_Close_Losers": (
            len(no_recovery_losses)
        ),

        "Adverse_No_Recovery_Close_Loss_Points": (
            no_recovery_losses["Net_Points"].sum()
        ),

        "Adverse_Later_Recovery_Losers": (
            len(recovery_losses)
        ),

        "Adverse_Later_Recovery_Loss_Points": (
            recovery_losses["Net_Points"].sum()
        ),

        "Favourable_First_Losers": (
            len(favourable_losses)
        ),

        "Favourable_First_Loss_Points": (
            favourable_losses["Net_Points"].sum()
        ),

        "Cost_Converted_Losses": int(
            losses["Gross_Points"].gt(0).sum()
        ),

        "Losses_With_Profitable_Alternative": int(
            losses["Profitable_Candidate_Exists"].sum()
        ),

        "Losses_Without_Profitable_Alternative": int(
            (~losses[
                "Profitable_Candidate_Exists"
            ]).sum()
        )

    })

STRATEGY_LOSSES_19A4 = pd.DataFrame(
    LOSS_ROWS_19A4
)

print("\n" + "=" * 78)
print("C. STRATEGY-WISE LOSS EVIDENCE")
print("=" * 78)

display(
    STRATEGY_LOSSES_19A4.round(4)
)


# ================================================================
# 11. STOP-LOSS RECOVERY BY STRATEGY
# ================================================================

# Resolve the verified exit timestamp from the replay schema.

STOP_REPLAY_19A4 = BASE_REPLAY_19A4.loc[
    BASE_REPLAY_19A4["Outcome"].eq("STOP")
].copy()

EXIT_TIME_OPTIONS_19A4 = [
    "Exit_Time",
    "Exit_Timestamp",
    "Exit_Candle_Time",
    "Release_Time"
]

AVAILABLE_EXIT_19A4 = [
    column
    for column in EXIT_TIME_OPTIONS_19A4
    if column in STOP_REPLAY_19A4.columns
]

check_19A4(
    "Verified stop exit timestamp available",
    len(AVAILABLE_EXIT_19A4) > 0
)

EXIT_COLUMN_19A4 = AVAILABLE_EXIT_19A4[0]

print("Stop observation timestamp:", EXIT_COLUMN_19A4)

STOP_REPLAY_19A4 = STOP_REPLAY_19A4.set_index(
    "Signal_ID"
)

STOP_ROWS_19A4 = []

for _, row in MASTER_19A4.loc[
    MASTER_19A4["Stopped"]
].iterrows():

    signal = row["Signal_ID"]

    check_19A4(
        f"Stop window exists: {signal}",
        signal in WINDOWS_19A4
    )

    window = WINDOWS_19A4[signal].copy()

    exit_time = pd.to_datetime(
        STOP_REPLAY_19A4.loc[
            signal, EXIT_COLUMN_19A4
        ],
        utc=True
    )

    close_time = pd.to_datetime(
        window["Close_Time"],
        utc=True
    )

    # Exclude the stop candle to avoid assuming
    # an unknown intrabar movement sequence.

    open_time = pd.to_datetime(
        window["Open_Time"],
        utc=True
    )

    future = window.loc[
        open_time >= exit_time
    ]

    entry = float(row["Original_Entry"])
    target = float(row["Original_Target"])

    if row["Original_Direction"] == "BUY":

        recovered_entry = (
            future["High"].ge(entry).any()
        )

        reached_target = (
            future["High"].ge(target).any()
        )

        reached_300 = (
            future["High"].ge(entry + 300).any()
        )

    else:

        recovered_entry = (
            future["Low"].le(entry).any()
        )

        reached_target = (
            future["Low"].le(target).any()
        )

        reached_300 = (
            future["Low"].le(entry - 300).any()
        )

    STOP_ROWS_19A4.append({

        "Signal_ID": signal,

        "Strategy": row["Strategy"],

        "Direction": row["Original_Direction"],

        "Exit_Time": exit_time,

        "Remaining_Bars": len(future),

        "Recovered_Entry": bool(recovered_entry),

        "Reached_Original_Target": bool(
            reached_target
        ),

        "Reached_300_From_Original_Entry": bool(
            reached_300
        ),

        "Profitable_Candidate_Exists": bool(
            row["Profitable_Candidate_Exists"]
        ),

        "Original_Net_Points": row["Net_Points"],

        "Label_Only": True

    })

STOP_DETAIL_19A4 = pd.DataFrame(
    STOP_ROWS_19A4
)

check_19A4(
    "87 stop exits audited",
    len(STOP_DETAIL_19A4) == 87
)

STOP_PARITY_19A4 = {

    "Recovered_Entry": int(
        STOP_DETAIL_19A4["Recovered_Entry"].sum()
    ),

    "Reached_Original_Target": int(
        STOP_DETAIL_19A4[
            "Reached_Original_Target"
        ].sum()
    )

}

# Compare against the previous verified audit.
# Do not silently accept a changed recovery definition.

check_19A4(
    "Post-stop entry recovery parity",
    STOP_PARITY_19A4["Recovered_Entry"] == 52
)

check_19A4(
    "Post-stop target recovery parity",
    STOP_PARITY_19A4[
        "Reached_Original_Target"
    ] == 42
)

STRATEGY_STOPS_19A4 = (
    STOP_DETAIL_19A4
    .groupby("Strategy", as_index=False)
    .agg(
        Stop_Exits=("Signal_ID", "size"),
        Recovered_Entry=("Recovered_Entry", "sum"),
        Reached_Target=(
            "Reached_Original_Target", "sum"
        ),
        Reached_300=(
            "Reached_300_From_Original_Entry", "sum"
        ),
        Profitable_Alternative=(
            "Profitable_Candidate_Exists", "sum"
        ),
        Net_Points_Lost=("Original_Net_Points", "sum")
    )
)

STRATEGY_STOPS_19A4["Entry_Recovery_Pct"] = (
    100
    * STRATEGY_STOPS_19A4["Recovered_Entry"]
    / STRATEGY_STOPS_19A4["Stop_Exits"]
)

STRATEGY_STOPS_19A4["Target_Recovery_Pct"] = (
    100
    * STRATEGY_STOPS_19A4["Reached_Target"]
    / STRATEGY_STOPS_19A4["Stop_Exits"]
)

STRATEGY_STOPS_19A4[
    "Profitable_Alternative_Pct"
] = (
    100
    * STRATEGY_STOPS_19A4[
        "Profitable_Alternative"
    ]
    / STRATEGY_STOPS_19A4["Stop_Exits"]
)

print("\n" + "=" * 78)
print("D. STRATEGY-WISE STOP RECOVERY")
print("=" * 78)

display(
    STRATEGY_STOPS_19A4.round(4)
)


# ================================================================
# 12. ENTRY AND MISSED OPPORTUNITIES
# ================================================================

ENTRY_ROWS_19A4 = []

for strategy, group in MASTER_19A4.groupby(
    "Strategy", observed=True
):

    missed = group.loc[group["Not_Filled"]]
    blocked = group.loc[group["Blocked"]]

    ENTRY_ROWS_19A4.append({

        "Strategy": strategy,

        "Opportunities": len(group),

        "Not_Filled": len(missed),

        "Blocked": len(blocked),

        "Favourable_First_Not_Filled": int(
            missed["Favourable_First"].sum()
        ),

        "Favourable_First_Blocked": int(
            blocked["Favourable_First"].sum()
        ),

        "Favourable_First_Not_Filled_Pct": pct_19A4(
            missed["Favourable_First"].sum(),
            len(missed)
        ),

        "Not_Filled_With_Profitable_Alternative": int(
            missed["Profitable_Candidate_Exists"].sum()
        ),

        "Blocked_With_Profitable_Alternative": int(
            blocked["Profitable_Candidate_Exists"].sum()
        ),

        "Not_Filled_Alternative_Pct": pct_19A4(
            missed["Profitable_Candidate_Exists"].sum(),
            len(missed)
        )

    })

STRATEGY_ENTRY_19A4 = pd.DataFrame(
    ENTRY_ROWS_19A4
)

print("\n" + "=" * 78)
print("E. STRATEGY-WISE ENTRY FAILURE")
print("=" * 78)

display(
    STRATEGY_ENTRY_19A4.round(4)
)


# ================================================================
# 13. STRATEGY AND DIRECTION INTERACTION
# ================================================================

INTERACTION_ROWS_19A4 = []

for (strategy, direction), group in (
    MASTER_19A4.groupby(
        ["Strategy", "Original_Direction"],
        observed=True
    )
):

    trades = group.loc[group["Executed"]]

    INTERACTION_ROWS_19A4.append({

        "Strategy": strategy,
        "Direction": direction,

        "Opportunities": len(group),
        "Executions": len(trades),

        "Favourable_First_Pct": pct_19A4(
            group["Favourable_First"].sum(),
            len(group)
        ),

        "Adverse_First_Pct": pct_19A4(
            group["Adverse_First"].sum(),
            len(group)
        ),

        "Win_Rate_Pct": pct_19A4(
            trades["Net_Winner"].sum(),
            len(trades)
        ),

        "Stop_Exits": int(
            group["Stopped"].sum()
        ),

        "Gross_Points": (
            trades["Gross_Points"].sum()
        ),

        "Cost_Points": (
            trades["Total_Cost_Points"].sum()
        ),

        "Net_Points": (
            trades["Net_Points"].sum()
        ),

        "Profit_Factor": pf_19A4(
            trades["Net_Points"]
        )

    })

STRATEGY_DIRECTION_INTERACTION_19A4 = (
    pd.DataFrame(INTERACTION_ROWS_19A4)
)

print("\n" + "=" * 78)
print("F. STRATEGY × BUY/SELL DIAGNOSIS")
print("=" * 78)

display(
    STRATEGY_DIRECTION_INTERACTION_19A4.round(4)
)


# ================================================================
# 14. FOUR-ARM STRATEGY COMPARISON
# ================================================================

STRATEGY_LOOKUP_19A4 = ORIGINAL_19A4[[
    "Signal_ID",
    "Strategy"
]].rename(columns={
    "Strategy": "Verified_Strategy"
})

for name, frame in {
    "Portfolio": PORTFOLIO_19A4,
    "Isolated": ISOLATED_19A4
}.items():

    require_19A4(
        frame,
        [
            "Signal_ID",
            "Arm",
            "Filled",
            "Outcome",
            "Net_Points",
            "Gross_Points",
            "Total_Cost_Points"
        ],
        name
    )

    check_19A4(
        f"{name}: 1292 rows",
        len(frame) == 1292
    )

    check_19A4(
        f"{name}: unique arm-signal pairs",
        not frame.duplicated(
            ["Arm", "Signal_ID"]
        ).any()
    )

    check_19A4(
        f"{name}: 323 signals per arm",
        frame.groupby("Arm").size().eq(323).all()
    )


PORTFOLIO_WORK_19A4 = PORTFOLIO_19A4.merge(
    STRATEGY_LOOKUP_19A4,
    on="Signal_ID",
    how="left",
    validate="many_to_one"
)

ISOLATED_WORK_19A4 = ISOLATED_19A4.merge(
    STRATEGY_LOOKUP_19A4,
    on="Signal_ID",
    how="left",
    validate="many_to_one"
)

for name, frame in {
    "Portfolio": PORTFOLIO_WORK_19A4,
    "Isolated": ISOLATED_WORK_19A4
}.items():

    check_19A4(
        f"{name}: all strategies recovered",
        frame["Verified_Strategy"].notna().all()
    )

    if "Strategy" in frame.columns:

        check_19A4(
            f"{name}: original strategy parity",
            frame["Strategy"].eq(
                frame["Verified_Strategy"]
            ).all()
        )


ARM_ROWS_19A4 = []

for (strategy, arm), group in (
    PORTFOLIO_WORK_19A4.groupby(
        ["Verified_Strategy", "Arm"],
        observed=True
    )
):

    isolated = ISOLATED_WORK_19A4.loc[
        ISOLATED_WORK_19A4["Verified_Strategy"].eq(
            strategy
        )
        & ISOLATED_WORK_19A4["Arm"].eq(arm)
    ]

    trades = group.loc[
        group["Filled"].astype(bool)
    ]

    ARM_ROWS_19A4.append({

        "Strategy": strategy,
        "Arm": arm,

        "Opportunities": len(group),
        "Executions": len(trades),

        "Winners": int(
            trades["Net_Points"].gt(0).sum()
        ),

        "Losers": int(
            trades["Net_Points"].lt(0).sum()
        ),

        "Stops": int(
            trades["Outcome"].eq("STOP").sum()
        ),

        "Blocked": int(
            group["Outcome"].eq("BLOCKED").sum()
        ),

        "Gross_Points": group["Gross_Points"].sum(),

        "Cost_Points": (
            group["Total_Cost_Points"].sum()
        ),

        "Portfolio_Net_Points": (
            group["Net_Points"].sum()
        ),

        "Isolated_Net_Points": (
            isolated["Net_Points"].sum()
        ),

        "Profit_Factor": pf_19A4(
            trades["Net_Points"]
        )

    })

STRATEGY_ARMS_19A4 = pd.DataFrame(
    ARM_ROWS_19A4
)

print("\n" + "=" * 78)
print("G. FOUR-ARM STRATEGY PERFORMANCE")
print("=" * 78)

display(
    STRATEGY_ARMS_19A4.round(4)
)

STRATEGY_ARM_PIVOT_19A4 = (
    STRATEGY_ARMS_19A4.pivot(
        index="Strategy",
        columns="Arm",
        values="Portfolio_Net_Points"
    )
)

print("\n--- PORTFOLIO NET POINTS ---")

display(
    STRATEGY_ARM_PIVOT_19A4.round(4)
)


# ================================================================
# 15. DIRECT DL CONTRIBUTION BY STRATEGY
# ================================================================

DL_ROWS_19A4 = []

for strategy in sorted(
    STRATEGY_ARMS_19A4["Strategy"].unique()
):

    group = STRATEGY_ARMS_19A4.loc[
        STRATEGY_ARMS_19A4["Strategy"].eq(strategy)
    ].set_index("Arm")

    statistical = group.loc["STATISTICAL_SETUP"]
    gru = group.loc["GRU_ASSISTED_SETUP"]
    original = group.loc["ORIGINAL_CONTROL"]
    final = group.loc["FINAL_ECONOMIC_SETUP"]

    DL_ROWS_19A4.append({

        "Strategy": strategy,

        "Original_Net": (
            original["Portfolio_Net_Points"]
        ),

        "Statistical_Net": (
            statistical["Portfolio_Net_Points"]
        ),

        "GRU_Net": gru["Portfolio_Net_Points"],

        "Final_Economic_Net": (
            final["Portfolio_Net_Points"]
        ),

        "GRU_Isolated_Contribution": (
            gru["Isolated_Net_Points"]
            - statistical["Isolated_Net_Points"]
        ),

        "GRU_Portfolio_Contribution": (
            gru["Portfolio_Net_Points"]
            - statistical["Portfolio_Net_Points"]
        ),

        "GRU_Execution_Change": (
            gru["Executions"]
            - statistical["Executions"]
        ),

        "GRU_Stop_Change": (
            gru["Stops"]
            - statistical["Stops"]
        ),

        "GRU_Net_Positive": bool(
            gru["Portfolio_Net_Points"] > 0
        )

    })

STRATEGY_DL_19A4 = pd.DataFrame(
    DL_ROWS_19A4
)

check_19A4(
    "GRU portfolio contribution reconciles",
    np.isclose(
        STRATEGY_DL_19A4[
            "GRU_Portfolio_Contribution"
        ].sum(),
        -705.450436,
        atol=1e-4,
        rtol=0
    )
)

check_19A4(
    "GRU isolated contribution reconciles",
    np.isclose(
        STRATEGY_DL_19A4[
            "GRU_Isolated_Contribution"
        ].sum(),
        3068.319884,
        atol=1e-4,
        rtol=0
    )
)

print("\n" + "=" * 78)
print("H. DIRECT DL CONTRIBUTION BY STRATEGY")
print("=" * 78)

display(
    STRATEGY_DL_19A4.round(4)
)


# ================================================================
# 16. CONSOLIDATED ROOT CAUSE EVIDENCE
# ================================================================

ROOT_CAUSE_ROWS_19A4 = []

for strategy, group in MASTER_19A4.groupby(
    "Strategy", observed=True
):

    losses = group.loc[group["Net_Loser"]]
    trades = group.loc[group["Executed"]]

    stops = STOP_DETAIL_19A4.loc[
        STOP_DETAIL_19A4["Strategy"].eq(strategy)
    ]

    missed = group.loc[group["Not_Filled"]]

    loss_count = len(losses)

    direction_warning = int(
        losses["Adverse_No_Recovery_Close"].sum()
    )

    later_recovery = int(
        losses["Adverse_Later_Recovery"].sum()
    )

    feasible_losses = int(
        losses["Profitable_Candidate_Exists"].sum()
    )

    gross = trades["Gross_Points"].sum()
    net = trades["Net_Points"].sum()

    ROOT_CAUSE_ROWS_19A4.append({

        "Strategy": strategy,

        "Opportunities": len(group),

        "Executions": len(trades),

        "Net_Losers": loss_count,

        "Direction_Weakness_Evidence_Pct": pct_19A4(
            direction_warning,
            loss_count
        ),

        "Later_Recovery_Loss_Pct": pct_19A4(
            later_recovery,
            loss_count
        ),

        "Stop_Target_Recovery_Pct": pct_19A4(
            stops["Reached_Original_Target"].sum(),
            len(stops)
        ),

        "Missed_Favourable_Entry_Pct": pct_19A4(
            missed["Favourable_First"].sum(),
            len(missed)
        ),

        "Profitable_Alternative_Loss_Pct": pct_19A4(
            feasible_losses,
            loss_count
        ),

        "Gross_Points": gross,

        "Cost_Points": (
            trades["Total_Cost_Points"].sum()
        ),

        "Net_Points": net,

        "Gross_Positive_Net_Negative": bool(
            gross > 0 and net < 0
        ),

        "Loss_Even_Without_Costs": bool(
            gross < 0
        ),

        "Causal_Attribution_Established": False,

        "Deployable_Profit_Established": False

    })

STRATEGY_ROOT_CAUSE_19A4 = pd.DataFrame(
    ROOT_CAUSE_ROWS_19A4
)

STRATEGY_ROOT_CAUSE_19A4 = (
    STRATEGY_ROOT_CAUSE_19A4.merge(
        STRATEGY_DL_19A4[[
            "Strategy",
            "GRU_Isolated_Contribution",
            "GRU_Portfolio_Contribution"
        ]],
        on="Strategy",
        how="left",
        validate="one_to_one"
    )
)

print("\n" + "=" * 78)
print("I. CONSOLIDATED STRATEGY ROOT CAUSE EVIDENCE")
print("=" * 78)

display(
    STRATEGY_ROOT_CAUSE_19A4.round(4)
)


# ================================================================
# 17. VALIDATION AND RECONCILIATION
# ================================================================

EXPECTED_STRATEGIES_19A4 = {
    "ORIGINAL_WICK",
    "CONTINUATION",
    "PULLBACK",
    "REVERSAL",
    "IMPULSE_PULLBACK"
}

check_19A4(
    "All five original strategies preserved",
    set(MASTER_19A4["Strategy"].unique())
    == EXPECTED_STRATEGIES_19A4
)

check_19A4(
    "Strategy opportunities reconcile",
    STRATEGY_EXECUTION_19A4[
        "Opportunities"
    ].sum() == 637
)

check_19A4(
    "Strategy executions reconcile",
    STRATEGY_EXECUTION_19A4[
        "Executions"
    ].sum() == 254
)

check_19A4(
    "Strategy losses reconcile",
    STRATEGY_LOSSES_19A4[
        "Loss_Trades"
    ].sum() == 91
)

check_19A4(
    "Strategy stops reconcile",
    STRATEGY_STOPS_19A4[
        "Stop_Exits"
    ].sum() == 87
)

check_19A4(
    "Strategy loss feasibility reconciles",
    STRATEGY_LOSSES_19A4[
        "Losses_With_Profitable_Alternative"
    ].sum() == 53
)

check_19A4(
    "Strategy net points reconcile",
    np.isclose(
        STRATEGY_EXECUTION_19A4[
            "Net_Points"
        ].sum(),
        MASTER_19A4["Net_Points"].sum(),
        atol=1e-6,
        rtol=0
    )
)

check_19A4(
    "Original gross minus costs equals net",
    np.allclose(
        MASTER_19A4["Gross_Points"]
        - MASTER_19A4["Total_Cost_Points"],
        MASTER_19A4["Net_Points"],
        atol=1e-6,
        rtol=1e-9
    )
)

print("\n--- FINAL SOURCE INTEGRITY ---")

for path, expected_hash in SOURCE_HASHES_19A4.items():

    check_19A4(
        f"{Path(path).name}: unchanged",
        sha_19A4(Path(path)) == expected_hash
    )


# ================================================================
# 18. SAVE AUDIT ARTIFACTS
# ================================================================

RUN_ID_19A4 = datetime.now(
    timezone.utc
).strftime("%Y%m%d_%H%M%S_%f")

RUN_DIR_19A4 = (
    ROOT_19A4
    / "04_Results"
    / "Strategy_Root_Cause_Diagnosis"
    / RUN_ID_19A4
)

RUN_DIR_19A4.mkdir(
    parents=True,
    exist_ok=False
)


def register_19A4(path):

    ARTIFACTS_19A4.append({

        "Path": str(
            path.relative_to(PROJECT_19A4)
        ),

        "SHA256": sha_19A4(path),

        "Size_Bytes": path.stat().st_size

    })


def save_csv_19A4(df, filename):

    path = RUN_DIR_19A4 / filename

    df.to_csv(path, index=False)

    register_19A4(path)


def save_joblib_19A4(obj, filename):

    path = RUN_DIR_19A4 / filename

    joblib.dump(obj, path, compress=3)

    register_19A4(path)


def save_json_19A4(obj, filename):

    path = RUN_DIR_19A4 / filename

    path.write_text(
        json.dumps(obj, indent=2, default=str),
        encoding="utf-8"
    )

    register_19A4(path)


save_joblib_19A4(
    MASTER_19A4,
    "V3_TRAIN_Strategy_Master_Evidence.joblib"
)

save_joblib_19A4(
    STOP_DETAIL_19A4,
    "V3_TRAIN_Strategy_Stop_Recovery.joblib"
)

for filename, df in {

    "Strategy_Direction_Evidence.csv":
        STRATEGY_DIRECTION_19A4,

    "Strategy_Execution_Economics.csv":
        STRATEGY_EXECUTION_19A4,

    "Strategy_Loss_Evidence.csv":
        STRATEGY_LOSSES_19A4,

    "Strategy_Stop_Recovery.csv":
        STRATEGY_STOPS_19A4,

    "Strategy_Entry_Failure.csv":
        STRATEGY_ENTRY_19A4,

    "Strategy_Direction_Interaction.csv":
        STRATEGY_DIRECTION_INTERACTION_19A4,

    "Strategy_Four_Arm_Comparison.csv":
        STRATEGY_ARMS_19A4,

    "Strategy_DL_Contribution.csv":
        STRATEGY_DL_19A4,

    "Strategy_Root_Cause_Evidence.csv":
        STRATEGY_ROOT_CAUSE_19A4,

    "Strategy_Cover_Overall_Reference.csv":
        COVER_19A4,

    "Strategy_Diagnosis_Validation.csv":
        pd.DataFrame(CHECKS_19A4)

}.items():

    save_csv_19A4(df, filename)


# ================================================================
# 19. RESEARCH CONTRACT
# ================================================================

CONTRACT_19A4 = {

    "Cell": "19A4",

    "Purpose": "Strategy-wise root cause diagnosis",

    "Partition": "TRAIN",

    "Original_Opportunities": 637,

    "Original_Executions": 254,

    "Four_Arm_Opportunities_Per_Arm": 323,

    "Original_Strategies": sorted(
        EXPECTED_STRATEGIES_19A4
    ),

    "Primary_Direction_Recovery": (
        PRIMARY_DESCRIPTION_19A4
    ),

    "Original_Models_Modified": False,

    "Original_Strategies_Modified": False,

    "Original_DL_Weights_Modified": False,

    "New_Model_Training": False,

    "Parameter_Changes": False,

    "Additional_NO_TRADE_Gate": False,

    "Protected_Partitions_Accessed": False,

    "Future_Evidence_Used_For_Diagnosis_Only": True,

    "Hindsight_Feasibility_Is_Deployable_Profit": False,

    "Direction_And_Execution_Causally_Separated": False,

    "Cover_Strategy_Attribution_Completed": False,

    "Funding_Verified": False,

    "Mark_Price_Execution_Verified": False,

    "Economic_Approval": False,

    "Production_Integration_Authorized": False

}

save_json_19A4(
    CONTRACT_19A4,
    "Strategy_Diagnosis_Research_Contract.json"
)


# ================================================================
# 20. FINAL EVIDENCE AND CHECKPOINT
# ================================================================

EVIDENCE_19A4 = {

    "Strategy_Diagnosis_Completed": True,

    "Strategies_Audited": 5,

    "Original_Opportunities": 637,

    "Original_Executions": 254,

    "Original_Net_Losers": 91,

    "Original_Stop_Exits": 87,

    "Original_Net_Points": float(
        MASTER_19A4["Net_Points"].sum()
    ),

    "Profitable_Alternative_Losses": 53,

    "Profitable_Alternative_Stops": 49,

    "Stop_Entry_Recoveries": 52,

    "Stop_Target_Recoveries": 42,

    "Gross_Positive_Strategies": (
        STRATEGY_EXECUTION_19A4.loc[
            STRATEGY_EXECUTION_19A4[
                "Gross_Positive"
            ],
            "Strategy"
        ].tolist()
    ),

    "Net_Positive_Original_Strategies": (
        STRATEGY_EXECUTION_19A4.loc[
            STRATEGY_EXECUTION_19A4[
                "Net_Positive"
            ],
            "Strategy"
        ].tolist()
    ),

    "GRU_Positive_Incremental_Strategies": (
        STRATEGY_DL_19A4.loc[
            STRATEGY_DL_19A4[
                "GRU_Portfolio_Contribution"
            ].gt(0),
            "Strategy"
        ].tolist()
    ),

    "GRU_Negative_Incremental_Strategies": (
        STRATEGY_DL_19A4.loc[
            STRATEGY_DL_19A4[
                "GRU_Portfolio_Contribution"
            ].lt(0),
            "Strategy"
        ].tolist()
    ),

    "Direction_And_Execution_Causally_Separated": False,

    "Final_Root_Cause_Verdict": "PENDING",

    "Final_Model_Selected": False,

    "Economic_Approval": False,

    "Production_Integration_Authorized": False,

    "Next_Cell": "19A5",

    "Next_Objective": (
        "Consolidate evidence and finalize "
        "the fundamental root cause verdict."
    )

}

save_json_19A4(
    EVIDENCE_19A4,
    "Strategy_Diagnosis_Evidence.json"
)

MANIFEST_19A4 = {

    "Cell19A4_Passed": True,

    "Strategy_Diagnosis_Completed": True,

    "Final_Root_Cause_Verdict": "PENDING",

    "Stage5_Completed": False,

    "Final_Model_Selected": False,

    "Economic_Approval": False,

    "Production_Integration_Authorized": False,

    "Run_Directory": str(
        RUN_DIR_19A4.relative_to(PROJECT_19A4)
    ),

    "Validation_Checks": len(CHECKS_19A4),

    "Validation_Passed": sum(
        item["Passed"]
        for item in CHECKS_19A4
    ),

    "Research_Contract": CONTRACT_19A4,

    "Evidence": EVIDENCE_19A4,

    "Artifacts": ARTIFACTS_19A4,

    "Source_Integrity_Verified": True

}

CHECKPOINT_19A4 = (
    CONFIG_19A4
    / "Cell19A4_Checkpoint_Manifest.json"
)

TEMP_CHECKPOINT_19A4 = (
    CHECKPOINT_19A4.with_suffix(".json.tmp")
)

TEMP_CHECKPOINT_19A4.write_text(
    json.dumps(
        MANIFEST_19A4,
        indent=2,
        default=str
    ),
    encoding="utf-8"
)

TEMP_CHECKPOINT_19A4.replace(
    CHECKPOINT_19A4
)

# ================================================================
# 21. FINAL REPORT
# ================================================================

print("\n" + "=" * 78)
print("CELL 19A.4 — FINAL RESULT")
print("=" * 78)

print("Technical execution: PASSED")

print(
    "Validation checks:",
    f"{sum(x['Passed'] for x in CHECKS_19A4)}"
    f"/{len(CHECKS_19A4)}"
)

print("\n--- STRATEGY DIAGNOSIS EVIDENCE ---")

for key, value in EVIDENCE_19A4.items():

    print(f"{key}: {value}")

print("\n--- ORIGINAL RESEARCH PRESERVATION ---")

print("Original ML models modified: NO")
print("Original strategies modified: NO")
print("Original DL weights modified: NO")
print("New model training: NO")
print("Parameter changes: NO")
print("Additional NO_TRADE gate: NO")
print("Protected partitions accessed: NO")

print("\nEconomic approval: NO")
print("Production approval: NO")

print(
    "Artifacts saved:",
    len(ARTIFACTS_19A4)
)

print(
    "Runtime seconds:",
    round(
        time.perf_counter() - START_19A4,
        2
    )
)

print("\nCheckpoint:")
print(CHECKPOINT_19A4)

print(
    "\nNEXT: Cell 19A.5 — "
    "Final Fundamental Root Cause Verdict"
)

print("=" * 78)