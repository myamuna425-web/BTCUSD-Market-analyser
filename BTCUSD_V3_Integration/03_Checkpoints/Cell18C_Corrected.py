# ================================================================
# CELL 18C — FINAL FOUR-ARM PORTFOLIO PROFITABILITY VALIDATION
# ================================================================
#
# Evaluation only.
#
# No model training.
# No parameter optimization.
# No candidate reselection.
# No original model modification.
# No additional NO_TRADE gate.
# No protected partition access.
#
# ================================================================

import json
import time
import hashlib

from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import joblib


START_18C = time.perf_counter()

print("=" * 78)
print("CELL 18C — FINAL FOUR-ARM PORTFOLIO VALIDATION")
print("=" * 78)


# ================================================================
# 1. CONFIGURATION
# ================================================================

ARMS_18C = [
    "ORIGINAL_CONTROL",
    "STATISTICAL_SETUP",
    "GRU_ASSISTED_SETUP",
    "FINAL_ECONOMIC_SETUP"
]

ORIGINAL_ARM_18C = "ORIGINAL_CONTROL"
STAT_ARM_18C = "STATISTICAL_SETUP"
GRU_ARM_18C = "GRU_ASSISTED_SETUP"
FINAL_ARM_18C = "FINAL_ECONOMIC_SETUP"

EXPECTED_SIGNALS_18C = 323

EPS_18C = 1e-8

CHECKS_18C = []
ARTIFACTS_18C = []

RUN_ID_18C = datetime.now(
    timezone.utc
).strftime("%Y%m%d_%H%M%S_%f")


# ================================================================
# 2. PROJECT RECOVERY
# ================================================================

PROJECT_ROOT_18C = next(
    (
        p for p in [
            Path.cwd(),
            *Path.cwd().parents
        ]
        if (
            p / "BTCUSD_V3_Integration"
        ).exists()
    ),
    None
)

if PROJECT_ROOT_18C is None:

    raise FileNotFoundError(
        "BTCUSD_V3_Integration not found."
    )

V3_ROOT_18C = (
    PROJECT_ROOT_18C
    / "BTCUSD_V3_Integration"
)

CONFIG_DIR_18C = (
    V3_ROOT_18C
    / "06_Configuration"
)

RESULT_DIR_18C = (
    V3_ROOT_18C
    / "04_Results"
    / "Final_Four_Arm_Portfolio_Validation"
    / RUN_ID_18C
)

RESULT_DIR_18C.mkdir(
    parents=True,
    exist_ok=False
)


def check_18C(name, condition):

    passed = bool(condition)

    CHECKS_18C.append({
        "Check": name,
        "Passed": passed
    })

    if not passed:

        raise AssertionError(
            f"[FAIL] {name}"
        )

    print(f"[PASS] {name}")


def sha256_18C(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):

            h.update(chunk)

    return h.hexdigest()


def manifest_18C(cell):

    path = (
        CONFIG_DIR_18C
        / f"Cell{cell}_Checkpoint_Manifest.json"
    )

    with open(
        path,
        "r",
        encoding="utf-8"
    ) as f:

        m = json.load(f)

    check_18C(
        f"Cell {cell} checkpoint",
        m.get(f"Cell{cell}_Passed") is True
    )

    return m


def artifact_path_18C(manifest, filename):

    matches = [
        a for a in manifest["Artifacts"]
        if Path(a["Path"]).name == filename
    ]

    if len(matches) != 1:

        raise RuntimeError(
            f"Expected one artifact: {filename}; "
            f"found {len(matches)}"
        )

    a = matches[0]

    path = Path(a["Path"])

    if not path.is_absolute():

        path = PROJECT_ROOT_18C / path

    check_18C(
        f"Integrity: {filename}",
        path.exists()
        and sha256_18C(path) == a["SHA256"]
    )

    return path


def load_18C(manifest, filename):

    return joblib.load(
        artifact_path_18C(
            manifest,
            filename
        )
    )


def require_18C(df, columns, name):

    missing = sorted(
        set(columns) - set(df.columns)
    )

    if missing:

        raise KeyError(
            f"{name}: missing columns {missing}"
        )

    check_18C(
        f"{name}: schema verified",
        True
    )


def close_18C(a, b):

    return np.allclose(
        np.asarray(a, dtype=float),
        np.asarray(b, dtype=float),
        atol=1e-6,
        rtol=1e-9,
        equal_nan=True
    )


# ================================================================
# 3. RECOVER FROZEN ARTIFACTS
# ================================================================

M16B_18C = manifest_18C("16B")
M16C_18C = manifest_18C("16C")
M17F2_18C = manifest_18C("17F2")
M17G_18C = manifest_18C("17G")
M18A_18C = manifest_18C("18A")
M18B_18C = manifest_18C("18B")


CANDIDATES_18C = load_18C(
    M16B_18C,
    "V3_TRAIN_Dynamic_Candidate_Library.joblib"
)

OUTCOMES_18C = load_18C(
    M16C_18C,
    "V3_TRAIN_Dynamic_Isolated_Outcomes.joblib"
)

PREVIOUS_SELECTIONS_18C = load_18C(
    M17F2_18C,
    "V3_TRAIN_Joint_Selected_Setups.joblib"
)

PREVIOUS_PORTFOLIO_18C = load_18C(
    M17G_18C,
    "V3_TRAIN_Joint_Portfolio.joblib"
)

PREVIOUS_ISOLATED_18C = load_18C(
    M17G_18C,
    "V3_TRAIN_Joint_Isolated_Results.joblib"
)

FINAL_SELECTIONS_18C = load_18C(
    M18B_18C,
    "V3_TRAIN_Final_Economic_Selected_Setups.joblib"
)

SELECTED_18C = load_18C(
    M18B_18C,
    "V3_TRAIN_Final_Four_Arm_Selected_Setups.joblib"
)

CONTRACT_PATH_18C = artifact_path_18C(
    M17G_18C,
    "Joint_Portfolio_Research_Contract.json"
)

with open(
    CONTRACT_PATH_18C,
    "r",
    encoding="utf-8"
) as f:

    PREVIOUS_CONTRACT_18C = json.load(f)


print("\n--- RECOVERED POPULATION ---")

print("Candidate library:", len(CANDIDATES_18C))
print("Isolated outcomes:", len(OUTCOMES_18C))
print("Previous portfolio:", len(PREVIOUS_PORTFOLIO_18C))
print("Final selections:", len(FINAL_SELECTIONS_18C))
print("Combined selections:", len(SELECTED_18C))


# ================================================================
# 4. SCHEMA AND PARTITION VALIDATION
# ================================================================

require_18C(
    SELECTED_18C,
    [
        "Arm",
        "Fold",
        "Signal_ID",
        "Candidate_ID",
        "Decision_Time",
        "Partition",
        "Strategy",
        "Original_Direction",
        "Original_Risk",
        "Candidate_Entry",
        "Candidate_Stop",
        "Candidate_Target",
        "Candidate_Risk_Points",
        "Candidate_Reward_Points",
        "Cover_Enabled",
        "Cover_Activation_Points",
        "Cover_Lock_Points",
        "Is_Exact_Original_Control"
    ],
    "Selected setups"
)

require_18C(
    OUTCOMES_18C,
    [
        "Candidate_ID",
        "Signal_ID",
        "Decision_Time",
        "Release_Time",
        "Partition",
        "Filled",
        "Outcome",
        "Original_Risk",
        "Gross_Points",
        "Total_Cost_Points",
        "Net_Points",
        "Gross_R",
        "Net_R"
    ],
    "Frozen execution outcomes"
)


# ============================================================
# VERIFIED SCHEMA COMPATIBILITY CORRECTION
# ============================================================

for _schema_name_18C in [
    "PREVIOUS_PORTFOLIO_18C",
    "PREVIOUS_ISOLATED_18C"
]:

    _schema_df_18C = globals()[_schema_name_18C].copy()

    assert "Research_Arm" in _schema_df_18C.columns

    if "Arm" in _schema_df_18C.columns:

        assert _schema_df_18C["Arm"].equals(
            _schema_df_18C["Research_Arm"]
        )

    else:

        _schema_df_18C["Arm"] = (
            _schema_df_18C["Research_Arm"]
        )

    assert len(_schema_df_18C) == 969

    assert _schema_df_18C["Arm"].value_counts().eq(
        323
    ).all()

    globals()[_schema_name_18C] = _schema_df_18C

    print(
        "[PASS] Arm schema normalized:",
        _schema_name_18C
    )

# ============================================================
# END SCHEMA CORRECTION
# ============================================================

require_18C(
    PREVIOUS_PORTFOLIO_18C,
    [
        "Arm",
        "Signal_ID",
        "Net_Points",
        "Net_R"
    ],
    "Previous portfolio"
)

for name, df in [
    ("Candidates", CANDIDATES_18C),
    ("Outcomes", OUTCOMES_18C),
    ("Previous selections", PREVIOUS_SELECTIONS_18C),
    ("Previous portfolio", PREVIOUS_PORTFOLIO_18C),
    ("Previous isolated", PREVIOUS_ISOLATED_18C),
    ("Final selections", FINAL_SELECTIONS_18C),
    ("Combined selections", SELECTED_18C)
]:

    check_18C(
        f"{name}: TRAIN only",
        df["Partition"].eq("TRAIN").all()
    )

check_18C(
    "Complete candidate population",
    len(CANDIDATES_18C) == 478375
)

check_18C(
    "Complete execution population",
    len(OUTCOMES_18C) == 478375
)

check_18C(
    "Unique candidate identities",
    CANDIDATES_18C["Candidate_ID"].is_unique
)

check_18C(
    "Unique execution identities",
    OUTCOMES_18C["Candidate_ID"].is_unique
)

check_18C(
    "Candidate outcome identity parity",
    set(CANDIDATES_18C["Candidate_ID"])
    == set(OUTCOMES_18C["Candidate_ID"])
)

check_18C(
    "Four-arm population",
    len(SELECTED_18C) == 1292
    and set(SELECTED_18C["Arm"]) == set(ARMS_18C)
)

check_18C(
    "Unique arm-signal identities",
    not SELECTED_18C.duplicated(
        ["Arm", "Signal_ID"]
    ).any()
)

check_18C(
    "323 opportunities per arm",
    SELECTED_18C.groupby("Arm")[
        "Signal_ID"
    ].nunique().eq(
        EXPECTED_SIGNALS_18C
    ).all()
)

REFERENCE_SIGNALS_18C = set(
    SELECTED_18C.loc[
        SELECTED_18C["Arm"].eq(
            ORIGINAL_ARM_18C
        ),
        "Signal_ID"
    ]
)

for arm in ARMS_18C:

    check_18C(
        f"{arm}: identical opportunities",
        set(
            SELECTED_18C.loc[
                SELECTED_18C["Arm"].eq(arm),
                "Signal_ID"
            ]
        ) == REFERENCE_SIGNALS_18C
    )


# ================================================================
# 5. VERIFY FROZEN CANDIDATE SELECTION
# ================================================================

PREVIOUS_KEYS_18C = (
    PREVIOUS_SELECTIONS_18C[
        ["Arm", "Signal_ID", "Candidate_ID"]
    ]
    .sort_values(["Arm", "Signal_ID"])
    .reset_index(drop=True)
)

COMBINED_PREVIOUS_KEYS_18C = (
    SELECTED_18C.loc[
        SELECTED_18C["Arm"].ne(
            FINAL_ARM_18C
        ),
        ["Arm", "Signal_ID", "Candidate_ID"]
    ]
    .sort_values(["Arm", "Signal_ID"])
    .reset_index(drop=True)
)

check_18C(
    "Previous three-arm selections unchanged",
    PREVIOUS_KEYS_18C.equals(
        COMBINED_PREVIOUS_KEYS_18C
    )
)

FINAL_KEYS_18C = (
    FINAL_SELECTIONS_18C[
        ["Signal_ID", "Candidate_ID"]
    ]
    .sort_values("Signal_ID")
    .reset_index(drop=True)
)

COMBINED_FINAL_KEYS_18C = (
    SELECTED_18C.loc[
        SELECTED_18C["Arm"].eq(
            FINAL_ARM_18C
        ),
        ["Signal_ID", "Candidate_ID"]
    ]
    .sort_values("Signal_ID")
    .reset_index(drop=True)
)

check_18C(
    "Cell 18B final selections unchanged",
    FINAL_KEYS_18C.equals(
        COMBINED_FINAL_KEYS_18C
    )
)

check_18C(
    "Original planned risk cap",
    (
        SELECTED_18C["Candidate_Risk_Points"]
        <= SELECTED_18C["Original_Risk"] + 1e-6
    ).all()
)

check_18C(
    "Positive candidate risk and reward",
    SELECTED_18C[
        "Candidate_Risk_Points"
    ].gt(0).all()
    and SELECTED_18C[
        "Candidate_Reward_Points"
    ].gt(0).all()
)

for column in [
    "Additional_NO_TRADE_Gate",
    "DL_Direction_Override",
    "Evaluation_Outcome_Used",
    "Trade_Authorized"
]:

    require_18C(
        SELECTED_18C,
        [column],
        "Selection safety"
    )

    check_18C(
        f"{column}: disabled",
        SELECTED_18C[column].notna().all()
        and not SELECTED_18C[
            column
        ].astype(bool).any()
    )


# ================================================================
# 6. VERIFY EXACT CANDIDATE GEOMETRY
# ================================================================

CANDIDATE_INDEX_18C = (
    CANDIDATES_18C.set_index("Candidate_ID")
)

check_18C(
    "All selected candidates exist",
    SELECTED_18C["Candidate_ID"].isin(
        CANDIDATE_INDEX_18C.index
    ).all()
)

GEOMETRY_REFERENCE_18C = (
    CANDIDATE_INDEX_18C.loc[
        SELECTED_18C["Candidate_ID"]
    ].reset_index(drop=True)
)

for column in [
    "Signal_ID",
    "Strategy",
    "Original_Direction"
]:

    check_18C(
        f"Frozen candidate {column}",
        np.array_equal(
            SELECTED_18C[column].to_numpy(),
            GEOMETRY_REFERENCE_18C[
                column
            ].to_numpy()
        )
    )

for column in [
    "Candidate_Entry",
    "Candidate_Stop",
    "Candidate_Target",
    "Candidate_Risk_Points",
    "Candidate_Reward_Points",
    "Original_Risk",
    "Cover_Activation_Points",
    "Cover_Lock_Points"
]:

    check_18C(
        f"Frozen geometry: {column}",
        close_18C(
            SELECTED_18C[column],
            GEOMETRY_REFERENCE_18C[column]
        )
    )

check_18C(
    "Frozen cover status",
    np.array_equal(
        SELECTED_18C[
            "Cover_Enabled"
        ].astype(bool).to_numpy(),
        GEOMETRY_REFERENCE_18C[
            "Cover_Enabled"
        ].astype(bool).to_numpy()
    )
)

# Check the original ML direction and strategy
# across all four arms.

ORIGINAL_REFERENCE_18C = (
    SELECTED_18C.loc[
        SELECTED_18C["Arm"].eq(
            ORIGINAL_ARM_18C
        ),
        [
            "Signal_ID",
            "Original_Direction",
            "Strategy",
            "Fold"
        ]
    ]
    .set_index("Signal_ID")
)

for column in [
    "Original_Direction",
    "Strategy",
    "Fold"
]:

    expected = SELECTED_18C[
        "Signal_ID"
    ].map(
        ORIGINAL_REFERENCE_18C[column]
    )

    check_18C(
        f"Original {column} preserved",
        SELECTED_18C[column].eq(expected).all()
    )


# ================================================================
# 7. RECOVER EXACT ISOLATED EXECUTION OUTCOMES
# ================================================================
# No candle-level simulation changes.
# No cost recalculation.
# No future outcomes used for candidate selection.
# ================================================================

OUTCOME_INDEX_18C = (
    OUTCOMES_18C.set_index("Candidate_ID")
)

EXECUTION_18C = OUTCOME_INDEX_18C.loc[
    SELECTED_18C["Candidate_ID"]
].reset_index()

check_18C(
    "Exact execution identity alignment",
    np.array_equal(
        SELECTED_18C[
            "Candidate_ID"
        ].to_numpy(),
        EXECUTION_18C[
            "Candidate_ID"
        ].to_numpy()
    )
)

check_18C(
    "Exact signal alignment",
    np.array_equal(
        SELECTED_18C[
            "Signal_ID"
        ].to_numpy(),
        EXECUTION_18C[
            "Signal_ID"
        ].to_numpy()
    )
)

SELECTED_18C = (
    SELECTED_18C.reset_index(drop=True)
)

ISOLATED_18C = SELECTED_18C.copy()

# Preserve all execution fields separately.
# This avoids accidentally overwriting setup geometry.

for column in EXECUTION_18C.columns:

    if column == "Candidate_ID":
        continue

    ISOLATED_18C[
        f"Isolated_{column}"
    ] = EXECUTION_18C[
        column
    ].to_numpy(copy=True)

ISOLATED_18C["Decision_Time"] = pd.to_datetime(
    ISOLATED_18C["Decision_Time"],
    utc=True
)

ISOLATED_18C["Isolated_Decision_Time"] = (
    pd.to_datetime(
        ISOLATED_18C[
            "Isolated_Decision_Time"
        ],
        utc=True
    )
)

ISOLATED_18C["Isolated_Release_Time"] = (
    pd.to_datetime(
        ISOLATED_18C[
            "Isolated_Release_Time"
        ],
        utc=True
    )
)

check_18C(
    "Execution decision timestamps match",
    ISOLATED_18C["Decision_Time"].eq(
        ISOLATED_18C[
            "Isolated_Decision_Time"
        ]
    ).all()
)

check_18C(
    "Valid execution release timestamps",
    ISOLATED_18C[
        "Isolated_Release_Time"
    ].notna().all()
)

ISOLATED_18C["Isolated_Occupied_Minutes"] = (
    ISOLATED_18C["Isolated_Release_Time"]
    - ISOLATED_18C["Decision_Time"]
).dt.total_seconds() / 60

check_18C(
    "48-bar execution horizon preserved",
    ISOLATED_18C[
        "Isolated_Occupied_Minutes"
    ].between(0, 720).all()
)

check_18C(
    "Frozen net cost accounting",
    close_18C(
        ISOLATED_18C["Isolated_Gross_Points"]
        - ISOLATED_18C[
            "Isolated_Total_Cost_Points"
        ],
        ISOLATED_18C["Isolated_Net_Points"]
    )
)

check_18C(
    "Original risk normalization",
    close_18C(
        ISOLATED_18C["Isolated_Net_Points"]
        / ISOLATED_18C["Original_Risk"],
        ISOLATED_18C["Isolated_Net_R"]
    )
)

check_18C(
    "Nonnegative execution costs",
    ISOLATED_18C[
        "Isolated_Total_Cost_Points"
    ].ge(-EPS_18C).all()
)

unfilled = ~ISOLATED_18C[
    "Isolated_Filled"
].astype(bool)

check_18C(
    "Unfilled candidates have zero net return",
    close_18C(
        ISOLATED_18C.loc[
            unfilled,
            "Isolated_Net_Points"
        ],
        0
    )
)

print("\n--- VERIFIED OUTCOME LABELS ---")

print(
    ISOLATED_18C[
        "Isolated_Outcome"
    ].value_counts().to_string()
)


# ================================================================
# 8. PORTFOLIO OCCUPANCY REPLAY
# ================================================================
# One active pending order or open position.
#
# A blocked signal:
# - does not execute;
# - does not incur costs;
# - does not extend occupancy.
#
# Equality at release time is allowed.
#
# Both fold-reset and continuous replay are calculated
# to verify the previous execution convention.
# ================================================================

def replay_portfolio_18C(
    isolated,
    reset_each_fold=False
):

    records = []

    for arm in ARMS_18C:

        group = isolated.loc[
            isolated["Arm"].eq(arm)
        ].sort_values(
            ["Decision_Time", "Signal_ID"],
            kind="stable"
        )

        busy_until = None
        blocking_signal = None
        blocking_fold = None
        previous_fold = None

        for row in group.to_dict("records"):

            fold = int(row["Fold"])
            decision = row["Decision_Time"]

            if (
                reset_each_fold
                and previous_fold is not None
                and fold != previous_fold
            ):

                busy_until = None
                blocking_signal = None
                blocking_fold = None

            previous_fold = fold

            blocked = (
                busy_until is not None
                and decision < busy_until
            )

            record = row.copy()

            record["Portfolio_Blocked"] = bool(
                blocked
            )

            record["Blocking_Signal_ID"] = (
                blocking_signal
                if blocked
                else None
            )

            record["Cross_Fold_Block"] = bool(
                blocked
                and blocking_fold != fold
            )

            if blocked:

                record["Filled"] = False
                record["Outcome"] = "BLOCKED"

                record["Release_Time"] = decision

                record["Occupied_Minutes"] = 0.0

                for column in [
                    "Gross_Points",
                    "Total_Cost_Points",
                    "Net_Points",
                    "Gross_R",
                    "Net_R"
                ]:

                    record[column] = 0.0

            else:

                record["Filled"] = bool(
                    row["Isolated_Filled"]
                )

                record["Outcome"] = (
                    row["Isolated_Outcome"]
                )

                record["Release_Time"] = (
                    row["Isolated_Release_Time"]
                )

                record["Occupied_Minutes"] = (
                    row["Isolated_Occupied_Minutes"]
                )

                for column in [
                    "Gross_Points",
                    "Total_Cost_Points",
                    "Net_Points",
                    "Gross_R",
                    "Net_R"
                ]:

                    record[column] = float(
                        row[f"Isolated_{column}"]
                    )

                busy_until = (
                    row["Isolated_Release_Time"]
                )

                blocking_signal = row["Signal_ID"]
                blocking_fold = fold

            # Recover optional cost components
            # without assuming their availability.

            for column in [
                "Fee_Points",
                "GST_Points",
                "Slippage_Points"
            ]:

                source = f"Isolated_{column}"

                if source in row:

                    record[column] = (
                        0.0 if blocked
                        else float(row[source])
                    )

            records.append(record)

    result = pd.DataFrame(records)

    return result.sort_values(
        ["Arm", "Decision_Time", "Signal_ID"]
    ).reset_index(drop=True)


CONTINUOUS_18C = replay_portfolio_18C(
    ISOLATED_18C,
    reset_each_fold=False
)

RESET_18C = replay_portfolio_18C(
    ISOLATED_18C,
    reset_each_fold=True
)


# ================================================================
# 9. REPRODUCE PREVIOUS THREE-ARM RESULTS
# ================================================================
# Do not silently change the execution convention.
# Compare every signal, not only aggregate profit.
# ================================================================

def previous_parity_18C(replayed):

    keys = ["Arm", "Signal_ID"]

    previous = PREVIOUS_PORTFOLIO_18C.copy()

    current = replayed.loc[
        replayed["Arm"].ne(FINAL_ARM_18C)
    ].copy()

    merged = previous.merge(
        current,
        on=keys,
        suffixes=("_Previous", "_Current"),
        validate="one_to_one"
    )

    if len(merged) != 969:
        return False

    for column in [
        "Net_Points",
        "Net_R"
    ]:

        if not close_18C(
            merged[f"{column}_Previous"],
            merged[f"{column}_Current"]
        ):

            return False

    if "Filled" in previous.columns:

        if not np.array_equal(
            merged[
                "Filled_Previous"
            ].astype(bool).to_numpy(),
            merged[
                "Filled_Current"
            ].astype(bool).to_numpy()
        ):

            return False

    return True


CONTINUOUS_MATCH_18C = previous_parity_18C(
    CONTINUOUS_18C
)

RESET_MATCH_18C = previous_parity_18C(
    RESET_18C
)

print("\n--- PREVIOUS PORTFOLIO PARITY ---")

print(
    "Continuous replay match:",
    CONTINUOUS_MATCH_18C
)

print(
    "Fold-reset replay match:",
    RESET_MATCH_18C
)

check_18C(
    "Previous portfolio reproduced",
    CONTINUOUS_MATCH_18C
    or RESET_MATCH_18C
)

# Preserve the verified historical convention.
# When both match, continuous is preferred because
# it does not artificially release active positions.

if CONTINUOUS_MATCH_18C:

    PORTFOLIO_18C = CONTINUOUS_18C.copy()

    REPLAY_MODE_18C = "CONTINUOUS"

else:

    PORTFOLIO_18C = RESET_18C.copy()

    REPLAY_MODE_18C = "FOLD_RESET"

print(
    "Primary execution convention:",
    REPLAY_MODE_18C
)

check_18C(
    "Complete replay population",
    len(PORTFOLIO_18C) == 1292
)

check_18C(
    "Unique replay identities",
    not PORTFOLIO_18C.duplicated(
        ["Arm", "Signal_ID"]
    ).any()
)

blocked = PORTFOLIO_18C[
    "Portfolio_Blocked"
].astype(bool)

check_18C(
    "Blocked opportunities never execute",
    not PORTFOLIO_18C.loc[
        blocked,
        "Filled"
    ].astype(bool).any()
)

check_18C(
    "Blocked opportunities incur zero costs",
    close_18C(
        PORTFOLIO_18C.loc[
            blocked,
            "Total_Cost_Points"
        ],
        0
    )
)

check_18C(
    "Blocked opportunities earn zero return",
    close_18C(
        PORTFOLIO_18C.loc[
            blocked,
            "Net_Points"
        ],
        0
    )
)

check_18C(
    "Final portfolio cost accounting",
    close_18C(
        PORTFOLIO_18C["Gross_Points"]
        - PORTFOLIO_18C["Total_Cost_Points"],
        PORTFOLIO_18C["Net_Points"]
    )
)


# ================================================================
# 10. CORRECT OUTCOME CLASSIFICATION
# ================================================================
# Cell 18A identified the correct protected exit
# label as PROTECTED_EXIT.
# ================================================================

PORTFOLIO_18C["Outcome_Normalized"] = (
    PORTFOLIO_18C["Outcome"]
    .astype(str)
    .str.upper()
    .str.strip()
)

PORTFOLIO_18C["Is_Stop"] = (
    PORTFOLIO_18C["Filled"].astype(bool)
    & PORTFOLIO_18C[
        "Outcome_Normalized"
    ].isin([
        "STOP",
        "ORIGINAL_STOP",
        "STOP_LOSS"
    ])
)

PORTFOLIO_18C["Is_Target"] = (
    PORTFOLIO_18C["Filled"].astype(bool)
    & PORTFOLIO_18C[
        "Outcome_Normalized"
    ].isin([
        "TARGET",
        "TARGET_REACHED"
    ])
)

PORTFOLIO_18C["Is_Protected_Exit"] = (
    PORTFOLIO_18C["Filled"].astype(bool)
    & PORTFOLIO_18C[
        "Outcome_Normalized"
    ].isin([
        "PROTECTED_EXIT",
        "PROTECTED_STOP"
    ])
)

PORTFOLIO_18C["Is_Timeout"] = (
    PORTFOLIO_18C["Filled"].astype(bool)
    & PORTFOLIO_18C[
        "Outcome_Normalized"
    ].isin([
        "TIMEOUT",
        "TIME_EXIT"
    ])
)

PORTFOLIO_18C["Is_Winner"] = (
    PORTFOLIO_18C["Filled"].astype(bool)
    & PORTFOLIO_18C["Net_Points"].gt(EPS_18C)
)

PORTFOLIO_18C["Is_Loser"] = (
    PORTFOLIO_18C["Filled"].astype(bool)
    & PORTFOLIO_18C["Net_Points"].lt(-EPS_18C)
)

PORTFOLIO_18C["Is_Breakeven"] = (
    PORTFOLIO_18C["Filled"].astype(bool)
    & PORTFOLIO_18C["Net_Points"].abs().le(EPS_18C)
)

known_exit_count = (
    PORTFOLIO_18C["Is_Stop"].astype(int)
    + PORTFOLIO_18C["Is_Target"].astype(int)
    + PORTFOLIO_18C[
        "Is_Protected_Exit"
    ].astype(int)
    + PORTFOLIO_18C["Is_Timeout"].astype(int)
)

check_18C(
    "Executed exit classifications complete",
    known_exit_count.eq(
        PORTFOLIO_18C[
            "Filled"
        ].astype(int)
    ).all()
)

check_18C(
    "Winner and loser accounting complete",
    (
        PORTFOLIO_18C["Is_Winner"].astype(int)
        + PORTFOLIO_18C["Is_Loser"].astype(int)
        + PORTFOLIO_18C["Is_Breakeven"].astype(int)
    ).eq(
        PORTFOLIO_18C[
            "Filled"
        ].astype(int)
    ).all()
)


# ================================================================
# 11. ECONOMIC METRICS
# ================================================================

def profit_factor_18C(values):

    values = np.asarray(
        values,
        dtype=float
    )

    gains = values[
        values > 0
    ].sum()

    losses = -values[
        values < 0
    ].sum()

    if losses > EPS_18C:

        return float(gains / losses)

    if gains > EPS_18C:

        return np.inf

    return np.nan


def drawdown_18C(values):

    values = np.asarray(
        values,
        dtype=float
    )

    equity = np.concatenate([
        [0.0],
        np.cumsum(values)
    ])

    peak = np.maximum.accumulate(
        equity
    )

    return float(
        np.max(peak - equity)
    )


def safe_divide_18C(a, b):

    return float(a / b) if b else np.nan


def summarize_18C(group):

    group = group.sort_values(
        ["Decision_Time", "Signal_ID"]
    )

    filled = group["Filled"].astype(bool)

    trades = group.loc[filled]

    n = len(group)
    executions = len(trades)

    net = float(
        group["Net_Points"].sum()
    )

    gross = float(
        group["Gross_Points"].sum()
    )

    costs = float(
        group["Total_Cost_Points"].sum()
    )

    isolated_fills = int(
        group["Isolated_Filled"]
        .astype(bool).sum()
    )

    blocked_fills = (
        group["Portfolio_Blocked"].astype(bool)
        & group["Isolated_Filled"].astype(bool)
    )

    return {

        "Opportunities": n,

        "Executions": executions,

        "Blocked": int(
            group["Portfolio_Blocked"].sum()
        ),

        "Unfilled_Not_Blocked": int(
            (
                ~filled
                & ~group[
                    "Portfolio_Blocked"
                ].astype(bool)
            ).sum()
        ),

        "Isolated_Executions": isolated_fills,

        "Blocked_Potential_Executions":
            int(blocked_fills.sum()),

        "Blocked_Potential_Winners": int(
            (
                blocked_fills
                & group[
                    "Isolated_Net_Points"
                ].gt(EPS_18C)
            ).sum()
        ),

        "Execution_Rate_Pct":
            100 * safe_divide_18C(
                executions, n
            ),

        "Winners": int(
            group["Is_Winner"].sum()
        ),

        "Losers": int(
            group["Is_Loser"].sum()
        ),

        "Breakeven": int(
            group["Is_Breakeven"].sum()
        ),

        "Win_Rate_Pct":
            100 * safe_divide_18C(
                group["Is_Winner"].sum(),
                executions
            ),

        "Stops": int(
            group["Is_Stop"].sum()
        ),

        "Targets": int(
            group["Is_Target"].sum()
        ),

        "Protected_Exits": int(
            group["Is_Protected_Exit"].sum()
        ),

        "Timeouts": int(
            group["Is_Timeout"].sum()
        ),

        "Gross_Points": gross,

        "Total_Cost_Points": costs,

        "Net_Points": net,

        "Net_R": float(
            group["Net_R"].sum()
        ),

        "Profit_Factor_Points":
            profit_factor_18C(
                trades["Net_Points"]
            ),

        "Profit_Factor_R":
            profit_factor_18C(
                trades["Net_R"]
            ),

        "Mean_Net_Per_Trade":
            safe_divide_18C(
                net, executions
            ),

        "Mean_Net_Per_Opportunity":
            safe_divide_18C(net, n),

        "Mean_Cost_Per_Trade":
            safe_divide_18C(
                costs, executions
            ),

        "Max_Drawdown_Points":
            drawdown_18C(
                group["Net_Points"]
            ),

        "Max_Drawdown_R":
            drawdown_18C(
                group["Net_R"]
            ),

        "Net_300_Plus": int(
            (
                filled
                & group["Net_Points"].ge(300)
            ).sum()
        ),

        "Mean_Occupied_Minutes": float(
            group.loc[
                ~group[
                    "Portfolio_Blocked"
                ].astype(bool),
                "Occupied_Minutes"
            ].mean()
        ),

        "Isolated_Net_Points": float(
            group[
                "Isolated_Net_Points"
            ].sum()
        ),

        "Blocked_Isolated_Net_Points": float(
            group.loc[
                group[
                    "Portfolio_Blocked"
                ].astype(bool),
                "Isolated_Net_Points"
            ].sum()
        )
    }


# ================================================================
# 12. OVERALL FOUR-ARM COMPARISON
# ================================================================

OVERALL_RECORDS_18C = []

for arm in ARMS_18C:

    group = PORTFOLIO_18C.loc[
        PORTFOLIO_18C["Arm"].eq(arm)
    ]

    OVERALL_RECORDS_18C.append({
        "Arm": arm,
        **summarize_18C(group)
    })

OVERALL_18C = pd.DataFrame(
    OVERALL_RECORDS_18C
)

BASELINE_18C = OVERALL_18C.loc[
    OVERALL_18C["Arm"].eq(
        ORIGINAL_ARM_18C
    )
].iloc[0]

OVERALL_18C["Execution_Count_Retention_Pct"] = (
    100
    * OVERALL_18C["Executions"]
    / BASELINE_18C["Executions"]
)

OVERALL_18C["Net_Improvement_Vs_Original"] = (
    OVERALL_18C["Net_Points"]
    - BASELINE_18C["Net_Points"]
)

check_18C(
    "Opportunity accounting complete",
    (
        OVERALL_18C["Executions"]
        + OVERALL_18C["Blocked"]
        + OVERALL_18C["Unfilled_Not_Blocked"]
    ).eq(
        OVERALL_18C["Opportunities"]
    ).all()
)

print("\n" + "=" * 78)
print("A. FINAL FOUR-ARM ECONOMIC COMPARISON")
print("=" * 78)

print(
    OVERALL_18C[
        [
            "Arm",
            "Opportunities",
            "Executions",
            "Blocked",
            "Winners",
            "Losers",
            "Win_Rate_Pct",
            "Gross_Points",
            "Total_Cost_Points",
            "Net_Points",
            "Net_R",
            "Profit_Factor_Points",
            "Max_Drawdown_Points"
        ]
    ].round(4).to_string(index=False)
)

print("\n--- EXECUTION RETENTION ---")

print(
    OVERALL_18C[
        [
            "Arm",
            "Isolated_Executions",
            "Executions",
            "Execution_Rate_Pct",
            "Execution_Count_Retention_Pct",
            "Blocked_Potential_Executions",
            "Blocked_Potential_Winners",
            "Unfilled_Not_Blocked",
            "Net_300_Plus"
        ]
    ].round(4).to_string(index=False)
)


# ================================================================
# 13. FOLD-WISE PERFORMANCE
# ================================================================
# The portfolio is replayed first.
# Fold metrics are calculated afterwards.
# No independent replay reset for reporting.
# ================================================================

FOLD_RECORDS_18C = []

for (arm, fold), group in (
    PORTFOLIO_18C.groupby(
        ["Arm", "Fold"],
        sort=True
    )
):

    FOLD_RECORDS_18C.append({
        "Arm": arm,
        "Fold": int(fold),
        **summarize_18C(group)
    })

FOLD_SUMMARY_18C = pd.DataFrame(
    FOLD_RECORDS_18C
)

print("\n" + "=" * 78)
print("B. FOLD-WISE PERFORMANCE")
print("=" * 78)

print(
    FOLD_SUMMARY_18C[
        [
            "Arm",
            "Fold",
            "Opportunities",
            "Executions",
            "Stops",
            "Targets",
            "Protected_Exits",
            "Net_Points",
            "Net_R",
            "Profit_Factor_Points"
        ]
    ].round(4).to_string(index=False)
)


# ================================================================
# 14. STRATEGY-WISE PERFORMANCE
# ================================================================

STRATEGY_RECORDS_18C = []

for (arm, strategy), group in (
    PORTFOLIO_18C.groupby(
        ["Arm", "Strategy"],
        sort=True
    )
):

    STRATEGY_RECORDS_18C.append({
        "Arm": arm,
        "Strategy": strategy,
        **summarize_18C(group)
    })

STRATEGY_SUMMARY_18C = pd.DataFrame(
    STRATEGY_RECORDS_18C
)

print("\n" + "=" * 78)
print("C. STRATEGY-WISE PERFORMANCE")
print("=" * 78)

print(
    STRATEGY_SUMMARY_18C[
        [
            "Arm",
            "Strategy",
            "Opportunities",
            "Executions",
            "Stops",
            "Targets",
            "Gross_Points",
            "Total_Cost_Points",
            "Net_Points",
            "Profit_Factor_Points"
        ]
    ].round(4).to_string(index=False)
)

STRATEGY_COMPARISON_18C = (
    STRATEGY_SUMMARY_18C.pivot(
        index="Strategy",
        columns="Arm",
        values="Net_Points"
    )
    .reindex(columns=ARMS_18C)
    .reset_index()
)

STRATEGY_COMPARISON_18C[
    "Final_Improvement_Vs_Original"
] = (
    STRATEGY_COMPARISON_18C[FINAL_ARM_18C]
    - STRATEGY_COMPARISON_18C[ORIGINAL_ARM_18C]
)

print("\n--- STRATEGY NET POINT COMPARISON ---")

print(
    STRATEGY_COMPARISON_18C
    .round(4)
    .to_string(index=False)
)


# ================================================================
# 15. PAIRED EXECUTION EVIDENCE
# ================================================================
# Compare the exact same Signal_ID.
#
# Retained executions are different from
# execution count retention.
#
# Stop correction requires:
# original STOP + optimized execution + positive net.
#
# Avoided stops are reported separately.
# ================================================================

PAIR_COLUMNS_18C = [
    "Signal_ID",
    "Candidate_ID",
    "Fold",
    "Strategy",
    "Filled",
    "Portfolio_Blocked",
    "Outcome",
    "Is_Stop",
    "Is_Winner",
    "Is_Loser",
    "Isolated_Filled",
    "Isolated_Net_Points",
    "Net_Points",
    "Net_R"
]

ORIGINAL_PAIR_18C = PORTFOLIO_18C.loc[
    PORTFOLIO_18C["Arm"].eq(
        ORIGINAL_ARM_18C
    ),
    PAIR_COLUMNS_18C
].copy()

PAIR_FRAMES_18C = []
PAIR_SUMMARY_RECORDS_18C = []

for arm in ARMS_18C[1:]:

    optimized = PORTFOLIO_18C.loc[
        PORTFOLIO_18C["Arm"].eq(arm),
        PAIR_COLUMNS_18C
    ].copy()

    pair = ORIGINAL_PAIR_18C.merge(
        optimized,
        on="Signal_ID",
        suffixes=("_Original", "_Optimized"),
        validate="one_to_one"
    )

    pair["Arm"] = arm

    original_fill = pair[
        "Filled_Original"
    ].astype(bool)

    optimized_fill = pair[
        "Filled_Optimized"
    ].astype(bool)

    original_win = pair[
        "Is_Winner_Original"
    ].astype(bool)

    optimized_win = pair[
        "Is_Winner_Optimized"
    ].astype(bool)

    original_stop = pair[
        "Is_Stop_Original"
    ].astype(bool)

    optimized_block = pair[
        "Portfolio_Blocked_Optimized"
    ].astype(bool)

    pair["Retained_Execution"] = (
        original_fill & optimized_fill
    )

    pair["Lost_Execution"] = (
        original_fill & ~optimized_fill
    )

    pair["New_Execution"] = (
        ~original_fill & optimized_fill
    )

    pair["Retained_Original_Winner"] = (
        original_win & optimized_win
    )

    pair["Lost_Original_Winner"] = (
        original_win & ~optimized_win
    )

    pair["Stop_Corrected_To_Winner"] = (
        original_stop
        & optimized_fill
        & optimized_win
    )

    pair["Stop_Avoided_By_Blocking"] = (
        original_stop
        & ~optimized_fill
        & optimized_block
    )

    pair["Stop_Avoided_By_No_Fill"] = (
        original_stop
        & ~optimized_fill
        & ~optimized_block
    )

    pair["Stop_Still_Nonpositive"] = (
        original_stop
        & optimized_fill
        & ~optimized_win
    )

    pair["Net_Change_Points"] = (
        pair["Net_Points_Optimized"]
        - pair["Net_Points_Original"]
    )

    pair["Net_Change_R"] = (
        pair["Net_R_Optimized"]
        - pair["Net_R_Original"]
    )

    pair["Candidate_Changed"] = (
        pair["Candidate_ID_Original"]
        .ne(pair["Candidate_ID_Optimized"])
    )

    pair["Lost_Winner_Reason"] = np.select(
        [
            pair["Lost_Original_Winner"]
            & optimized_block,

            pair["Lost_Original_Winner"]
            & ~optimized_fill,

            pair["Lost_Original_Winner"]
            & pair[
                "Is_Stop_Optimized"
            ].astype(bool),

            pair["Lost_Original_Winner"]
            & optimized_fill
        ],
        [
            "BLOCKED",
            "NOT_FILLED",
            "STOPPED",
            "OTHER_NONPOSITIVE_EXIT"
        ],
        default="NOT_APPLICABLE"
    )

    check_18C(
        f"{arm}: paired opportunity coverage",
        len(pair) == 323
    )

    check_18C(
        f"{arm}: original execution accounting",
        int(
            pair["Retained_Execution"].sum()
            + pair["Lost_Execution"].sum()
        ) == int(original_fill.sum())
    )

    check_18C(
        f"{arm}: optimized execution accounting",
        int(
            pair["Retained_Execution"].sum()
            + pair["New_Execution"].sum()
        ) == int(optimized_fill.sum())
    )

    check_18C(
        f"{arm}: original winner accounting",
        int(
            pair[
                "Retained_Original_Winner"
            ].sum()
            + pair[
                "Lost_Original_Winner"
            ].sum()
        ) == int(original_win.sum())
    )

    check_18C(
        f"{arm}: original stop accounting",
        int(
            pair[
                "Stop_Corrected_To_Winner"
            ].sum()
            + pair[
                "Stop_Avoided_By_Blocking"
            ].sum()
            + pair[
                "Stop_Avoided_By_No_Fill"
            ].sum()
            + pair[
                "Stop_Still_Nonpositive"
            ].sum()
        ) == int(original_stop.sum())
    )

    retained = pair["Retained_Execution"]
    lost = pair["Lost_Execution"]
    new = pair["New_Execution"]

    retained_delta = float(
        pair.loc[
            retained,
            "Net_Change_Points"
        ].sum()
    )

    lost_delta = float(
        pair.loc[
            lost,
            "Net_Change_Points"
        ].sum()
    )

    new_delta = float(
        pair.loc[
            new,
            "Net_Change_Points"
        ].sum()
    )

    total_delta = float(
        pair["Net_Change_Points"].sum()
    )

    check_18C(
        f"{arm}: improvement decomposition",
        close_18C(
            retained_delta
            + lost_delta
            + new_delta,
            total_delta
        )
    )

    PAIR_SUMMARY_RECORDS_18C.append({

        "Arm": arm,

        "Original_Executions":
            int(original_fill.sum()),

        "Optimized_Executions":
            int(optimized_fill.sum()),

        "Retained_Executions":
            int(retained.sum()),

        "Lost_Executions":
            int(lost.sum()),

        "New_Executions":
            int(new.sum()),

        "Exact_Execution_Retention_Pct":
            100 * safe_divide_18C(
                retained.sum(),
                original_fill.sum()
            ),

        "Original_Winners":
            int(original_win.sum()),

        "Retained_Original_Winners":
            int(
                pair[
                    "Retained_Original_Winner"
                ].sum()
            ),

        "Lost_Original_Winners":
            int(
                pair[
                    "Lost_Original_Winner"
                ].sum()
            ),

        "Winner_Retention_Pct":
            100 * safe_divide_18C(
                pair[
                    "Retained_Original_Winner"
                ].sum(),
                original_win.sum()
            ),

        "Original_Stops":
            int(original_stop.sum()),

        "Stops_Corrected_To_Winners":
            int(
                pair[
                    "Stop_Corrected_To_Winner"
                ].sum()
            ),

        "Stops_Avoided_By_Blocking":
            int(
                pair[
                    "Stop_Avoided_By_Blocking"
                ].sum()
            ),

        "Stops_Avoided_By_No_Fill":
            int(
                pair[
                    "Stop_Avoided_By_No_Fill"
                ].sum()
            ),

        "Stops_Still_Nonpositive":
            int(
                pair[
                    "Stop_Still_Nonpositive"
                ].sum()
            ),

        "Retained_Trade_Net_Improvement":
            retained_delta,

        "Lost_Trade_Net_Contribution":
            lost_delta,

        "New_Trade_Net_Contribution":
            new_delta,

        "Total_Net_Improvement":
            total_delta
    })

    PAIR_FRAMES_18C.append(pair)


PAIRED_18C = pd.concat(
    PAIR_FRAMES_18C,
    ignore_index=True
)

PAIR_SUMMARY_18C = pd.DataFrame(
    PAIR_SUMMARY_RECORDS_18C
)

check_18C(
    "Complete paired evidence",
    len(PAIRED_18C) == 969
)

print("\n" + "=" * 78)
print("D. EXECUTION AND WINNER PRESERVATION")
print("=" * 78)

print(
    PAIR_SUMMARY_18C[
        [
            "Arm",
            "Original_Executions",
            "Optimized_Executions",
            "Retained_Executions",
            "Lost_Executions",
            "New_Executions",
            "Exact_Execution_Retention_Pct",
            "Original_Winners",
            "Retained_Original_Winners",
            "Lost_Original_Winners",
            "Winner_Retention_Pct"
        ]
    ].round(4).to_string(index=False)
)

print("\n--- ORIGINAL STOP CORRECTION ---")

print(
    PAIR_SUMMARY_18C[
        [
            "Arm",
            "Original_Stops",
            "Stops_Corrected_To_Winners",
            "Stops_Avoided_By_Blocking",
            "Stops_Avoided_By_No_Fill",
            "Stops_Still_Nonpositive"
        ]
    ].to_string(index=False)
)

print("\n--- SOURCE OF ECONOMIC IMPROVEMENT ---")

print(
    PAIR_SUMMARY_18C[
        [
            "Arm",
            "Retained_Trade_Net_Improvement",
            "Lost_Trade_Net_Contribution",
            "New_Trade_Net_Contribution",
            "Total_Net_Improvement"
        ]
    ].round(4).to_string(index=False)
)


# ================================================================
# 16. LOST ORIGINAL WINNER DIAGNOSIS
# ================================================================

LOST_WINNERS_18C = PAIRED_18C.loc[
    PAIRED_18C[
        "Lost_Original_Winner"
    ].astype(bool)
].copy()

LOST_WINNER_SUMMARY_18C = (
    LOST_WINNERS_18C.groupby(
        ["Arm", "Lost_Winner_Reason"]
    )
    .agg(
        Lost_Winners=("Signal_ID", "size"),

        Original_Net_Points=(
            "Net_Points_Original", "sum"
        ),

        Optimized_Net_Points=(
            "Net_Points_Optimized", "sum"
        ),

        Net_Change_Points=(
            "Net_Change_Points", "sum"
        )
    )
    .reset_index()
)

print("\n--- LOST ORIGINAL WINNER REASONS ---")

print(
    LOST_WINNER_SUMMARY_18C
    .round(4)
    .to_string(index=False)
)


# ================================================================
# 17. COVER EFFECTIVENESS
# ================================================================
# Report actual activation and protected exits.
#
# Direct cover benefit requires a matching
# unmanaged candidate with identical geometry.
#
# Missing counterfactuals are reported, not guessed.
# ================================================================

COVER_KEYS_18C = [
    "Signal_ID",
    "Candidate_Entry",
    "Candidate_Stop",
    "Candidate_Target",
    "Replay_Validity_Bars"
]

require_18C(
    CANDIDATES_18C,
    COVER_KEYS_18C + ["Cover_Enabled"],
    "Cover counterfactual library"
)

UNMANAGED_18C = CANDIDATES_18C.loc[
    ~CANDIDATES_18C[
        "Cover_Enabled"
    ].astype(bool),
    COVER_KEYS_18C + ["Candidate_ID"]
].copy()

UNMANAGED_18C = UNMANAGED_18C.merge(
    OUTCOMES_18C[
        [
            "Candidate_ID",
            "Filled",
            "Outcome",
            "Net_Points"
        ]
    ],
    on="Candidate_ID",
    validate="one_to_one"
)

# Duplicate geometry must have identical
# unmanaged execution results before deduplication.

unmanaged_consistency = (
    UNMANAGED_18C.groupby(
        COVER_KEYS_18C,
        dropna=False
    )[
        ["Filled", "Outcome", "Net_Points"]
    ].nunique(dropna=False)
)

check_18C(
    "Unmanaged geometry outcome consistency",
    unmanaged_consistency.le(1).all().all()
)

UNMANAGED_18C = (
    UNMANAGED_18C.drop_duplicates(
        COVER_KEYS_18C
    )
    .rename(columns={
        "Candidate_ID": "Unmanaged_Candidate_ID",
        "Filled": "Unmanaged_Filled",
        "Outcome": "Unmanaged_Outcome",
        "Net_Points": "Unmanaged_Net_Points"
    })
)

COVER_TRADES_18C = PORTFOLIO_18C.loc[
    PORTFOLIO_18C["Filled"].astype(bool)
    & PORTFOLIO_18C[
        "Cover_Enabled"
    ].astype(bool)
].copy()

COVER_TRADES_18C = COVER_TRADES_18C.merge(
    UNMANAGED_18C,
    on=COVER_KEYS_18C,
    how="left",
    validate="many_to_one"
)

COVER_TRADES_18C["Counterfactual_Available"] = (
    COVER_TRADES_18C[
        "Unmanaged_Candidate_ID"
    ].notna()
    & COVER_TRADES_18C[
        "Unmanaged_Filled"
    ].eq(True)
)

COVER_TRADES_18C["Direct_Cover_Net_Impact"] = (
    COVER_TRADES_18C["Net_Points"]
    - COVER_TRADES_18C["Unmanaged_Net_Points"]
)

COVER_TRADES_18C.loc[
    ~COVER_TRADES_18C[
        "Counterfactual_Available"
    ],
    "Direct_Cover_Net_Impact"
] = np.nan

COVER_SUMMARY_RECORDS_18C = []

for arm in ARMS_18C:

    group = PORTFOLIO_18C.loc[
        PORTFOLIO_18C["Arm"].eq(arm)
    ]

    cover = COVER_TRADES_18C.loc[
        COVER_TRADES_18C["Arm"].eq(arm)
    ]

    matched = cover.loc[
        cover[
            "Counterfactual_Available"
        ].astype(bool)
    ]

    activation_column = (
        "Isolated_Cover_Activated"
    )

    if activation_column in cover.columns:

        activated = int(
            cover[activation_column]
            .fillna(False)
            .astype(bool)
            .sum()
        )

    else:

        activated = np.nan

    direct_impact = (
        float(
            matched[
                "Direct_Cover_Net_Impact"
            ].sum()
        )
        if len(matched)
        else (
            0.0 if len(cover) == 0
            else np.nan
        )
    )

    COVER_SUMMARY_RECORDS_18C.append({

        "Arm": arm,

        "Cover_Selected": int(
            group["Cover_Enabled"]
            .astype(bool).sum()
        ),

        "Cover_Enabled_Executions":
            len(cover),

        "Cover_Activated": activated,

        "Protected_Exits": int(
            group["Is_Protected_Exit"].sum()
        ),

        "Matched_Unmanaged_Trades":
            len(matched),

        "Missing_Unmanaged_Trades":
            len(cover) - len(matched),

        "Cover_Improved": int(
            matched[
                "Direct_Cover_Net_Impact"
            ].gt(EPS_18C).sum()
        ),

        "Cover_Worsened": int(
            matched[
                "Direct_Cover_Net_Impact"
            ].lt(-EPS_18C).sum()
        ),

        "Loss_To_Nonnegative": int(
            (
                matched[
                    "Unmanaged_Net_Points"
                ].lt(-EPS_18C)
                & matched[
                    "Net_Points"
                ].ge(-EPS_18C)
            ).sum()
        ),

        "Direct_Cover_Net_Impact":
            direct_impact
    })

COVER_SUMMARY_18C = pd.DataFrame(
    COVER_SUMMARY_RECORDS_18C
)

print("\n" + "=" * 78)
print("E. COVER EFFECTIVENESS")
print("=" * 78)

print(
    COVER_SUMMARY_18C
    .round(4)
    .to_string(index=False)
)


# ================================================================
# 18. ACTUAL DL CONTRIBUTION
# ================================================================
# Compare GRU-assisted and statistical setups.
#
# The final economic arm has its own frozen GRU
# weights. Zero weight means no direct GRU
# ranking contribution.
# ================================================================

STAT_18C = PORTFOLIO_18C.loc[
    PORTFOLIO_18C["Arm"].eq(
        STAT_ARM_18C
    ),
    [
        "Signal_ID",
        "Candidate_ID",
        "Fold",
        "Strategy",
        "Filled",
        "Net_Points",
        "Isolated_Net_Points"
    ]
].copy()

GRU_18C = PORTFOLIO_18C.loc[
    PORTFOLIO_18C["Arm"].eq(
        GRU_ARM_18C
    ),
    [
        "Signal_ID",
        "Candidate_ID",
        "Filled",
        "Net_Points",
        "Isolated_Net_Points"
    ]
].copy()

DL_EVIDENCE_18C = STAT_18C.merge(
    GRU_18C,
    on="Signal_ID",
    suffixes=("_Statistical", "_GRU"),
    validate="one_to_one"
)

DL_EVIDENCE_18C["GRU_Changed_Setup"] = (
    DL_EVIDENCE_18C[
        "Candidate_ID_Statistical"
    ].ne(
        DL_EVIDENCE_18C[
            "Candidate_ID_GRU"
        ]
    )
)

DL_EVIDENCE_18C["Portfolio_DL_Contribution"] = (
    DL_EVIDENCE_18C["Net_Points_GRU"]
    - DL_EVIDENCE_18C[
        "Net_Points_Statistical"
    ]
)

DL_EVIDENCE_18C["Isolated_DL_Contribution"] = (
    DL_EVIDENCE_18C[
        "Isolated_Net_Points_GRU"
    ]
    - DL_EVIDENCE_18C[
        "Isolated_Net_Points_Statistical"
    ]
)

DL_STRATEGY_18C = (
    DL_EVIDENCE_18C.groupby("Strategy")
    .agg(
        Opportunities=("Signal_ID", "size"),

        Changed_Setups=(
            "GRU_Changed_Setup", "sum"
        ),

        Isolated_DL_Contribution=(
            "Isolated_DL_Contribution", "sum"
        ),

        Portfolio_DL_Contribution=(
            "Portfolio_DL_Contribution", "sum"
        )
    )
    .reset_index()
)

DL_FOLD_18C = (
    DL_EVIDENCE_18C.groupby("Fold")
    .agg(
        Opportunities=("Signal_ID", "size"),

        Changed_Setups=(
            "GRU_Changed_Setup", "sum"
        ),

        Isolated_DL_Contribution=(
            "Isolated_DL_Contribution", "sum"
        ),

        Portfolio_DL_Contribution=(
            "Portfolio_DL_Contribution", "sum"
        )
    )
    .reset_index()
)

require_18C(
    FINAL_SELECTIONS_18C,
    ["GRU_Weight", "Fold"],
    "Final GRU weighting"
)

FINAL_GRU_WEIGHTS_18C = (
    FINAL_SELECTIONS_18C.groupby("Fold")[
        "GRU_Weight"
    ].agg(["min", "max"])
    .reset_index()
)

FINAL_ACTIVE_GRU_18C = bool(
    FINAL_SELECTIONS_18C[
        "GRU_Weight"
    ].abs().gt(EPS_18C).any()
)

DL_ISOLATED_TOTAL_18C = float(
    DL_EVIDENCE_18C[
        "Isolated_DL_Contribution"
    ].sum()
)

DL_PORTFOLIO_TOTAL_18C = float(
    DL_EVIDENCE_18C[
        "Portfolio_DL_Contribution"
    ].sum()
)

print("\n" + "=" * 78)
print("F. ACTUAL DL CONTRIBUTION")
print("=" * 78)

print(
    "GRU changed setups:",
    int(
        DL_EVIDENCE_18C[
            "GRU_Changed_Setup"
        ].sum()
    )
)

print(
    "Isolated incremental net points:",
    round(DL_ISOLATED_TOTAL_18C, 6)
)

print(
    "Portfolio incremental net points:",
    round(DL_PORTFOLIO_TOTAL_18C, 6)
)

print("\n--- DL CONTRIBUTION BY STRATEGY ---")

print(
    DL_STRATEGY_18C
    .round(4)
    .to_string(index=False)
)

print("\n--- DL CONTRIBUTION BY FOLD ---")

print(
    DL_FOLD_18C
    .round(4)
    .to_string(index=False)
)

print("\n--- FINAL ECONOMIC ARM GRU WEIGHTS ---")

print(
    FINAL_GRU_WEIGHTS_18C.to_string(
        index=False
    )
)

print(
    "Direct GRU assistance active:",
    FINAL_ACTIVE_GRU_18C
)


# ================================================================
# 19. FOLD BOUNDARY SENSITIVITY
# ================================================================
# This is a diagnostic, not policy reselection.
# ================================================================

BOUNDARY_RECORDS_18C = []

for arm in ARMS_18C:

    continuous = CONTINUOUS_18C.loc[
        CONTINUOUS_18C["Arm"].eq(arm)
    ]

    reset = RESET_18C.loc[
        RESET_18C["Arm"].eq(arm)
    ]

    comparison = continuous[
        [
            "Signal_ID",
            "Portfolio_Blocked"
        ]
    ].merge(
        reset[
            [
                "Signal_ID",
                "Portfolio_Blocked"
            ]
        ],
        on="Signal_ID",
        suffixes=("_Continuous", "_Reset"),
        validate="one_to_one"
    )

    BOUNDARY_RECORDS_18C.append({

        "Arm": arm,

        "Continuous_Executions":
            int(continuous["Filled"].sum()),

        "Reset_Executions":
            int(reset["Filled"].sum()),

        "Continuous_Net_Points":
            float(
                continuous["Net_Points"].sum()
            ),

        "Reset_Net_Points":
            float(
                reset["Net_Points"].sum()
            ),

        "Changed_Blocking_Decisions": int(
            comparison[
                "Portfolio_Blocked_Continuous"
            ].ne(
                comparison[
                    "Portfolio_Blocked_Reset"
                ]
            ).sum()
        ),

        "Direct_Cross_Fold_Blocks": int(
            continuous[
                "Cross_Fold_Block"
            ].sum()
        )
    })

BOUNDARY_SUMMARY_18C = pd.DataFrame(
    BOUNDARY_RECORDS_18C
)

print("\n" + "=" * 78)
print("G. FOLD BOUNDARY SENSITIVITY")
print("=" * 78)

print(
    BOUNDARY_SUMMARY_18C
    .round(4)
    .to_string(index=False)
)


# ================================================================
# 20. COST AND BREAK-EVEN DIAGNOSIS
# ================================================================

COST_SUMMARY_18C = OVERALL_18C[
    [
        "Arm",
        "Executions",
        "Gross_Points",
        "Total_Cost_Points",
        "Net_Points",
        "Mean_Cost_Per_Trade"
    ]
].copy()

COST_SUMMARY_18C[
    "Additional_Gross_Points_To_Breakeven"
] = np.maximum(
    -COST_SUMMARY_18C["Net_Points"],
    0
)

COST_SUMMARY_18C[
    "Additional_Gross_Per_Trade_To_Breakeven"
] = (
    COST_SUMMARY_18C[
        "Additional_Gross_Points_To_Breakeven"
    ]
    / COST_SUMMARY_18C[
        "Executions"
    ].replace(0, np.nan)
)

print("\n" + "=" * 78)
print("H. COST AND BREAK-EVEN DIAGNOSIS")
print("=" * 78)

print(
    COST_SUMMARY_18C
    .round(4)
    .to_string(index=False)
)


# ================================================================
# 21. FINAL ECONOMIC EVIDENCE
# ================================================================
# No new arbitrary approval thresholds.
#
# Report profitability, execution retention,
# genuine correction and active DL contribution
# separately.
# ================================================================

OVERALL_INDEX_18C = OVERALL_18C.set_index(
    "Arm"
)

FINAL_RESULT_18C = OVERALL_INDEX_18C.loc[
    FINAL_ARM_18C
]

ORIGINAL_RESULT_18C = OVERALL_INDEX_18C.loc[
    ORIGINAL_ARM_18C
]

STAT_RESULT_18C = OVERALL_INDEX_18C.loc[
    STAT_ARM_18C
]

GRU_RESULT_18C = OVERALL_INDEX_18C.loc[
    GRU_ARM_18C
]

FINAL_PAIR_18C = PAIR_SUMMARY_18C.loc[
    PAIR_SUMMARY_18C["Arm"].eq(
        FINAL_ARM_18C
    )
].iloc[0]

FINAL_POSITIVE_18C = bool(
    FINAL_RESULT_18C["Net_Points"] > 0
    and FINAL_RESULT_18C["Net_R"] > 0
)

FINAL_PF_ABOVE_ONE_18C = bool(
    FINAL_RESULT_18C[
        "Profit_Factor_Points"
    ] > 1
    and FINAL_RESULT_18C[
        "Profit_Factor_R"
    ] > 1
)

FINAL_EXECUTION_COUNT_PRESERVED_18C = bool(
    FINAL_RESULT_18C["Executions"]
    >= ORIGINAL_RESULT_18C["Executions"]
)

FINAL_RETAINED_TRADE_IMPROVEMENT_18C = bool(
    FINAL_PAIR_18C[
        "Retained_Trade_Net_Improvement"
    ] > 0
)

FINAL_BETTER_THAN_STAT_18C = bool(
    FINAL_RESULT_18C["Net_Points"]
    > STAT_RESULT_18C["Net_Points"]
)

FINAL_BETTER_THAN_GRU_18C = bool(
    FINAL_RESULT_18C["Net_Points"]
    > GRU_RESULT_18C["Net_Points"]
)

BEST_OBSERVED_ARM_18C = str(
    OVERALL_18C.sort_values(
        "Net_Points",
        ascending=False
    ).iloc[0]["Arm"]
)

FINAL_EVIDENCE_18C = {

    "Primary_Replay_Mode":
        REPLAY_MODE_18C,

    "Original_Net_Points": float(
        ORIGINAL_RESULT_18C["Net_Points"]
    ),

    "Statistical_Net_Points": float(
        STAT_RESULT_18C["Net_Points"]
    ),

    "GRU_Net_Points": float(
        GRU_RESULT_18C["Net_Points"]
    ),

    "Final_Economic_Net_Points": float(
        FINAL_RESULT_18C["Net_Points"]
    ),

    "Final_Economic_Net_R": float(
        FINAL_RESULT_18C["Net_R"]
    ),

    "Final_Profit_Factor_Points": float(
        FINAL_RESULT_18C[
            "Profit_Factor_Points"
        ]
    ),

    "Final_Profit_Factor_R": float(
        FINAL_RESULT_18C[
            "Profit_Factor_R"
        ]
    ),

    "Original_Executions": int(
        ORIGINAL_RESULT_18C["Executions"]
    ),

    "Final_Executions": int(
        FINAL_RESULT_18C["Executions"]
    ),

    "Final_Execution_Count_Retention_Pct":
        float(
            FINAL_RESULT_18C[
                "Execution_Count_Retention_Pct"
            ]
        ),

    "Final_Exact_Execution_Retention_Pct":
        float(
            FINAL_PAIR_18C[
                "Exact_Execution_Retention_Pct"
            ]
        ),

    "Final_Retained_Original_Winners": int(
        FINAL_PAIR_18C[
            "Retained_Original_Winners"
        ]
    ),

    "Final_Lost_Original_Winners": int(
        FINAL_PAIR_18C[
            "Lost_Original_Winners"
        ]
    ),

    "Final_Stops_Corrected_To_Winners": int(
        FINAL_PAIR_18C[
            "Stops_Corrected_To_Winners"
        ]
    ),

    "Final_Stops_Avoided_By_No_Fill": int(
        FINAL_PAIR_18C[
            "Stops_Avoided_By_No_Fill"
        ]
    ),

    "Final_Stops_Avoided_By_Blocking": int(
        FINAL_PAIR_18C[
            "Stops_Avoided_By_Blocking"
        ]
    ),

    "Final_Retained_Trade_Net_Improvement":
        float(
            FINAL_PAIR_18C[
                "Retained_Trade_Net_Improvement"
            ]
        ),

    "Final_Lost_Trade_Net_Contribution":
        float(
            FINAL_PAIR_18C[
                "Lost_Trade_Net_Contribution"
            ]
        ),

    "Final_New_Trade_Net_Contribution":
        float(
            FINAL_PAIR_18C[
                "New_Trade_Net_Contribution"
            ]
        ),

    "Final_Positive_Net_Return":
        FINAL_POSITIVE_18C,

    "Final_Profit_Factors_Above_One":
        FINAL_PF_ABOVE_ONE_18C,

    "Final_Execution_Count_Preserved":
        FINAL_EXECUTION_COUNT_PRESERVED_18C,

    "Final_Retained_Trade_Improved":
        FINAL_RETAINED_TRADE_IMPROVEMENT_18C,

    "Final_Better_Than_Statistical":
        FINAL_BETTER_THAN_STAT_18C,

    "Final_Better_Than_Previous_GRU":
        FINAL_BETTER_THAN_GRU_18C,

    "Previous_GRU_Isolated_Contribution":
        DL_ISOLATED_TOTAL_18C,

    "Previous_GRU_Portfolio_Contribution":
        DL_PORTFOLIO_TOTAL_18C,

    "Final_Direct_GRU_Assistance_Active":
        FINAL_ACTIVE_GRU_18C,

    "Best_Observed_Development_Arm":
        BEST_OBSERVED_ARM_18C,

    "Final_Model_Selected": False,

    "Economic_Approval": False,

    "Production_Integration_Authorized": False
}

print("\n" + "=" * 78)
print("I. FINAL ECONOMIC EVIDENCE")
print("=" * 78)

for key, value in FINAL_EVIDENCE_18C.items():

    if isinstance(value, float):

        print(f"{key}: {value:.6f}")

    else:

        print(f"{key}: {value}")


# ================================================================
# 22. EQUITY CURVES
# ================================================================
# Realized closed-trade equity.
# Not mark-to-market account equity.
# ================================================================

EQUITY_FRAMES_18C = []

for arm in ARMS_18C:

    group = PORTFOLIO_18C.loc[
        PORTFOLIO_18C["Arm"].eq(arm)
    ].sort_values(
        ["Decision_Time", "Signal_ID"]
    ).copy()

    group["Cumulative_Net_Points"] = (
        group["Net_Points"].cumsum()
    )

    group["Cumulative_Net_R"] = (
        group["Net_R"].cumsum()
    )

    group["Running_Peak_Points"] = (
        group["Cumulative_Net_Points"]
        .cummax()
        .clip(lower=0)
    )

    group["Drawdown_Points"] = (
        group["Running_Peak_Points"]
        - group["Cumulative_Net_Points"]
    )

    EQUITY_FRAMES_18C.append(
        group[
            [
                "Arm",
                "Signal_ID",
                "Decision_Time",
                "Fold",
                "Net_Points",
                "Net_R",
                "Cumulative_Net_Points",
                "Cumulative_Net_R",
                "Drawdown_Points"
            ]
        ]
    )

EQUITY_18C = pd.concat(
    EQUITY_FRAMES_18C,
    ignore_index=True
)


# ================================================================
# 23. FINAL RESEARCH CONTRACT
# ================================================================

CONTRACT_18C = {

    "Cell": "18C",

    "Purpose":
        "Final four-arm portfolio profitability validation",

    "Partition": "TRAIN",

    "Research_Arms": ARMS_18C,

    "Opportunities_Per_Arm": 323,

    "Total_Selected_Setups": 1292,

    "Frozen_Candidate_Selections": True,

    "Frozen_Isolated_Outcomes": True,

    "Previous_Portfolio_Reproduced": True,

    "Primary_Replay_Mode": REPLAY_MODE_18C,

    "Continuous_Replay_Also_Evaluated": True,

    "Fold_Reset_Replay_Also_Evaluated": True,

    "One_Active_Order_Or_Position": True,

    "Maximum_Execution_Minutes": 720,

    "Original_Risk_Maximum_Planned": True,

    "Original_Models_Modified": False,

    "Original_Strategies_Modified": False,

    "Original_DL_Weights_Modified": False,

    "New_Models_Trained": 0,

    "Parameters_Changed": False,

    "Candidate_Reselection": False,

    "Additional_NO_TRADE_Gate": False,

    "DL_Direction_Override": False,

    "Actual_Execution_Retention_Evaluated": True,

    "Winner_Preservation_Evaluated": True,

    "Stop_Correction_Evaluated": True,

    "DL_Contribution_Evaluated": True,

    "Cover_Impact_Evaluated": True,

    "Costs_Already_Included_In_Net": True,

    "Funding_Verified": False,

    "Mark_Price_Execution_Verified": False,

    "Development_Data_Previously_Examined": True,

    "Protected_Partitions_Accessed": False,

    "Unseen_Validation_Completed": False,

    "Portfolio_Validation_Completed": True,

    "Final_Model_Selected": False,

    "Economic_Approval": False,

    "Production_Integration_Authorized": False
}


# ================================================================
# 24. SAVE RESEARCH ARTIFACTS
# ================================================================

def save_joblib_18C(obj, filename):

    path = RESULT_DIR_18C / filename

    joblib.dump(
        obj,
        path,
        compress=3
    )

    ARTIFACTS_18C.append(path)


def save_csv_18C(df, filename):

    path = RESULT_DIR_18C / filename

    df.to_csv(
        path,
        index=False
    )

    ARTIFACTS_18C.append(path)


def json_safe_18C(obj):

    if isinstance(obj, dict):

        return {
            str(k): json_safe_18C(v)
            for k, v in obj.items()
        }

    if isinstance(obj, (list, tuple)):

        return [
            json_safe_18C(x)
            for x in obj
        ]

    if isinstance(obj, np.generic):

        return json_safe_18C(obj.item())

    if isinstance(obj, float):

        if not np.isfinite(obj):

            return None

    return obj


def save_json_18C(obj, filename):

    path = RESULT_DIR_18C / filename

    with open(
        path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            json_safe_18C(obj),
            f,
            indent=2,
            default=str,
            allow_nan=False
        )

    ARTIFACTS_18C.append(path)


save_joblib_18C(
    PORTFOLIO_18C,
    "V3_TRAIN_Final_Four_Arm_Portfolio.joblib"
)

save_joblib_18C(
    ISOLATED_18C,
    "V3_TRAIN_Final_Four_Arm_Isolated.joblib"
)

save_joblib_18C(
    PAIRED_18C,
    "V3_TRAIN_Final_Four_Arm_Paired_Evidence.joblib"
)

save_joblib_18C(
    COVER_TRADES_18C,
    "V3_TRAIN_Final_Cover_Counterfactuals.joblib"
)

save_csv_18C(
    OVERALL_18C,
    "Final_Four_Arm_Overall_Summary.csv"
)

save_csv_18C(
    FOLD_SUMMARY_18C,
    "Final_Four_Arm_Fold_Summary.csv"
)

save_csv_18C(
    STRATEGY_SUMMARY_18C,
    "Final_Four_Arm_Strategy_Summary.csv"
)

save_csv_18C(
    STRATEGY_COMPARISON_18C,
    "Final_Strategy_Net_Comparison.csv"
)

save_csv_18C(
    PAIR_SUMMARY_18C,
    "Final_Execution_And_Winner_Preservation.csv"
)

save_csv_18C(
    LOST_WINNER_SUMMARY_18C,
    "Final_Lost_Winner_Diagnosis.csv"
)

save_csv_18C(
    COVER_SUMMARY_18C,
    "Final_Cover_Effectiveness.csv"
)

save_csv_18C(
    DL_EVIDENCE_18C,
    "Final_DL_Paired_Contribution.csv"
)

save_csv_18C(
    DL_STRATEGY_18C,
    "Final_DL_Strategy_Contribution.csv"
)

save_csv_18C(
    DL_FOLD_18C,
    "Final_DL_Fold_Contribution.csv"
)

save_csv_18C(
    FINAL_GRU_WEIGHTS_18C,
    "Final_GRU_Weights.csv"
)

save_csv_18C(
    BOUNDARY_SUMMARY_18C,
    "Final_Fold_Boundary_Sensitivity.csv"
)

save_csv_18C(
    COST_SUMMARY_18C,
    "Final_Cost_Breakeven_Diagnosis.csv"
)

save_csv_18C(
    EQUITY_18C,
    "Final_Four_Arm_Equity_Curves.csv"
)

save_json_18C(
    CONTRACT_18C,
    "Final_Portfolio_Research_Contract.json"
)

save_json_18C(
    FINAL_EVIDENCE_18C,
    "Final_Portfolio_Economic_Evidence.json"
)

check_18C(
    "All validation checks passed",
    all(
        x["Passed"]
        for x in CHECKS_18C
    )
)

save_csv_18C(
    pd.DataFrame(CHECKS_18C),
    "Final_Portfolio_Validation_Checks.csv"
)


# ================================================================
# 25. CHECKPOINT MANIFEST
# ================================================================

MANIFEST_18C = {

    "Cell18C_Passed": True,

    "Run_ID": RUN_ID_18C,

    "Run_Directory": str(
        RESULT_DIR_18C.relative_to(
            PROJECT_ROOT_18C
        )
    ),

    "Validation_Checks":
        len(CHECKS_18C),

    "Portfolio_Validation_Completed": True,

    "Final_Optimization_Completed": True,

    "Stage5_Completed": False,

    "Final_Model_Selected": False,

    "Economic_Approval": False,

    "Production_Integration_Authorized": False,

    "Original_Models_Modified": False,

    "Original_Strategies_Modified": False,

    "Original_DL_Weights_Modified": False,

    "New_Models_Trained": 0,

    "Research_Contract":
        CONTRACT_18C,

    "Economic_Evidence":
        FINAL_EVIDENCE_18C,

    "Artifacts": [

        {
            "Path": str(
                path.relative_to(
                    PROJECT_ROOT_18C
                )
            ),

            "SHA256": sha256_18C(path)
        }

        for path in ARTIFACTS_18C
    ]
}

MANIFEST_PATH_18C = (
    CONFIG_DIR_18C
    / "Cell18C_Checkpoint_Manifest.json"
)

with open(
    MANIFEST_PATH_18C,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        json_safe_18C(MANIFEST_18C),
        f,
        indent=2,
        default=str,
        allow_nan=False
    )


# ================================================================
# 26. FINAL TECHNICAL RESULT
# ================================================================

RUNTIME_18C = (
    time.perf_counter() - START_18C
)

print("\n" + "=" * 78)
print("CELL 18C — FINAL RESULT")
print("=" * 78)

print("Technical execution: PASSED")

print(
    "Validation checks:",
    f"{sum(x['Passed'] for x in CHECKS_18C)}"
    f"/{len(CHECKS_18C)}"
)

print("Research arms: 4")
print("Opportunities per arm: 323")
print("Total evaluated setups: 1292")

print("Previous portfolio reproduced: YES")

print(
    "Primary replay mode:",
    REPLAY_MODE_18C
)

print("New model training: NO")
print("Parameter changes: NO")
print("Candidate reselection: NO")

print("Original ML models modified: NO")
print("Original strategies modified: NO")
print("Original DL weights modified: NO")

print("Additional NO_TRADE gate: NO")
print("DL direction override: NO")

print("Execution retention evaluated: YES")
print("Winner preservation evaluated: YES")
print("Stop corrections evaluated: YES")
print("DL contribution evaluated: YES")
print("Portfolio profitability evaluated: YES")

print(
    "Final economic setup profitable:",
    "YES" if FINAL_POSITIVE_18C else "NO"
)

print(
    "Final direct GRU contribution active:",
    "YES" if FINAL_ACTIVE_GRU_18C else "NO"
)

print(
    "Best observed development arm:",
    BEST_OBSERVED_ARM_18C
)

print("Final model selected: NO")
print("Economic approval: NO")
print("Production approval: NO")

print(
    "Artifacts saved:",
    len(ARTIFACTS_18C)
)

print(
    "Runtime seconds:",
    round(RUNTIME_18C, 2)
)

print("\nNEXT: Cell 18D — Final Economic Verdict")

print("=" * 78)