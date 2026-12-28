# ============================================================
# CELL 17F.2 — JOINT TRADE SETUP OPTIMIZATION
# ============================================================
# TRAIN DEVELOPMENT ONLY
#
# ML  : Direction + Strategy
# DL  : Entry + Stop + Target + Cover
#
# No additional NO_TRADE gate
# No direction override
# No compulsory risk-reward ratio
# No original model modification
# ============================================================

from pathlib import Path
from datetime import datetime, timezone

import hashlib
import json
import time
import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import ExtraTreesRegressor

START_17F2 = time.perf_counter()

print("=" * 75)
print("CELL 17F.2 — JOINT TRADE SETUP OPTIMIZATION")
print("=" * 75)

# ============================================================
# 01. PROJECT RECOVERY
# ============================================================

ROOT_17F2 = next(
    (
        p for p in [Path.cwd(), *Path.cwd().parents]
        if (p / "BTCUSD_V3_Integration").is_dir()
    ),
    None
)

assert ROOT_17F2 is not None, "Project root not found."

V3_17F2 = ROOT_17F2 / "BTCUSD_V3_Integration"

CONFIG_17F2 = V3_17F2 / "06_Configuration"

AUDIT_17F2 = []


def check_17F2(name, condition):

    passed = bool(condition)

    AUDIT_17F2.append({
        "Check": name,
        "Passed": passed
    })

    assert passed, name

    print("[PASS]", name)


def sha_17F2(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):

            h.update(chunk)

    return h.hexdigest()


def manifest_17F2(cell):

    path = (
        CONFIG_17F2
        / f"Cell{cell}_Checkpoint_Manifest.json"
    )

    assert path.is_file(), path

    m = json.loads(
        path.read_text(encoding="utf-8")
    )

    check_17F2(
        f"Cell {cell} checkpoint",
        m.get(f"Cell{cell}_Passed") is True
    )

    return m


def artifact_17F2(manifest, filename):

    matches = [
        a for a in manifest["Artifacts"]
        if Path(a["Path"]).name == filename
    ]

    assert len(matches) == 1, (
        f"Artifact not uniquely identified: {filename}"
    )

    a = matches[0]

    path = (
        ROOT_17F2 / a["Path"]
    ).resolve()

    assert path.is_relative_to(
        ROOT_17F2.resolve()
    )

    assert path.is_file(), path

    check_17F2(
        f"Integrity: {filename}",
        sha_17F2(path) == a["SHA256"]
    )

    return path


def load_17F2(manifest, filename):

    return joblib.load(
        artifact_17F2(manifest, filename)
    )


# ============================================================
# 02. RECOVER VERIFIED CHECKPOINTS
# ============================================================

M04_17F2 = manifest_17F2("04")
M16B_17F2 = manifest_17F2("16B")
M16C_17F2 = manifest_17F2("16C")

M17B1_17F2 = manifest_17F2("17B1")
M17B2_17F2 = manifest_17F2("17B2")

M17C1_17F2 = manifest_17F2("17C1")
M17C2_17F2 = manifest_17F2("17C2")

M17D1_17F2 = manifest_17F2("17D1")
M17D2_17F2 = manifest_17F2("17D2")

M17E1_17F2 = manifest_17F2("17E1")
M17E2_17F2 = manifest_17F2("17E2")

M17F1_17F2 = manifest_17F2("17F1")


# ============================================================
# 03. RECOVER CANDIDATES AND EXECUTION LABELS
# ============================================================

CANDIDATES_17F2 = load_17F2(
    M16B_17F2,
    "V3_TRAIN_Dynamic_Candidate_Library.joblib"
)

OUTCOMES_17F2 = load_17F2(
    M16C_17F2,
    "V3_TRAIN_Dynamic_Isolated_Outcomes.joblib"
)

ORIGINAL_17F2 = load_17F2(
    M04_17F2,
    "V3_TRAIN_Original_Arm_Inputs.joblib"
)

ENTRY_READY_17F2 = load_17F2(
    M17B1_17F2,
    "V3_TRAIN_Entry_Learning_Inputs.joblib"
)

ENTRY_PRED_17F2 = load_17F2(
    M17B2_17F2,
    "GRU_Entry_Chronological_Predictions.joblib"
)

STOP_PRED_17F2 = load_17F2(
    M17C2_17F2,
    "GRU_Stop_Chronological_Predictions.joblib"
)

TARGET_READY_17F2 = load_17F2(
    M17D1_17F2,
    "V3_TRAIN_Target_Learning_Inputs.joblib"
)

TARGET_BASE_17F2 = load_17F2(
    M17D1_17F2,
    "Fit_Only_Target_Benchmark_Tables.joblib"
)

COVER_READY_17F2 = load_17F2(
    M17E1_17F2,
    "V3_TRAIN_Cover_Learning_Inputs.joblib"
)

COVER_PRED_17F2 = load_17F2(
    M17E2_17F2,
    "GRU_Cover_Chronological_Predictions.joblib"
)

COVER_LABELS_17F2 = load_17F2(
    M17E1_17F2,
    "V3_TRAIN_Cover_Behaviour_Labels.joblib"
)

print("\n--- RECOVERED POPULATION ---")

print("Dynamic candidates:", len(CANDIDATES_17F2))
print("Execution outcomes:", len(OUTCOMES_17F2))
print("Original opportunities:", len(ORIGINAL_17F2))


# ============================================================
# 04. VALIDATE SOURCE POPULATION
# ============================================================

check_17F2(
    "TRAIN-only candidates",
    CANDIDATES_17F2["Partition"].eq("TRAIN").all()
)

check_17F2(
    "TRAIN-only outcomes",
    OUTCOMES_17F2["Partition"].eq("TRAIN").all()
)

check_17F2(
    "Unique candidate identities",
    CANDIDATES_17F2["Candidate_ID"].is_unique
    and OUTCOMES_17F2["Candidate_ID"].is_unique
)

check_17F2(
    "Complete candidate outcome coverage",
    set(CANDIDATES_17F2["Candidate_ID"])
    == set(OUTCOMES_17F2["Candidate_ID"])
)

check_17F2(
    "Original opportunity population preserved",
    CANDIDATES_17F2["Signal_ID"].nunique()
    == ORIGINAL_17F2["Signal_ID"].nunique()
)

check_17F2(
    "One exact original control per opportunity",
    CANDIDATES_17F2.loc[
        CANDIDATES_17F2["Is_Exact_Original_Control"],
        "Signal_ID"
    ].value_counts().eq(1).all()
)

check_17F2(
    "Original planned risk cap",
    (
        CANDIDATES_17F2["Candidate_Risk_Points"]
        <= CANDIDATES_17F2["Original_Risk"] + 1e-6
    ).all()
)

check_17F2(
    "Positive risk and reward",
    (
        CANDIDATES_17F2["Candidate_Risk_Points"] > 0
    ).all()
    and (
        CANDIDATES_17F2["Candidate_Reward_Points"] > 0
    ).all()
)


# ============================================================
# 05. CAUSAL SITUATION ALIGNMENT
# ============================================================

SITUATIONS_17F2 = (
    ENTRY_READY_17F2["Situation_Index"].copy()
)

SITUATIONS_17F2["Decision_Time"] = pd.to_datetime(
    SITUATIONS_17F2["Decision_Time"],
    utc=True
)

SITUATIONS_17F2["Label_Maturity_Time"] = pd.to_datetime(
    SITUATIONS_17F2["Label_Maturity_Time"],
    utc=True
)

C_17F2 = CANDIDATES_17F2.copy()

C_17F2["Decision_Time"] = pd.to_datetime(
    C_17F2["Decision_Time"],
    utc=True
)

C_17F2 = C_17F2.merge(

    SITUATIONS_17F2[
        [
            "Situation_Row",
            "Decision_Time",
            "Reference_Price",
            "Reference_ATR15",
            "Label_Maturity_Time"
        ]
    ],

    on="Decision_Time",

    how="left",

    validate="many_to_one"
)

check_17F2(
    "All candidates aligned to causal situations",
    C_17F2["Situation_Row"].notna().all()
)

C_17F2["Situation_Row"] = (
    C_17F2["Situation_Row"].astype(int)
)

check_17F2(
    "Positive causal reference ATR",
    C_17F2["Reference_ATR15"].gt(0).all()
)

C_17F2["Direction_Sign"] = (
    C_17F2["Original_Direction"]
    .map({"BUY": 1, "SELL": -1})
)

check_17F2(
    "Original direction preserved",
    C_17F2["Direction_Sign"].isin([-1, 1]).all()
)


# ============================================================
# 06. BUILD CAUSAL ECONOMIC FEATURES
# ============================================================

ATR_17F2 = C_17F2["Reference_ATR15"]

C_17F2["Entry_Offset_Raw_ATR"] = (

    C_17F2["Direction_Sign"]

    * (
        C_17F2["Reference_Price"]
        - C_17F2["Candidate_Entry"]
    )

    / ATR_17F2
)

C_17F2["Stop_Raw_ATR"] = (
    C_17F2["Candidate_Risk_Points"] / ATR_17F2
)

C_17F2["Target_Raw_ATR"] = (
    C_17F2["Candidate_Reward_Points"] / ATR_17F2
)

C_17F2["Cover_Activation_ATR"] = (
    C_17F2["Cover_Activation_Points"] / ATR_17F2
)

C_17F2["Cover_Lock_ATR"] = (
    C_17F2["Cover_Lock_Points"] / ATR_17F2
)

C_17F2["Cost_To_ATR"] = (
    C_17F2["Reference_Price"]
    * 0.00138
    / ATR_17F2
)

C_17F2["ATR_Percent"] = (
    ATR_17F2 / C_17F2["Reference_Price"]
)

C_17F2["Validity"] = (
    C_17F2["Original_Validity_Bars"]
)

C_17F2["Cover_Flag"] = (
    C_17F2["Cover_Enabled"].astype(int)
)

C_17F2["Original_Control_Flag"] = (
    C_17F2["Is_Exact_Original_Control"].astype(int)
)

# Use the last completed causal market feature vector.
# No future candle or execution outcome is included.

X_SEQ_17F2 = np.asarray(
    ENTRY_READY_17F2["X_Sequences"],
    dtype=np.float32
)

FEATURE_NAMES_17F2 = list(
    ENTRY_READY_17F2["Feature_Names"]
)

check_17F2(
    "Verified causal sequence dimensions",
    X_SEQ_17F2.shape == (5269, 64, 38)
)

MARKET_FEATURES_17F2 = pd.DataFrame(

    X_SEQ_17F2[
        C_17F2["Situation_Row"].to_numpy(),
        -1,
        :
    ],

    columns=[
        f"Market_{name}"
        for name in FEATURE_NAMES_17F2
    ],

    index=C_17F2.index
)

STRATEGY_FEATURES_17F2 = pd.get_dummies(

    C_17F2["Strategy"],

    prefix="Strategy",

    dtype=np.float32
)

BASE_FEATURES_17F2 = [

    "Direction_Sign",
    "Entry_Offset_Raw_ATR",
    "Stop_Raw_ATR",
    "Target_Raw_ATR",
    "Candidate_Risk_R",
    "Candidate_Gross_RR",
    "Cover_Activation_ATR",
    "Cover_Lock_ATR",
    "Cost_To_ATR",
    "ATR_Percent",
    "Validity",
    "Cover_Flag",
    "Original_Control_Flag"
]

X_17F2 = pd.concat(

    [
        C_17F2[BASE_FEATURES_17F2],
        MARKET_FEATURES_17F2,
        STRATEGY_FEATURES_17F2
    ],

    axis=1

).astype(np.float32)

check_17F2(
    "Finite causal economic features",
    np.isfinite(X_17F2.to_numpy()).all()
)

# ============================================================
# 07. KEEP EXECUTION LABELS SEPARATE
# ============================================================

LABELS_17F2 = (

    OUTCOMES_17F2.set_index("Candidate_ID")

    .loc[
        C_17F2["Candidate_ID"],
        ["Filled", "Net_Points", "Net_R"]
    ]

    .reset_index(drop=True)
)

check_17F2(
    "Finite execution labels",
    np.isfinite(
        LABELS_17F2[
            ["Net_Points", "Net_R"]
        ].to_numpy()
    ).all()
)

# Labels are accessed only for the current fold's
# fitting rows. Evaluation outcomes are not used
# to rank or select evaluation candidates.

Y_NET_17F2 = (
    LABELS_17F2["Net_Points"]
    .to_numpy(dtype=np.float32)
)

Y_FILL_17F2 = (
    LABELS_17F2["Filled"]
    .astype(float)
    .to_numpy(dtype=np.float32)
)


# ============================================================
# 08. PREPARE LEARNING PROBE REGISTRIES
# ============================================================

ENTRY_OFFSETS_17F2 = np.array(
    [0, 0.25, 0.5, 0.75, 1, 1.5, 2],
    dtype=float
)

STOP_OFFSETS_17F2 = np.array(
    TARGET_READY_17F2["Stop_Offsets_ATR"],
    dtype=float
)

TARGET_OFFSETS_17F2 = np.array(
    TARGET_READY_17F2["Target_Offsets_ATR"],
    dtype=float
)

VALIDITY_OPTIONS_17F2 = np.array(
    [1, 2, 4],
    dtype=float
)


def nearest_17F2(values, grid):

    values = np.asarray(values, dtype=float)

    return grid[
        np.abs(
            values[:, None] - grid[None, :]
        ).argmin(axis=1)
    ]


def add_probe_keys_17F2(frame):

    frame = frame.copy()

    frame["Entry_Offset_ATR"] = nearest_17F2(
        frame["Entry_Offset_Raw_ATR"],
        ENTRY_OFFSETS_17F2
    )

    frame["Stop_Distance_ATR"] = nearest_17F2(
        frame["Stop_Raw_ATR"],
        STOP_OFFSETS_17F2
    )

    frame["Target_Probe_ATR"] = nearest_17F2(
        frame["Target_Raw_ATR"],
        TARGET_OFFSETS_17F2
    )

    frame["Validity_Bars"] = nearest_17F2(
        frame["Validity"],
        VALIDITY_OPTIONS_17F2
    ).astype(int)

    # Do not extrapolate learning corrections
    # beyond the observed probe ranges.

    frame["Entry_Probe_Supported"] = (

        frame["Entry_Offset_Raw_ATR"]
        .between(0, 2)

        & frame["Validity"].isin([1, 2, 4])
    )

    frame["Stop_Probe_Supported"] = (
        frame["Stop_Raw_ATR"]
        .between(
            STOP_OFFSETS_17F2.min(),
            STOP_OFFSETS_17F2.max()
        )
    )

    frame["Target_Probe_Supported"] = (
        frame["Target_Raw_ATR"]
        .between(
            TARGET_OFFSETS_17F2.min(),
            TARGET_OFFSETS_17F2.max()
        )
    )

    return frame


ENTRY_KEYS_17F2 = [

    "Situation_Row",
    "Direction_Sign",
    "Entry_Offset_ATR",
    "Validity_Bars"
]

STOP_KEYS_17F2 = (

    ENTRY_KEYS_17F2
    + ["Stop_Distance_ATR"]
)

ENTRY_COLS_17F2 = [

    "Baseline_Touch",
    "Baseline_Missed",
    "Baseline_MFE_ATR",
    "Baseline_MAE_ATR",
    "GRU_Missed",
    "GRU_MFE_ATR",
    "GRU_MAE_ATR"
]

check_17F2(
    "Unique chronological entry predictions",
    not ENTRY_PRED_17F2.duplicated(
        ENTRY_KEYS_17F2
    ).any()
)

check_17F2(
    "Unique chronological stop predictions",
    not STOP_PRED_17F2.duplicated(
        STOP_KEYS_17F2
    ).any()
)


# ============================================================
# 09. FOLD-ONLY STATISTICAL LEARNING TABLES
# ============================================================

STOP_LABELS_17F2 = load_17F2(

    M17C1_17F2,

    "V3_TRAIN_Stop_Loss_Behaviour_Labels.joblib"
)

GROUP_KEYS_17F2 = [

    "Direction_Sign",
    "Entry_Offset_ATR",
    "Validity_Bars"
]

TARGET_GROUPS_17F2 = (
    TARGET_READY_17F2["Entry_Group_Registry"]
    .copy()
)

COVER_GROUPS_17F2 = (
    COVER_READY_17F2["Entry_Group_Registry"]
    .copy()
)

COVER_ACTIONS_17F2 = (
    COVER_READY_17F2["Action_Registry"]
    .copy()
)

COVER_OBS_17F2 = (
    COVER_LABELS_17F2["Observed_Entry_Registry"]
)

COVER_DELTA_17F2 = np.asarray(

    COVER_LABELS_17F2["Labels"][
        "Net_Improvement_ATR"
    ],

    dtype=np.float32
)


def stop_baseline_17F2(fit_rows):

    data = STOP_LABELS_17F2.loc[

        STOP_LABELS_17F2["Situation_Row"]
        .isin(fit_rows)
    ]

    keys = GROUP_KEYS_17F2 + [
        "Stop_Distance_ATR"
    ]

    table = (

        data.groupby(keys)["SL_Before_300"]

        .agg(["sum", "count"])

        .reset_index()
    )

    table["Baseline_SL_Before_300"] = (

        (table["sum"] + 1)

        / (table["count"] + 2)
    )

    return table[
        keys + ["Baseline_SL_Before_300"]
    ]


def cover_mean_17F2(fit_rows):

    mask = (

        COVER_OBS_17F2["Situation_Row"]
        .isin(fit_rows)
        .to_numpy()
    )

    result = np.zeros(

        (42, len(COVER_ACTIONS_17F2)),

        dtype=np.float32
    )

    for g in range(42):

        selected = (

            mask

            & COVER_OBS_17F2["Group_ID"]
            .eq(g)
            .to_numpy()
        )

        assert selected.any(), (
            f"No fit-only cover support for group {g}"
        )

        result[g] = (
            COVER_DELTA_17F2[selected].mean(axis=0)
        )

    return result


# ============================================================
# 10. CHRONOLOGICAL FOLD OPTIMIZATION
# ============================================================

FOLDS_17F2 = ENTRY_READY_17F2["Folds"]

SELECTED_17F2 = []

FOLD_SUMMARY_17F2 = []

RUN_17F2 = (

    V3_17F2

    / "04_Results"

    / "Joint_Trade_Setup_Optimization"

    / datetime.now(timezone.utc).strftime(
        "%Y%m%d_%H%M%S_%f"
    )
)

RUN_17F2.mkdir(
    parents=True,
    exist_ok=False
)

ARTIFACTS_17F2 = []


def save_17F2(obj, filename):

    path = RUN_17F2 / filename

    if filename.endswith(".joblib"):

        joblib.dump(obj, path, compress=3)

    elif filename.endswith(".csv"):

        obj.to_csv(path, index=False)

    else:

        path.write_text(

            json.dumps(
                obj,
                indent=2,
                default=str
            ),

            encoding="utf-8"
        )

    ARTIFACTS_17F2.append({

        "Path": str(
            path.relative_to(ROOT_17F2)
        ),

        "SHA256": sha_17F2(path)
    })

    return path


for fold in FOLDS_17F2:

    FOLD_ID = int(fold["Fold"])

    print("\n" + "=" * 70)
    print("OPTIMIZING FOLD", FOLD_ID)
    print("=" * 70)

    FIT_ROWS = np.asarray(
        fold["Fit_Indices"],
        dtype=int
    )

    EARLY_ROWS = np.asarray(
        fold["Early_Stop_Indices"],
        dtype=int
    )

    EVAL_ROWS = np.asarray(
        fold["Evaluation_Indices"],
        dtype=int
    )

    check_17F2(

        f"Fold {FOLD_ID}: disjoint partitions",

        not set(FIT_ROWS).intersection(EVAL_ROWS)

        and not set(EARLY_ROWS).intersection(EVAL_ROWS)

        and not set(FIT_ROWS).intersection(EARLY_ROWS)
    )

    check_17F2(

        f"Fold {FOLD_ID}: label maturity embargo",

        SITUATIONS_17F2.iloc[
            FIT_ROWS
        ]["Label_Maturity_Time"].max()

        < SITUATIONS_17F2.iloc[
            EARLY_ROWS
        ]["Decision_Time"].min()

        and

        SITUATIONS_17F2.iloc[
            EARLY_ROWS
        ]["Label_Maturity_Time"].max()

        < SITUATIONS_17F2.iloc[
            EVAL_ROWS
        ]["Decision_Time"].min()
    )

    FIT_MASK = (

        C_17F2["Situation_Row"]

        .isin(FIT_ROWS)

        .to_numpy()
    )

    EVAL_MASK = (

        C_17F2["Situation_Row"]

        .isin(EVAL_ROWS)

        .to_numpy()
    )

    FIT_POS = np.flatnonzero(FIT_MASK)
    EVAL_POS = np.flatnonzero(EVAL_MASK)

    check_17F2(

        f"Fold {FOLD_ID}: candidate support",

        len(FIT_POS) > 0

        and len(EVAL_POS) > 0
    )

    print("Fit candidates:", len(FIT_POS))
    print("Evaluation candidates:", len(EVAL_POS))

    # --------------------------------------------------------
    # A. FIT-ONLY ECONOMIC ESTIMATORS
    # --------------------------------------------------------
    # A lightweight statistical reference estimator.
    # Each original situation receives equal total weight,
    # regardless of its number of generated candidates.

    FIT_FRAME = C_17F2.iloc[FIT_POS]

    COUNTS = (

        FIT_FRAME.groupby("Signal_ID")["Candidate_ID"]

        .transform("count")

        .to_numpy(dtype=float)
    )

    WEIGHTS = 1.0 / COUNTS

    WEIGHTS /= WEIGHTS.mean()

    NET_MODEL = ExtraTreesRegressor(

        n_estimators=32,

        max_depth=8,

        min_samples_leaf=100,

        max_features=0.75,

        random_state=1750 + FOLD_ID,

        n_jobs=2
    )

    FILL_MODEL = ExtraTreesRegressor(

        n_estimators=24,

        max_depth=7,

        min_samples_leaf=100,

        max_features=0.75,

        random_state=1760 + FOLD_ID,

        n_jobs=2
    )

    NET_MODEL.fit(

        X_17F2.iloc[FIT_POS],

        Y_NET_17F2[FIT_POS],

        sample_weight=WEIGHTS
    )

    FILL_MODEL.fit(

        X_17F2.iloc[FIT_POS],

        Y_FILL_17F2[FIT_POS],

        sample_weight=WEIGHTS
    )

    E = add_probe_keys_17F2(

        C_17F2.iloc[EVAL_POS].copy()
    )

    E["Fold"] = FOLD_ID

    E["Predicted_Net_Points"] = (

        NET_MODEL.predict(
            X_17F2.iloc[EVAL_POS]
        )
    )

    E["Predicted_Execution_Probability"] = (

        np.clip(

            FILL_MODEL.predict(
                X_17F2.iloc[EVAL_POS]
            ),

            0,
            1
        )
    )

    # --------------------------------------------------------
    # B. ENTRY LEARNING
    # --------------------------------------------------------

    EP = ENTRY_PRED_17F2.loc[

        ENTRY_PRED_17F2["Fold"].eq(FOLD_ID),

        ENTRY_KEYS_17F2 + ENTRY_COLS_17F2
    ]

    E = E.merge(

        EP,

        on=ENTRY_KEYS_17F2,

        how="left",

        validate="many_to_one"
    )

    check_17F2(

        f"Fold {FOLD_ID}: entry prediction coverage",

        E[ENTRY_COLS_17F2].notna().all().all()
    )

    # --------------------------------------------------------
    # C. STOP LEARNING
    # --------------------------------------------------------

    SP = STOP_PRED_17F2.loc[

        STOP_PRED_17F2["Fold"].eq(FOLD_ID),

        STOP_KEYS_17F2 + [
            "GRU_sl_before_move",
            "GRU_adverse"
        ]
    ]

    E = E.merge(

        SP,

        on=STOP_KEYS_17F2,

        how="left",

        validate="many_to_one"
    )

    E = E.merge(

        stop_baseline_17F2(FIT_ROWS),

        on=GROUP_KEYS_17F2 + [
            "Stop_Distance_ATR"
        ],

        how="left",

        validate="many_to_one"
    )

    check_17F2(

        f"Fold {FOLD_ID}: stop prediction coverage",

        E[
            [
                "GRU_sl_before_move",
                "GRU_adverse",
                "Baseline_SL_Before_300"
            ]
        ].notna().all().all()
    )

    # --------------------------------------------------------
    # D. JOINT TARGET AND STOP LEARNING
    # --------------------------------------------------------

    TG = TARGET_GROUPS_17F2.rename(

        columns={
            "Group_ID": "Target_Group_ID"
        }
    )

    E = E.merge(

        TG,

        on=GROUP_KEYS_17F2,

        how="left",

        validate="many_to_one"
    )

    TARGET_TABLE = np.asarray(

        TARGET_BASE_17F2["Fold_Tables"][
            FOLD_ID
        ]["TARGET_BEFORE_SL"],

        dtype=float
    )

    check_17F2(

        f"Fold {FOLD_ID}: target table shape",

        TARGET_TABLE.shape == (

            42,

            len(TARGET_OFFSETS_17F2),

            len(STOP_OFFSETS_17F2)
        )
    )

    TARGET_POS = np.searchsorted(

        TARGET_OFFSETS_17F2,

        E["Target_Probe_ATR"].to_numpy()
    )

    STOP_POS = np.searchsorted(

        STOP_OFFSETS_17F2,

        E["Stop_Distance_ATR"].to_numpy()
    )

    E["Target_Before_SL_Probability"] = (

        TARGET_TABLE[

            E["Target_Group_ID"].to_numpy(int),

            TARGET_POS,

            STOP_POS
        ]
    )

    # --------------------------------------------------------
    # E. DYNAMIC COVER LEARNING
    # --------------------------------------------------------

    CG = COVER_GROUPS_17F2.rename(

        columns={
            "Group_ID": "Cover_Group_ID"
        }
    )

    E = E.merge(

        CG,

        on=GROUP_KEYS_17F2,

        how="left",

        validate="many_to_one"
    )

    COVER_MEANS = cover_mean_17F2(FIT_ROWS)

    # Map continuous candidate geometry to the
    # nearest observed cover-learning configuration.
    # Cover matching is approximate, not exact replay.

    REQUIRED_ACTION_COLS = [

        "Action_ID",
        "Stop_ATR",
        "Target_ATR",
        "Activation_Mode",
        "Activation_Value",
        "Lock_Fraction"
    ]

    check_17F2(

        f"Fold {FOLD_ID}: cover registry schema",

        set(REQUIRED_ACTION_COLS)

        .issubset(COVER_ACTIONS_17F2.columns)
    )

    ACTIONS = COVER_ACTIONS_17F2.sort_values(
        "Action_ID"
    )

    ACTION_IDS = ACTIONS["Action_ID"].to_numpy(int)

    check_17F2(

        f"Fold {FOLD_ID}: cover action identity",

        np.array_equal(

            ACTION_IDS,

            np.arange(len(ACTIONS))
        )
    )

    N_E = len(E)

    BEST_DISTANCE = np.full(
        N_E, np.inf
    )

    BEST_ACTION = np.full(
        N_E, -1, dtype=int
    )

    CANDIDATE_LOCK_FRACTION = np.divide(

        E["Cover_Lock_Points"].to_numpy(float),

        E["Cover_Activation_Points"].to_numpy(float),

        out=np.zeros(N_E),

        where=(
            E["Cover_Activation_Points"]
            .to_numpy(float) > 0
        )
    )

    for action in ACTIONS.itertuples(index=False):

        MODE = str(action.Activation_Mode)

        if MODE == "NONE":

            ACTIVATION = np.zeros(N_E)

        elif MODE == "ATR":

            ACTIVATION = np.full(

                N_E,

                float(action.Activation_Value)
            )

        elif MODE == "REWARD":

            ACTIVATION = (

                E["Target_Raw_ATR"].to_numpy()

                * float(action.Activation_Value)
            )

        elif MODE == "POINTS":

            ACTIVATION = (

                float(action.Activation_Value)

                / E["Reference_ATR15"].to_numpy()
            )

        else:

            raise ValueError(
                f"Unknown cover mode: {MODE}"
            )

        ACTION_ENABLED = MODE != "NONE"

        SAME_COVER_TYPE = (

            E["Cover_Enabled"].to_numpy(bool)

            == ACTION_ENABLED
        )

        DISTANCE = (

            np.abs(

                np.log(
                    E["Stop_Raw_ATR"].to_numpy()
                    / float(action.Stop_ATR)
                )
            )

            + np.abs(

                np.log(
                    E["Target_Raw_ATR"].to_numpy()
                    / float(action.Target_ATR)
                )
            )

            + np.abs(

                E["Cover_Activation_ATR"].to_numpy()

                - ACTIVATION
            )

            + np.abs(

                CANDIDATE_LOCK_FRACTION

                - float(action.Lock_Fraction)
            )
        )

        DISTANCE = np.where(

            SAME_COVER_TYPE,

            DISTANCE,

            np.inf
        )

        UPDATE = DISTANCE < BEST_DISTANCE

        BEST_DISTANCE[UPDATE] = DISTANCE[UPDATE]

        BEST_ACTION[UPDATE] = int(
            action.Action_ID
        )

    check_17F2(

        f"Fold {FOLD_ID}: cover mapping",

        (BEST_ACTION >= 0).all()

        and np.isfinite(BEST_DISTANCE).all()
    )

    E["Action_ID"] = BEST_ACTION

    E["Cover_Probe_Distance"] = BEST_DISTANCE

    E["Fit_Cover_Mean_ATR"] = COVER_MEANS[

        E["Cover_Group_ID"].to_numpy(int),

        BEST_ACTION
    ]

    CP = COVER_PRED_17F2.loc[

        COVER_PRED_17F2["Fold"].eq(FOLD_ID),

        [
            "Situation_Row",
            "Group_ID",
            "Action_ID",
            "GRU_Cover_Activated",
            "Baseline_Cover_Activated"
        ]

    ].rename(

        columns={
            "Group_ID": "Cover_Group_ID"
        }
    )

    E = E.merge(

        CP,

        on=[
            "Situation_Row",
            "Cover_Group_ID",
            "Action_ID"
        ],

        how="left",

        validate="many_to_one"
    )

    # No-cover activation is structurally zero.

    NO_COVER = ~E["Cover_Enabled"].astype(bool)

    E.loc[

        NO_COVER,

        [
            "GRU_Cover_Activated",
            "Baseline_Cover_Activated"
        ]

    ] = 0.0

    check_17F2(

        f"Fold {FOLD_ID}: cover prediction coverage",

        E[
            [
                "GRU_Cover_Activated",
                "Baseline_Cover_Activated"
            ]
        ].notna().all().all()
    )

    # --------------------------------------------------------
    # F. ORIGINAL EXECUTION REFERENCE
    # --------------------------------------------------------

    CONTROLS = E.loc[

        E["Is_Exact_Original_Control"],

        [
            "Signal_ID",
            "Predicted_Execution_Probability"
        ]

    ].rename(

        columns={

            "Predicted_Execution_Probability":

                "Original_Predicted_Execution"
        }
    )

    E = E.merge(

        CONTROLS,

        on="Signal_ID",

        how="left",

        validate="many_to_one"
    )

    check_17F2(

        f"Fold {FOLD_ID}: original control coverage",

        E["Original_Predicted_Execution"]
        .notna().all()
    )

    # --------------------------------------------------------
    # G. STATISTICAL JOINT SCORE
    # --------------------------------------------------------
    # The execution estimator already includes costs,
    # entry cancellations, stops, targets and cover.
    #
    # Therefore, the conditional target and cover
    # estimates must NOT be added as another full
    # expected return. That would double count them.
    #
    # Instead, use them as small ranking adjustments.
    #
    # No candidate is rejected for low fill probability.

    ATR = E["Reference_ATR15"].to_numpy(float)

    RISK = E["Candidate_Risk_Points"].to_numpy(float)

    REWARD = E["Candidate_Reward_Points"].to_numpy(float)

    FILL_PROB = (
        E["Predicted_Execution_Probability"]
        .to_numpy(float)
    )

    EXECUTION_LOSS = np.maximum(

        E["Original_Predicted_Execution"]
        .to_numpy(float)

        - FILL_PROB,

        0
    )

    TARGET_SUPPORT = (

        E["Target_Before_SL_Probability"]
        .to_numpy(float)

        * REWARD
    )

    TARGET_SUPPORT *= (

        E["Entry_Probe_Supported"]

        & E["Stop_Probe_Supported"]

        & E["Target_Probe_Supported"]

    ).to_numpy(float)

    COVER_SUPPORT = (

        E["Fit_Cover_Mean_ATR"].to_numpy(float)

        * ATR

        * np.exp(
            -E["Cover_Probe_Distance"].to_numpy()
        )
    )

    # Fixed development coefficients.
    # These are not fitted on evaluation outcomes.

    E["Execution_Preservation_Adjustment"] = (

        0.50 * RISK * EXECUTION_LOSS
    )

    E["Statistical_Score"] = (

        E["Predicted_Net_Points"]

        - E["Execution_Preservation_Adjustment"]

        + 0.05 * FILL_PROB * TARGET_SUPPORT

        + 0.10 * FILL_PROB * COVER_SUPPORT
    )

    # --------------------------------------------------------
    # H. GRU-ASSISTED JOINT SCORE
    # --------------------------------------------------------
    # Use differences from statistical predictions,
    # not absolute GRU predictions as direct profit.
    #
    # This is a bounded experimental ranking adjustment.

    ENTRY_SUPPORT = (

        E["Entry_Probe_Supported"]
        .to_numpy(float)
    )

    STOP_SUPPORT = (

        E["Entry_Probe_Supported"]

        & E["Stop_Probe_Supported"]

    ).to_numpy(float)

    MISSED_ADJUSTMENT = (

        E["Baseline_Missed"]

        - E["GRU_Missed"]

    ).to_numpy(float) * REWARD

    FAVOURABLE_ADJUSTMENT = (

        E["GRU_MFE_ATR"]

        - E["Baseline_MFE_ATR"]

    ).to_numpy(float) * ATR

    ADVERSE_ADJUSTMENT = (

        E["Baseline_MAE_ATR"]

        - E["GRU_MAE_ATR"]

    ).to_numpy(float) * ATR

    STOP_ADJUSTMENT = (

        E["Baseline_SL_Before_300"]

        - E["GRU_sl_before_move"]

    ).to_numpy(float) * RISK

    COVER_ADJUSTMENT = (

        E["GRU_Cover_Activated"]

        - E["Baseline_Cover_Activated"]

    ).to_numpy(float)

    COVER_ADJUSTMENT = (
        COVER_ADJUSTMENT
        * COVER_SUPPORT
        * ENTRY_SUPPORT
    )

    RAW_GRU_ADJUSTMENT = (

        0.10 * MISSED_ADJUSTMENT * ENTRY_SUPPORT

        + 0.05 * FAVOURABLE_ADJUSTMENT
        * ENTRY_SUPPORT

        + 0.05 * ADVERSE_ADJUSTMENT
        * ENTRY_SUPPORT

        + 0.10 * STOP_ADJUSTMENT
        * STOP_SUPPORT

        + 0.10 * COVER_ADJUSTMENT
    )

    # Prevent weak individual learning predictions
    # from dominating the direct economic estimator.

    E["GRU_Adjustment_Points"] = np.clip(

        RAW_GRU_ADJUSTMENT,

        -0.10 * RISK,

        0.10 * RISK
    )

    E["GRU_Assisted_Score"] = (

        E["Statistical_Score"]

        + E["GRU_Adjustment_Points"]
    )

    check_17F2(

        f"Fold {FOLD_ID}: finite joint scores",

        np.isfinite(

            E[
                [
                    "Statistical_Score",
                    "GRU_Assisted_Score"
                ]
            ].to_numpy()

        ).all()
    )

    # --------------------------------------------------------
    # I. SELECT ONE SETUP PER SIGNAL PER RESEARCH ARM
    # --------------------------------------------------------

    ORIGINAL_ARM = E.loc[

        E["Is_Exact_Original_Control"]

    ].copy()

    ORIGINAL_ARM["Arm"] = "ORIGINAL_CONTROL"

    def select_arm_17F2(data, score, arm):

        selected = (

            data.sort_values(

                [
                    "Signal_ID",
                    score,
                    "Predicted_Execution_Probability",
                    "Is_Exact_Original_Control",
                    "Candidate_ID"
                ],

                ascending=[
                    True,
                    False,
                    False,
                    False,
                    True
                ]
            )

            .drop_duplicates(

                "Signal_ID",

                keep="first"
            )

            .copy()
        )

        selected["Arm"] = arm

        return selected

    STAT_ARM = select_arm_17F2(

        E,

        "Statistical_Score",

        "STATISTICAL_SETUP"
    )

    GRU_ARM = select_arm_17F2(

        E,

        "GRU_Assisted_Score",

        "GRU_ASSISTED_SETUP"
    )

    SELECTED = pd.concat(

        [
            ORIGINAL_ARM,
            STAT_ARM,
            GRU_ARM
        ],

        ignore_index=True
    )

    EXPECTED_SIGNALS = E["Signal_ID"].nunique()

    check_17F2(

        f"Fold {FOLD_ID}: opportunity preservation",

        len(SELECTED) == 3 * EXPECTED_SIGNALS

        and not SELECTED.duplicated(

            ["Arm", "Signal_ID"]

        ).any()
    )

    check_17F2(

        f"Fold {FOLD_ID}: identical signal populations",

        set(ORIGINAL_ARM["Signal_ID"])

        == set(STAT_ARM["Signal_ID"])

        == set(GRU_ARM["Signal_ID"])
    )

    SELECTED["Evaluation_Outcome_Used"] = False

    SELECTED["Additional_NO_TRADE_Gate"] = False

    SELECTED["DL_Direction_Override"] = False

    SELECTED["Trade_Authorized"] = False

    SELECTED["Alternative_Selected"] = (

        ~SELECTED["Is_Exact_Original_Control"]
    )

    SELECTED_17F2.append(SELECTED)

    for arm, group in SELECTED.groupby("Arm"):

        FOLD_SUMMARY_17F2.append({

            "Fold": FOLD_ID,

            "Arm": arm,

            "Opportunities": len(group),

            "Customized_Setups": int(

                group["Alternative_Selected"].sum()
            ),

            "Mean_Predicted_Net_Points": float(

                group["Predicted_Net_Points"].mean()
            ),

            "Mean_Predicted_Execution": float(

                group[
                    "Predicted_Execution_Probability"
                ].mean()
            ),

            "Mean_Risk_Points": float(

                group["Candidate_Risk_Points"].mean()
            ),

            "Mean_Reward_Points": float(

                group["Candidate_Reward_Points"].mean()
            ),

            "Reward_300_Plus_Pct": float(

                100 * group[
                    "Candidate_Reward_Points"
                ].ge(300).mean()
            ),

            "Cover_Enabled_Pct": float(

                100 * group["Cover_Enabled"].mean()
            )
        })

    save_17F2(

        {

            "Net_Model": NET_MODEL,

            "Fill_Model": FILL_MODEL,

            "Feature_Names": list(X_17F2.columns),

            "Fit_Indices": FIT_ROWS,

            "Evaluation_Indices": EVAL_ROWS,

            "Evaluation_Outcomes_Used": False
        },

        f"Fold_{FOLD_ID}_Economic_Estimators.joblib"
    )

    print(

        f"Fold {FOLD_ID} completed:",

        EXPECTED_SIGNALS,

        "opportunities per arm"
    )


# ============================================================
# 11. CONSOLIDATE SELECTED SETUPS
# ============================================================

FINAL_17F2 = pd.concat(

    SELECTED_17F2,

    ignore_index=True
)

SUMMARY_17F2 = pd.DataFrame(

    FOLD_SUMMARY_17F2
)

check_17F2(

    "Unique consolidated research decisions",

    not FINAL_17F2.duplicated(

        ["Arm", "Signal_ID"]

    ).any()
)

check_17F2(

    "Equal opportunities across all arms",

    FINAL_17F2.groupby("Arm")[
        "Signal_ID"
    ].nunique().nunique() == 1
)

check_17F2(

    "Final original risk cap",

    (

        FINAL_17F2["Candidate_Risk_Points"]

        <= FINAL_17F2["Original_Risk"] + 1e-6

    ).all()
)

check_17F2(

    "No evaluation outcome used for selection",

    not FINAL_17F2[
        "Evaluation_Outcome_Used"
    ].any()
)

check_17F2(

    "No additional NO_TRADE gate",

    not FINAL_17F2[
        "Additional_NO_TRADE_Gate"
    ].any()
)

check_17F2(

    "No DL direction override",

    not FINAL_17F2[
        "DL_Direction_Override"
    ].any()
)

check_17F2(

    "No production trade authorized",

    not FINAL_17F2[
        "Trade_Authorized"
    ].any()
)


# ============================================================
# 12. VERIFY ORIGINAL DIRECTION AND STRATEGY
# ============================================================

REFERENCE_17F2 = ORIGINAL_17F2[

    [
        "Signal_ID",
        "Original_Direction",
        "Strategy"
    ]

].rename(

    columns={

        "Original_Direction":
            "Reference_Direction",

        "Strategy":
            "Reference_Strategy"
    }
)

VERIFY_17F2 = FINAL_17F2.merge(

    REFERENCE_17F2,

    on="Signal_ID",

    how="left",

    validate="many_to_one"
)

check_17F2(

    "Original ML direction unchanged",

    VERIFY_17F2["Original_Direction"]

    .eq(
        VERIFY_17F2["Reference_Direction"]
    ).all()
)

check_17F2(

    "Original strategy unchanged",

    VERIFY_17F2["Strategy"]

    .eq(
        VERIFY_17F2["Reference_Strategy"]
    ).all()
)


# ============================================================
# 13. DISPLAY JOINT OPTIMIZATION RESULTS
# ============================================================

print("\n--- FOLD-WISE JOINT SETUP SUMMARY ---")

print(

    SUMMARY_17F2.round(4)

    .to_string(index=False)
)

OVERALL_17F2 = (

    FINAL_17F2.groupby("Arm")

    .agg(

        Opportunities=(
            "Signal_ID", "size"
        ),

        Customized_Setups=(
            "Alternative_Selected", "sum"
        ),

        Mean_Predicted_Net_Points=(
            "Predicted_Net_Points", "mean"
        ),

        Mean_Predicted_Execution=(
            "Predicted_Execution_Probability", "mean"
        ),

        Mean_Risk_Points=(
            "Candidate_Risk_Points", "mean"
        ),

        Mean_Reward_Points=(
            "Candidate_Reward_Points", "mean"
        ),

        Mean_Gross_RR=(
            "Candidate_Gross_RR", "mean"
        ),

        Cover_Enabled_Pct=(
            "Cover_Enabled",
            lambda x: 100 * x.mean()
        )
    )

    .reset_index()
)

print("\n--- OVERALL JOINT SETUP SUMMARY ---")

print(

    OVERALL_17F2.round(4)

    .to_string(index=False)
)

STAT_IDS = FINAL_17F2.loc[

    FINAL_17F2["Arm"].eq(
        "STATISTICAL_SETUP"
    )

].set_index("Signal_ID")["Candidate_ID"]

GRU_IDS = FINAL_17F2.loc[

    FINAL_17F2["Arm"].eq(
        "GRU_ASSISTED_SETUP"
    )

].set_index("Signal_ID")["Candidate_ID"]

GRU_CHANGED = int(

    STAT_IDS.ne(

        GRU_IDS.reindex(STAT_IDS.index)

    ).sum()
)

print(

    "\nSetups changed by GRU assistance:",

    GRU_CHANGED
)


# ============================================================
# 14. FREEZE JOINT RESEARCH CONTRACT
# ============================================================

CONTRACT_17F2 = {

    "Partition": "TRAIN",

    "Stage": 5,

    "Total_Stages": 8,

    "Stage5_Completed": False,

    "Research_Arms": [

        "ORIGINAL_CONTROL",

        "STATISTICAL_SETUP",

        "GRU_ASSISTED_SETUP"
    ],

    "Original_Direction_Preserved": True,

    "Original_Strategy_Preserved": True,

    "Original_Risk_Maximum_Planned": True,

    "Reward_300_Preferred_Not_Mandatory": True,

    "Fixed_RR_Required": False,

    "Dynamic_Cover": True,

    "Additional_NO_TRADE_Gate": False,

    "DL_Direction_Override": False,

    "Original_Models_Modified": False,

    "Original_Strategies_Modified": False,

    "Original_DL_Weights_Modified": False,

    "Fit_Only_Economic_Estimators": True,

    "New_Research_Estimators_Trained": 6,

    "Individual_GRU_Retraining": False,

    "Evaluation_Outcomes_Used_For_Selection": False,

    "Learning_Probe_Mapping_Is_Approximate": True,

    "Joint_Score_Is_Experimental": True,

    "Score_Coefficients": {

        "Execution_Preservation": 0.50,

        "Target_Support": 0.05,

        "Cover_Support": 0.10,

        "GRU_Missed_Move": 0.10,

        "GRU_Favourable_Excursion": 0.05,

        "GRU_Adverse_Excursion": 0.05,

        "GRU_Stop_Before_Move": 0.10,

        "GRU_Cover_Activation": 0.10,

        "Maximum_GRU_Adjustment_Risk_Fraction": 0.10
    },

    "Maximum_Execution_Horizon_Bars": 48,

    "Opportunity_Population_Preserved": True,

    "Actual_Execution_Count_Validated": False,

    "No_Forced_Fills": True,

    "Portfolio_Replay_Required": True,

    "Final_Model_Selected": False,

    "Protected_Partitions_Accessed": False,

    "Profitability_Verified": False,

    "Economic_Approval": False,

    "Production_Integration_Authorized": False
}


# ============================================================
# 15. SAVE PERMANENT ARTIFACTS
# ============================================================

save_17F2(

    FINAL_17F2,

    "V3_TRAIN_Joint_Selected_Setups.joblib"
)

save_17F2(

    SUMMARY_17F2,

    "Joint_Fold_Setup_Summary.csv"
)

save_17F2(

    OVERALL_17F2,

    "Joint_Overall_Setup_Summary.csv"
)

save_17F2(

    CONTRACT_17F2,

    "Joint_Setup_Optimization_Contract.json"
)

save_17F2(

    pd.DataFrame(AUDIT_17F2),

    "Joint_Optimization_Validation.csv"
)

TAKEAWAY_17F2 = {

    "Research_Arms": 3,

    "Opportunities_Per_Arm": int(

        FINAL_17F2.groupby("Arm")

        .size().iloc[0]
    ),

    "Total_Selected_Setups": len(FINAL_17F2),

    "GRU_Changed_Setups": GRU_CHANGED,

    "Actual_Portfolio_Profitability_Verified": False,

    "Economic_Approval": False
}

save_17F2(

    TAKEAWAY_17F2,

    "Joint_Optimization_Takeaway.json"
)


# ============================================================
# 16. PERMANENT CHECKPOINT
# ============================================================

CHECKPOINT_17F2 = {

    "Cell17F2_Passed": True,

    "Partition": "TRAIN",

    "Stage": 5,

    "Total_Stages": 8,

    "Stage1_Completed": True,

    "Stage2_Completed": True,

    "Stage3_Completed": True,

    "Stage4_Completed": True,

    "Stage5_Completed": False,

    "Joint_Optimization_Completed": True,

    "Portfolio_Validation_Completed": False,

    "Final_Model_Selected": False,

    "Economic_Approval": False,

    "Production_Integration_Authorized": False,

    "Validation_Checks": len(AUDIT_17F2),

    "Research_Contract": CONTRACT_17F2,

    "Run_Directory": str(

        RUN_17F2.relative_to(ROOT_17F2)
    ),

    "Artifacts": ARTIFACTS_17F2
}

CHECKPOINT_PATH_17F2 = (

    CONFIG_17F2

    / "Cell17F2_Checkpoint_Manifest.json"
)

TEMP_17F2 = CHECKPOINT_PATH_17F2.with_suffix(
    ".tmp"
)

TEMP_17F2.write_text(

    json.dumps(

        CHECKPOINT_17F2,

        indent=2,

        default=str
    ),

    encoding="utf-8"
)

TEMP_17F2.replace(CHECKPOINT_PATH_17F2)


# ============================================================
# 17. FINAL RESULT
# ============================================================

print("\n" + "=" * 75)

print("CELL 17F.2 — FINAL RESULT")

print("=" * 75)

print("Technical execution: PASSED")

print(

    "Validation checks:",

    f"{sum(x['Passed'] for x in AUDIT_17F2)}"

    f"/{len(AUDIT_17F2)}"
)

print("Research arms: 3")

print(

    "Opportunities per arm:",

    TAKEAWAY_17F2["Opportunities_Per_Arm"]
)

print(

    "Total selected setups:",

    len(FINAL_17F2)
)

print(

    "Setups changed by GRU assistance:",

    GRU_CHANGED
)

print("New research estimators: 6")

print("Original models modified: NO")

print("Original strategies modified: NO")

print("Original DL weights modified: NO")

print("Additional NO_TRADE gate: NO")

print("DL direction override: NO")

print("Fixed risk-reward imposed: NO")

print("Original risk cap preserved: YES")

print("Opportunity population preserved: YES")

print("Actual execution retention verified: NO")

print("Portfolio profitability verified: NO")

print("Economic approval: NO")

print("Artifacts saved:", len(ARTIFACTS_17F2))

print(

    "Runtime seconds:",

    round(
        time.perf_counter() - START_17F2,
        2
    )
)

print(

    "\nNEXT: Cell 17G — "

    "Joint Setup Portfolio Profitability Validation."
)

print("=" * 75)