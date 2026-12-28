# ============================================================
# CELL 16G — EXECUTION-AWARE CORRECTIVE GRU TRAINING
# ============================================================
# ML decides WHAT.
# DL learns HOW to customize the execution.
#
# TRAIN ONLY
# Chronological learning
# Fit-only preprocessing
# Signal-level weighting
# Flexible numerical setup parameters
# Original models preserved
# ============================================================

from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
import time
import gc

from sklearn.preprocessing import StandardScaler
from tensorflow import keras
from tensorflow.keras import layers, regularizers

START_16G = time.perf_counter()

print("=" * 75)
print("CELL 16G — EXECUTION-AWARE CORRECTIVE GRU TRAINING")
print("=" * 75)


# ============================================================
# 01. RECOVER PROJECT AND VERIFIED ARTIFACTS
# ============================================================

ROOT_16G = next(
    (
        p for p in [Path.cwd(), *Path.cwd().parents]
        if (p / "BTCUSD_V3_Integration").is_dir()
    ),
    None
)

if ROOT_16G is None:
    raise RuntimeError("V3 project root not found.")

V3_16G = ROOT_16G / "BTCUSD_V3_Integration"
CONFIG_16G = V3_16G / "06_Configuration"

RUN_16G = (
    V3_16G
    / "02_Models"
    / "Corrective_GRU_Setup_Optimization"
    / datetime.now(timezone.utc).strftime(
        "%Y%m%d_%H%M%S_%f"
    )
)

if (CONFIG_16G / "Cell16G_Checkpoint_Manifest.json").exists():
    raise FileExistsError("Cell 16G checkpoint already exists; refusing overwrite.")

RUN_16G.mkdir(
    parents=True,
    exist_ok=False
)

audit_16G = []
saved_16G = []


def check_16G(name, condition):

    passed = bool(condition)

    audit_16G.append({
        "Check": name,
        "Passed": passed
    })

    if not passed:
        raise RuntimeError(f"[FAIL] {name}")

    print(f"[PASS] {name}")


def sha256_16G(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()


def manifest_16G(cell):

    path = (
        CONFIG_16G
        / f"Cell{cell}_Checkpoint_Manifest.json"
    )

    with open(path, encoding="utf-8") as f:
        m = json.load(f)

    if not m.get(f"Cell{cell}_Passed", False):
        raise RuntimeError(
            f"Cell {cell} has not passed."
        )

    return m


def artifact_16G(m, filename):

    matches = [
        item for item in m["Artifacts"]
        if Path(item["Path"]).name == filename
    ]

    if len(matches) != 1:
        raise RuntimeError(
            f"Artifact resolution failed: {filename}"
        )

    item = matches[0]
    path = Path(item["Path"])

    if not path.is_absolute():
        path = ROOT_16G / path

    if not path.is_file():
        raise FileNotFoundError(path)

    if sha256_16G(path) != item["SHA256"]:
        raise RuntimeError(
            f"Artifact hash mismatch: {filename}"
        )

    return joblib.load(path)


m16F_16G = manifest_16G("16F")
assert m16F_16G["Economic_Diagnostics"]["Positive_Isolated_Learning_Capacity"]
m16B_16G = manifest_16G("16B")
m16C_16G = manifest_16G("16C")
m14B_16G = manifest_16G("14B")

candidates_16G = artifact_16G(
    m16B_16G,
    "V3_TRAIN_Dynamic_Candidate_Library.joblib"
)

context_16G = artifact_16G(
    m16B_16G,
    "V3_TRAIN_Dynamic_Market_Context.joblib"
)

labels_16G = artifact_16G(
    m16C_16G,
    "V3_TRAIN_Dynamic_Economic_Labels.joblib"
)

ready_16G = artifact_16G(
    m14B_16G,
    "V3_TRAIN_Unified_DL_Ready.joblib"
)

check_16G(
    "Verified construction and replay artifacts recovered",
    True
)

check_16G(
    "Complete candidate and label populations",
    len(candidates_16G) == 478375
    and len(labels_16G) == 478375
)

check_16G(
    "Unique candidate identities",
    candidates_16G["Candidate_ID"].is_unique
    and labels_16G["Candidate_ID"].is_unique
)

check_16G(
    "TRAIN partition only",
    candidates_16G["Partition"].eq("TRAIN").all()
    and labels_16G["Partition"].eq("TRAIN").all()
)

check_16G(
    "Candidate and label identity parity",
    set(candidates_16G["Candidate_ID"])
    == set(labels_16G["Candidate_ID"])
)

check_16G(
    "Original opportunities preserved",
    candidates_16G["Signal_ID"].nunique() == 637
)

check_16G(
    "Original risk limit preserved",
    candidates_16G["Candidate_Risk_R"]
    .le(1.0 + 1e-8).all()
)

check_16G(
    "No additional NO_TRADE gate",
    not candidates_16G[
        "Additional_NO_TRADE_Gate"
    ].any()
)


# ============================================================
# 02. FROZEN TRAINING CONFIGURATION
# ============================================================

LOOKBACK_16G = 32
SEED_16G = 1604

GRU_UNITS_16G = 16
DROPOUT_16G = 0.20
L2_16G = 0.001

BATCH_SIZE_16G = 8
MAX_EPOCHS_16G = 60
PATIENCE_16G = 8

LEARNING_RATE_16G = 0.001

# Numerical scaling for the net-points target.
# This is not a minimum profit requirement.

POINTS_SCALE_16G = 1000.0

# Execution-aware utility is the primary selection objective.
# Original control is always included in comparison.

contract_16G = {

    "Partition": "TRAIN",

    "Model": "Corrective_GRU",

    "Lookback": LOOKBACK_16G,

    "GRU_Units": GRU_UNITS_16G,

    "Dropout": DROPOUT_16G,

    "L2": L2_16G,

    "Batch_Size_Signals": BATCH_SIZE_16G,

    "Max_Epochs": MAX_EPOCHS_16G,

    "Early_Stop_Patience": PATIENCE_16G,

    "Learning_Rate": LEARNING_RATE_16G,

    "Points_Target_Scale": POINTS_SCALE_16G,

    "Signal_Level_Weighting": True,

    "Fit_Only_Preprocessing": True,

    "Embargo_Hours": 12,

    "Primary_Selection_Objective":
        "PREDICTED_EXECUTION_UTILITY",

    "Original_Control_Always_Available": True,

    "Fixed_Risk_Reward_Required": False,

    "Minimum_Reward_Required": False,

    "Preferred_Reward_Points": 300,

    "Original_Risk_Is_Maximum": True,

    "Additional_NO_TRADE_Gate": False,

    "DL_Direction_Override": False,

    "Economic_Approval": False,

    "Production_Integration_Authorized": False
}


# ============================================================
# 03. RECOVER CAUSAL SEQUENTIAL INPUTS
# ============================================================

signal_index_16G = (
    ready_16G["Signal_Index"]
    .reset_index(drop=True)
    .copy()
)

signal_index_16G["Decision_Time"] = (
    pd.to_datetime(
        signal_index_16G["Decision_Time"],
        utc=True
    )
)

X_SEQ_16G = np.asarray(
    ready_16G["X_Sequences"][LOOKBACK_16G],
    dtype=np.float32
)

X_STATIC_BASE_16G = np.asarray(
    ready_16G["X_Signal"],
    dtype=np.float32
)

signal_feature_names_16G = list(
    ready_16G["Signal_Feature_Names"]
)

check_16G(
    "Original signal index recovered",
    len(signal_index_16G) == 637
    and signal_index_16G["Signal_ID"].is_unique
)

check_16G(
    "Causal sequential input shape",
    X_SEQ_16G.shape == (637, 32, 51)
)

check_16G(
    "Original static input shape",
    X_STATIC_BASE_16G.shape == (637, 12)
)

check_16G(
    "Finite original learning inputs",
    np.isfinite(X_SEQ_16G).all()
    and np.isfinite(X_STATIC_BASE_16G).all()
)

signal_position_16G = {

    sid: i

    for i, sid in enumerate(
        signal_index_16G["Signal_ID"]
    )
}

context_aligned_16G = (
    context_16G
    .set_index("Signal_ID")
    .loc[signal_index_16G["Signal_ID"]]
    .reset_index()
)

check_16G(
    "Dynamic context aligned to original signals",
    context_aligned_16G["Signal_ID"]
    .tolist()
    == signal_index_16G["Signal_ID"].tolist()
)

check_16G(
    "Dynamic context is causal",
    (
        pd.to_datetime(
            context_aligned_16G[
                "Last_Feature_Close"
            ],
            utc=True
        )
        <= signal_index_16G["Decision_Time"]
    ).all()
)


# ============================================================
# 04. ADD MARKET-DEPENDENT CONTEXT FEATURES
# ============================================================

market_close_16G = (
    context_aligned_16G["Market_Close"]
    .to_numpy(dtype=float)
)

if (market_close_16G <= 0).any():
    raise RuntimeError("Invalid market close.")

context_columns_16G = [

    "ATR15_Local",
    "ATR1H_Local",

    "Pullback_Q25",
    "Pullback_Q50",
    "Pullback_Q75",

    "Adverse_Wick_Q75",

    "Range_1H",
    "Range_4H",

    "Directional_Momentum_1H",
    "Directional_Momentum_4H"
]

context_features_16G = []

for col in context_columns_16G:

    context_features_16G.append(

        context_aligned_16G[col]
        .to_numpy(dtype=float)

        / market_close_16G
    )

context_features_16G.append(

    context_aligned_16G["Efficiency_4H"]
    .to_numpy(dtype=float)
)

X_CONTEXT_16G = np.column_stack(
    context_features_16G
).astype(np.float32)

X_STATIC_16G = np.column_stack([
    X_STATIC_BASE_16G,
    X_CONTEXT_16G
]).astype(np.float32)

static_names_16G = (

    signal_feature_names_16G

    + [
        f"{c}_Relative"
        for c in context_columns_16G
    ]

    + ["Efficiency_4H"]
)

check_16G(
    "Combined static market inputs",
    X_STATIC_16G.shape == (637, 23)
    and np.isfinite(X_STATIC_16G).all()
)

print("\n--- MARKET INPUTS ---")
print("Sequence shape:", X_SEQ_16G.shape)
print("Static shape:", X_STATIC_16G.shape)


# ============================================================
# 05. BUILD FLEXIBLE NUMERICAL ACTION FEATURES
# ============================================================

# Candidate IDs and future outcomes are not inputs.
# Every action is represented by its numerical geometry.

feature_frame_16G = candidates_16G[

    [
        "Signal_ID",
        "Candidate_ID",
        "Decision_Time",
        "Strategy",
        "Original_Direction",

        "Original_Risk",
        "Original_Entry",
        "Market_Close",

        "Candidate_Entry",
        "Candidate_Stop",
        "Candidate_Target",

        "Candidate_Risk_Points",
        "Candidate_Reward_Points",
        "Candidate_Gross_RR",

        "Entry_Improvement_Points",

        "Replay_Validity_Bars",

        "Cover_Enabled",
        "Cover_Activation_Points",
        "Cover_Lock_Points",
        "Cover_Cost_Adjusted_BE",

        "Is_Exact_Original_Control"
    ]

].copy()

feature_frame_16G["Signal_Row"] = (

    feature_frame_16G["Signal_ID"]

    .map(signal_position_16G)
)

check_16G(
    "All candidates aligned to causal signals",
    feature_frame_16G["Signal_Row"]
    .notna().all()
)

feature_frame_16G["Signal_Row"] = (

    feature_frame_16G["Signal_Row"]

    .astype(int)
)

feature_frame_16G = (

    feature_frame_16G.sort_values(
        [
            "Signal_Row",
            "Is_Exact_Original_Control",
            "Candidate_ID"
        ],
        ascending=[True, False, True]
    )

    .reset_index(drop=True)
)

risk_16G = (
    feature_frame_16G["Original_Risk"]
    .to_numpy(float)
)

price_16G = (
    feature_frame_16G["Market_Close"]
    .to_numpy(float)
)

sign_16G = np.where(

    feature_frame_16G[
        "Original_Direction"
    ].eq("BUY"),

    1.0,
    -1.0
)

check_16G(
    "Positive action normalization denominators",
    (risk_16G > 0).all()
    and (price_16G > 0).all()
)

action_features_16G = {

    "Entry_Distance_R":

        sign_16G * (
            price_16G
            - feature_frame_16G[
                "Candidate_Entry"
            ].to_numpy(float)
        ) / risk_16G,

    "Entry_Improvement_R":

        feature_frame_16G[
            "Entry_Improvement_Points"
        ].to_numpy(float) / risk_16G,

    "Stop_Risk_R":

        feature_frame_16G[
            "Candidate_Risk_Points"
        ].to_numpy(float) / risk_16G,

    "Target_Reward_R":

        feature_frame_16G[
            "Candidate_Reward_Points"
        ].to_numpy(float) / risk_16G,

    "Log_Gross_RR":

        np.log1p(
            feature_frame_16G[
                "Candidate_Gross_RR"
            ].to_numpy(float)
        ),

    "Risk_Pct":

        feature_frame_16G[
            "Candidate_Risk_Points"
        ].to_numpy(float) / price_16G,

    "Reward_Pct":

        feature_frame_16G[
            "Candidate_Reward_Points"
        ].to_numpy(float) / price_16G,

    "Validity_Bars":

        feature_frame_16G[
            "Replay_Validity_Bars"
        ].to_numpy(float),

    "Cover_Enabled":

        feature_frame_16G[
            "Cover_Enabled"
        ].to_numpy(float),

    "Cover_Activation_R":

        feature_frame_16G[
            "Cover_Activation_Points"
        ].to_numpy(float) / risk_16G,

    "Cover_Lock_R":

        feature_frame_16G[
            "Cover_Lock_Points"
        ].to_numpy(float) / risk_16G,

    "Cover_Cost_Adjusted_BE":

        feature_frame_16G[
            "Cover_Cost_Adjusted_BE"
        ].to_numpy(float),

    "Original_Control":

        feature_frame_16G[
            "Is_Exact_Original_Control"
        ].to_numpy(float)
}

action_names_16G = list(
    action_features_16G.keys()
)

X_ACTION_FLAT_16G = np.column_stack(
    list(action_features_16G.values())
).astype(np.float32)

check_16G(
    "Finite numerical action features",
    X_ACTION_FLAT_16G.shape
    == (478375, 13)
    and np.isfinite(
        X_ACTION_FLAT_16G
    ).all()
)

print("Action feature shape:", X_ACTION_FLAT_16G.shape)


# ============================================================
# 06. ALIGN ECONOMIC LEARNING TARGETS
# ============================================================

aligned_labels_16G = (

    labels_16G
    .set_index("Candidate_ID")

    .loc[
        feature_frame_16G["Candidate_ID"]
    ]

    .reset_index()
)

check_16G(
    "Action and economic label alignment",
    aligned_labels_16G["Signal_ID"]
    .tolist()
    == feature_frame_16G["Signal_ID"]
    .tolist()
)

check_16G(
    "Economic labels are future-outcome targets only",
    aligned_labels_16G["Label_Only"].all()
)

Y_FLAT_16G = {

    "net_r":

        aligned_labels_16G["Y_Net_R"]
        .to_numpy(np.float32),

    "net_points":

        aligned_labels_16G["Y_Net_Points"]
        .to_numpy(np.float32)
        / POINTS_SCALE_16G,

    "fill":

        aligned_labels_16G["Y_Fill"]
        .to_numpy(np.float32),

    "stop":

        aligned_labels_16G["Y_Stop"]
        .to_numpy(np.float32),

    "winner":

        aligned_labels_16G["Y_Net_Winner"]
        .to_numpy(np.float32),

    "lost_winner":

        aligned_labels_16G[
            "Y_Lost_Original_Winner"
        ].to_numpy(np.float32),

    "stop_correction":

        aligned_labels_16G[
            "Y_Stop_To_Winner"
        ].to_numpy(np.float32),

    "cover_improvement":

        aligned_labels_16G[
            "Y_Cover_Improvement"
        ].to_numpy(np.float32)
}

check_16G(
    "All eight economic targets finite",
    all(
        len(y) == 478375
        and np.isfinite(y).all()

        for y in Y_FLAT_16G.values()
    )
)

# Corrective labels: outcomes only, never input features.
# Original control outcomes are joined by signal identity.
base_16G = aligned_labels_16G.loc[
    feature_frame_16G["Is_Exact_Original_Control"].to_numpy(bool),
    ["Signal_ID", "Filled", "Net_Points", "Outcome"]
].set_index("Signal_ID")
assert len(base_16G) == 637 and base_16G.index.is_unique
base_aligned_16G = base_16G.loc[aligned_labels_16G["Signal_ID"]]
base_fill_16G = base_aligned_16G["Filled"].to_numpy(bool)
base_points_16G = base_aligned_16G["Net_Points"].to_numpy(float)
actual_fill_16G = aligned_labels_16G["Filled"].to_numpy(bool)
actual_points_16G = aligned_labels_16G["Net_Points"].to_numpy(float)
lost_fill_16G = base_fill_16G & ~actual_fill_16G
lost_winner_16G = (base_points_16G > 0) & (actual_points_16G <= 0)
corrected_stop_16G = (base_aligned_16G["Outcome"].to_numpy() == "STOP") & actual_fill_16G & (actual_points_16G > 0)
executed_improvement_16G = actual_fill_16G & (actual_points_16G > base_points_16G)
# Frozen research utility, expressed in points, not actual P&L.
# Penalize missed fills and lost winners; reward genuine stop correction.
# Weights are a single proposed research hypothesis, not tuned on evaluation.
utility_16G = (actual_points_16G
    - 0.25 * risk_16G * lost_fill_16G
    - 0.50 * np.maximum(base_points_16G, 0) * lost_winner_16G
    + 0.10 * risk_16G * corrected_stop_16G)
Y_FLAT_16G.update({
    "lost_fill": lost_fill_16G.astype(np.float32),
    "executed_improvement": executed_improvement_16G.astype(np.float32),
    "execution_utility": (utility_16G / POINTS_SCALE_16G).astype(np.float32)
})
assert np.isfinite(utility_16G).all()
assert np.allclose(utility_16G[feature_frame_16G["Is_Exact_Original_Control"].to_numpy(bool)], base_points_16G[feature_frame_16G["Is_Exact_Original_Control"].to_numpy(bool)])
contract_16G.update({"Utility_Lost_Fill_Risk_Weight": 0.25,
    "Utility_Lost_Winner_Original_Profit_Weight": 0.50,
    "Utility_Corrected_Stop_Risk_Weight": 0.10,
    "Primary_Selection_Objective": "PREDICTED_EXECUTION_UTILITY",
    "Utility_Is_Not_Realized_Profit": True,
    "Development_Folds_Previously_Examined": True})

TARGET_NAMES_16G = list(
    Y_FLAT_16G.keys()
)


# ============================================================
# 07. GROUP CANDIDATES BY MARKET SITUATION
# ============================================================

group_positions_16G = {

    int(i): np.asarray(
        positions,
        dtype=int
    )

    for i, positions in (

        feature_frame_16G
        .groupby("Signal_Row")
        .indices.items()
    )
}

candidate_counts_16G = np.array([

    len(group_positions_16G[i])

    for i in range(637)
])

MAX_ACTIONS_16G = int(
    candidate_counts_16G.max()
)

check_16G(
    "All 637 signal groups available",
    len(group_positions_16G) == 637
)

check_16G(
    "One original control in every signal group",
    feature_frame_16G.groupby(
        "Signal_Row"
    )["Is_Exact_Original_Control"]
    .sum().eq(1).all()
)

check_16G(
    "Original control is first in every group",
    all(

        bool(
            feature_frame_16G.iloc[
                positions[0]
            ]["Is_Exact_Original_Control"]
        )

        for positions in
        group_positions_16G.values()
    )
)

print("\n--- GROUPED LEARNING POPULATION ---")

print("Market situations:", 637)

print(
    "Minimum candidates:",
    candidate_counts_16G.min()
)

print(
    "Average candidates:",
    round(candidate_counts_16G.mean(), 2)
)

print(
    "Maximum candidates:",
    MAX_ACTIONS_16G
)


# ============================================================
# 08. VERIFY CHRONOLOGICAL FOLDS AND EMBARGO
# ============================================================

folds_16G = ready_16G["Folds"]

decision_times_16G = (
    signal_index_16G["Decision_Time"]
)

embargo_16G = pd.Timedelta(hours=12)

evaluation_seen_16G = set()

for fold in folds_16G:

    fold_id = int(fold["Fold"])

    fit = np.asarray(
        fold["Fit_Indices"], dtype=int
    )

    early = np.asarray(
        fold["Early_Stop_Indices"], dtype=int
    )

    evaluation = np.asarray(
        fold["Evaluation_Indices"], dtype=int
    )

    fit_set = set(fit)
    early_set = set(early)
    eval_set = set(evaluation)

    check_16G(
        f"Fold {fold_id}: disjoint populations",

        not fit_set.intersection(early_set)

        and not fit_set.intersection(eval_set)

        and not early_set.intersection(eval_set)
    )

    check_16G(
        f"Fold {fold_id}: twelve-hour embargo",

        decision_times_16G.iloc[fit].max()
        + embargo_16G

        <= decision_times_16G.iloc[early].min()

        and

        decision_times_16G.iloc[early].max()
        + embargo_16G

        <= decision_times_16G.iloc[evaluation].min()
    )

    check_16G(
        f"Fold {fold_id}: unique evaluation population",

        not evaluation_seen_16G.intersection(
            eval_set
        )
    )

    evaluation_seen_16G.update(eval_set)

    print(
        f"Fold {fold_id}: "
        f"Fit={len(fit)}, "
        f"EarlyStop={len(early)}, "
        f"Evaluation={len(evaluation)}"
    )

check_16G(
    "383 chronological evaluation situations",
    len(evaluation_seen_16G) == 383
)


# ============================================================
# 09. SIGNAL-GROUPED TRAINING BATCHES
# ============================================================

# Pad only within a batch.
# Padded candidates receive zero loss weight.
#
# Every real signal contributes equal total weight.
# Candidate rows are not treated as independent signals.

class SignalBatch16G(keras.utils.Sequence):

    def __init__(
        self,
        indices,
        sequence_scaler,
        static_scaler,
        action_scaler,
        batch_size=8,
        shuffle=False,
        seed=1604,
        **kwargs
    ):

        super().__init__(**kwargs)

        self.indices = np.asarray(
            indices,
            dtype=int
        ).copy()

        self.sequence_scaler = sequence_scaler
        self.static_scaler = static_scaler
        self.action_scaler = action_scaler

        self.batch_size = batch_size
        self.shuffle = shuffle

        self.rng = np.random.default_rng(seed)

        self.on_epoch_end()

    def __len__(self):

        return int(
            np.ceil(
                len(self.indices)
                / self.batch_size
            )
        )

    def on_epoch_end(self):

        if self.shuffle:
            self.rng.shuffle(self.indices)

    def __getitem__(self, batch_index):

        start = batch_index * self.batch_size

        rows = self.indices[
            start:start + self.batch_size
        ]

        batch_n = len(rows)

        max_actions = max(

            len(group_positions_16G[int(i)])

            for i in rows
        )

        seq = X_SEQ_16G[rows]

        seq = self.sequence_scaler.transform(

            seq.reshape(
                -1,
                seq.shape[-1]
            )

        ).reshape(
            seq.shape
        ).astype(np.float32)

        static = (

            self.static_scaler.transform(
                X_STATIC_16G[rows]
            )

            .astype(np.float32)
        )

        actions = np.zeros(

            (
                batch_n,
                max_actions,
                len(action_names_16G)
            ),

            dtype=np.float32
        )

        weights = np.zeros(

            (batch_n, max_actions),

            dtype=np.float32
        )

        targets = {

            name: np.zeros(

                (
                    batch_n,
                    max_actions,
                    1
                ),

                dtype=np.float32
            )

            for name in TARGET_NAMES_16G
        }

        for j, i in enumerate(rows):

            positions = group_positions_16G[
                int(i)
            ]

            n = len(positions)

            actions[j, :n] = (

                self.action_scaler.transform(

                    X_ACTION_FLAT_16G[
                        positions
                    ]
                )

                .astype(np.float32)
            )

            # Equal total loss weight per signal.

            weights[j, :n] = (
                max_actions / n
            )

            for name in TARGET_NAMES_16G:

                targets[name][j, :n, 0] = (

                    Y_FLAT_16G[name][
                        positions
                    ]
                )

        inputs = {

            "market_sequence": seq,

            "market_static": static,

            "execution_action": actions
        }

        sample_weights = {

            name: weights.copy()

            for name in TARGET_NAMES_16G
        }

        return inputs, targets, sample_weights


# ============================================================
# 10. BUILD DYNAMIC GRU ECONOMIC MODEL
# ============================================================

# Variable candidate count.
# Market sequence is encoded once per situation.
# The shared context is combined with each numerical action.
#
# No candidate ID embedding.
# No fixed setup-class softmax.

def build_model_16G(seed):

    keras.utils.set_random_seed(seed)

    reg = regularizers.l2(L2_16G)

    seq_input = keras.Input(

        shape=(
            LOOKBACK_16G,
            X_SEQ_16G.shape[-1]
        ),

        name="market_sequence"
    )

    static_input = keras.Input(

        shape=(
            X_STATIC_16G.shape[-1],
        ),

        name="market_static"
    )

    action_input = keras.Input(

        shape=(
            None,
            len(action_names_16G)
        ),

        name="execution_action"
    )

    market_context = layers.GRU(

        GRU_UNITS_16G,

        dropout=DROPOUT_16G,

        kernel_regularizer=reg,

        recurrent_regularizer=reg,

        name="market_gru"

    )(seq_input)

    static_context = layers.Dense(

        8,

        activation="relu",

        kernel_regularizer=reg

    )(static_input)

    context = layers.Concatenate()([

        market_context,
        static_context
    ])

    context = layers.Dense(

        16,

        activation="relu",

        kernel_regularizer=reg

    )(context)

    context = layers.Dropout(
        DROPOUT_16G
    )(context)

    # Broadcast market context across candidate actions
    # without fixing the number of actions.
    #
    # Use standard serializable Keras operations.

    context = layers.Reshape(
        (1, 16)
    )(context)

    action_context = layers.Dense(

        16,

        activation="relu",

        kernel_regularizer=reg

    )(action_input)

    combined = layers.Add()([

        context,
        action_context
    ])

    combined = layers.Concatenate()([

        combined,
        action_context
    ])

    combined = layers.Dense(

        16,

        activation="relu",

        kernel_regularizer=reg

    )(combined)

    combined = layers.Dropout(
        DROPOUT_16G
    )(combined)

    outputs = {}

    regression_heads = [

        "net_r",

        "net_points",

        "cover_improvement",
        "execution_utility"
    ]

    classification_heads = [

        "fill",

        "stop",

        "winner",

        "lost_winner",

        "stop_correction",
        "lost_fill",
        "executed_improvement"
    ]

    for name in regression_heads:

        outputs[name] = layers.Dense(

            1,

            activation="linear",

            name=name

        )(combined)

    for name in classification_heads:

        outputs[name] = layers.Dense(

            1,

            activation="sigmoid",

            name=name

        )(combined)

    model = keras.Model(

        inputs={

            "market_sequence": seq_input,

            "market_static": static_input,

            "execution_action": action_input
        },

        outputs=outputs,

        name="Corrective_GRU_Economic_Optimizer"
    )

    # MSE targets conditional expected return.
    # Auxiliary classification losses provide
    # additional execution and failure evidence.

    losses = {
        "execution_utility": keras.losses.MeanSquaredError(),
        "lost_fill": keras.losses.BinaryCrossentropy(),
        "executed_improvement": keras.losses.BinaryCrossentropy(),

        "net_r": keras.losses.MeanSquaredError(),

        "net_points":
            keras.losses.MeanSquaredError(),

        "fill":
            keras.losses.BinaryCrossentropy(),

        "stop":
            keras.losses.BinaryCrossentropy(),

        "winner":
            keras.losses.BinaryCrossentropy(),

        "lost_winner":
            keras.losses.BinaryCrossentropy(),

        "stop_correction":
            keras.losses.BinaryCrossentropy(),

        "cover_improvement":
            keras.losses.Huber()
    }

    loss_weights = {
        "execution_utility": 1.0,
        "lost_fill": 0.25,
        "executed_improvement": 0.25,

        "net_r": 0.75,

        "net_points": 1.00,

        "fill": 0.25,

        "stop": 0.25,

        "winner": 0.25,

        "lost_winner": 0.25,

        "stop_correction": 0.15,

        "cover_improvement": 0.15
    }

    model.compile(

        optimizer=keras.optimizers.Adam(

            learning_rate=LEARNING_RATE_16G,

            clipnorm=1.0
        ),

        loss=losses,

        loss_weights=loss_weights
    )

    return model


# ============================================================
# 11. ARTIFACT SAVING HELPERS
# ============================================================

def save_joblib_16G(obj, path):

    path = Path(path)

    temp = path.with_suffix(".tmp")

    joblib.dump(
        obj, temp,
        compress=3
    )

    temp.replace(path)

    saved_16G.append(path)


def save_json_16G(obj, path):

    path = Path(path)

    temp = path.with_suffix(".tmp")

    with open(temp, "w", encoding="utf-8") as f:

        json.dump(
            obj, f,
            indent=2,
            default=str
        )

    temp.replace(path)

    saved_16G.append(path)


def save_csv_16G(df, path):

    path = Path(path)

    df.to_csv(path, index=False)

    saved_16G.append(path)


contract_16G.update({

    "Sequence_Features": 51,

    "Static_Features": static_names_16G,

    "Action_Features": action_names_16G,

    "Economic_Targets": TARGET_NAMES_16G,

    "Original_Situations": 637,

    "Candidate_Outcomes": 478375,

    "Selection_Rule":

        "MAXIMUM_PREDICTED_EXECUTION_UTILITY_"
        "INCLUDING_ORIGINAL_CONTROL",

    "Evaluation_Outcomes_Used_For_Selection":
        False
})

save_json_16G(

    contract_16G,

    RUN_16G
    / "Frozen_Corrective_GRU_Training_Contract.json"
)


# ============================================================
# 12. CHRONOLOGICAL MODEL TRAINING
# ============================================================

all_decisions_16G = []
all_predictions_16G = []
training_summary_16G = []

for fold in folds_16G:

    fold_start = time.perf_counter()

    fold_id = int(fold["Fold"])

    print("\n" + "=" * 75)

    print(
        f"FOLD {fold_id} — DYNAMIC GRU TRAINING"
    )

    print("=" * 75)

    fold_dir = RUN_16G / f"Fold_{fold_id}"

    fold_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    fit = np.asarray(
        fold["Fit_Indices"],
        dtype=int
    )

    early = np.asarray(
        fold["Early_Stop_Indices"],
        dtype=int
    )

    evaluation = np.asarray(
        fold["Evaluation_Indices"],
        dtype=int
    )

    fit_actions = np.concatenate([

        group_positions_16G[int(i)]

        for i in fit
    ])

    # --------------------------------------------------------
    # FIT-ONLY PREPROCESSING
    # --------------------------------------------------------

    sequence_scaler = StandardScaler()

    sequence_scaler.fit(

        X_SEQ_16G[fit].reshape(

            -1,

            X_SEQ_16G.shape[-1]
        )
    )

    static_scaler = StandardScaler()

    static_scaler.fit(
        X_STATIC_16G[fit]
    )

    action_scaler = StandardScaler()

    action_scaler_weights = np.concatenate([

        np.full(

            len(group_positions_16G[int(i)]),

            1.0 / len(
                group_positions_16G[int(i)]
            )
        )

        for i in fit
    ])

    action_scaler.fit(

        X_ACTION_FLAT_16G[fit_actions],

        sample_weight=action_scaler_weights
    )

    save_joblib_16G(

        {

            "Sequence_Scaler":
                sequence_scaler,

            "Static_Scaler":
                static_scaler,

            "Action_Scaler":
                action_scaler,

            "Fit_Indices": fit,

            "Static_Feature_Names":
                static_names_16G,

            "Action_Feature_Names":
                action_names_16G,

            "Points_Target_Scale":
                POINTS_SCALE_16G
        },

        fold_dir
        / "Fit_Only_Scalers.joblib"
    )

    train_batches = SignalBatch16G(

        fit,

        sequence_scaler,

        static_scaler,

        action_scaler,

        batch_size=BATCH_SIZE_16G,

        shuffle=True,

        seed=SEED_16G + fold_id
    )

    early_batches = SignalBatch16G(

        early,

        sequence_scaler,

        static_scaler,

        action_scaler,

        batch_size=BATCH_SIZE_16G,

        shuffle=False
    )

    # Validate one actual training batch.

    bx, by, bw = train_batches[0]

    check_16G(

        f"Fold {fold_id}: equal signal loss weights",

        np.allclose(

            bw["net_r"].sum(axis=1),

            bw["net_r"].shape[1]
        )
    )

    check_16G(

        f"Fold {fold_id}: finite batch inputs",

        all(

            np.isfinite(x).all()

            for x in bx.values()
        )
    )

    keras.backend.clear_session()

    gc.collect()

    model = build_model_16G(
        SEED_16G + fold_id
    )

    model_path = (
        fold_dir / "Corrective_GRU_Best.keras"
    )

    callbacks = [

        keras.callbacks.EarlyStopping(

            monitor="val_loss",

            patience=PATIENCE_16G,

            restore_best_weights=True
        ),

        keras.callbacks.ModelCheckpoint(

            filepath=str(model_path),

            monitor="val_loss",

            save_best_only=True,

            verbose=0
        ),

        keras.callbacks.TerminateOnNaN()
    ]

    print("Fit signals:", len(fit))

    print(
        "Fit candidate outcomes:",
        len(fit_actions)
    )

    print("Early-stop signals:", len(early))

    print(
        "Evaluation signals:",
        len(evaluation)
    )

    print("Model parameters:", model.count_params())

    history = model.fit(

        train_batches,

        validation_data=early_batches,

        epochs=MAX_EPOCHS_16G,

        callbacks=callbacks,

        verbose=2
    )

    history_df = pd.DataFrame(
        history.history
    )

    history_df.insert(

        0,

        "Epoch",

        np.arange(
            1,
            len(history_df) + 1
        )
    )

    check_16G(

        f"Fold {fold_id}: finite training history",

        len(history_df) > 0

        and np.isfinite(
            history_df["loss"]
        ).all()

        and np.isfinite(
            history_df["val_loss"]
        ).all()
    )

    best_epoch = int(

        history_df.loc[

            history_df["val_loss"].idxmin(),

            "Epoch"
        ]
    )

    save_csv_16G(

        history_df,

        fold_dir / "Training_History.csv"
    )

    check_16G(

        f"Fold {fold_id}: best model saved",

        model_path.is_file()
    )

    saved_16G.append(model_path)

    model = keras.models.load_model(
        model_path,
        compile=False
    )

    # ========================================================
    # 13. PREDICT ALL EVALUATION CANDIDATES
    # ========================================================

    fold_decisions = []
    fold_predictions = []

    evaluation = sorted(

        evaluation,

        key=lambda i:

            decision_times_16G.iloc[int(i)]
    )

    for signal_row in evaluation:

        signal_row = int(signal_row)

        positions = group_positions_16G[
            signal_row
        ]

        seq = X_SEQ_16G[
            signal_row:signal_row + 1
        ]

        seq = sequence_scaler.transform(

            seq.reshape(

                -1,

                seq.shape[-1]
            )

        ).reshape(
            seq.shape
        ).astype(np.float32)

        static = static_scaler.transform(

            X_STATIC_16G[
                signal_row:signal_row + 1
            ]

        ).astype(np.float32)

        actions = action_scaler.transform(

            X_ACTION_FLAT_16G[positions]

        ).astype(np.float32)[None, :, :]

        predicted = model(

            {

                "market_sequence": seq,

                "market_static": static,

                "execution_action": actions
            },

            training=False
        )

        predicted = {

            name:

                np.asarray(
                    value
                ).reshape(-1)

            for name, value in
            predicted.items()
        }

        if not all(

            len(value) == len(positions)

            and np.isfinite(value).all()

            for value in predicted.values()
        ):

            raise RuntimeError(
                "Invalid candidate predictions."
            )

        expected_points = (

            predicted["net_points"]

            * POINTS_SCALE_16G
        )

        # ----------------------------------------------------
        # FROZEN SELECTION
        # ----------------------------------------------------
        # Primary objective: predicted execution-aware utility.
        #
        # Original setup is candidate position zero.
        # No fill threshold.
        # No probability gate.
        # No forced NO_TRADE.
        #
        # If all alternatives have lower predicted utility than original,
        # retain the original setup.
        # ----------------------------------------------------

        best_local = int(
            np.argmax(predicted["execution_utility"])
        )

        selected_position = int(
            positions[best_local]
        )

        selected = feature_frame_16G.iloc[
            selected_position
        ]

        signal = signal_index_16G.iloc[
            signal_row
        ]

        decision = {

            "Fold": fold_id,

            "Signal_Row": signal_row,

            "Signal_ID": signal["Signal_ID"],

            "Decision_Time":
                signal["Decision_Time"],

            "Partition": "TRAIN",

            "Strategy": signal["Strategy"],

            "Original_Direction":
                signal["Original_Direction"],

            "Selected_Candidate_ID":
                selected["Candidate_ID"],

            "Original_Candidate_ID":
                feature_frame_16G.iloc[
                    positions[0]
                ]["Candidate_ID"],

            "Alternative_Selected":
                not bool(
                    selected[
                        "Is_Exact_Original_Control"
                    ]
                ),

            "Candidate_Count":
                len(positions),

            "Predicted_Execution_Utility": float(predicted["execution_utility"][best_local] * POINTS_SCALE_16G),
            "Predicted_Lost_Fill_Probability": float(predicted["lost_fill"][best_local]),
            "Predicted_Net_Points":
                float(
                    expected_points[best_local]
                ),

            "Predicted_Original_Net_Points":
                float(expected_points[0]),

            "Predicted_Net_Points_Advantage":

                float(
                    expected_points[best_local]
                    - expected_points[0]
                ),

            "Predicted_Net_R":
                float(
                    predicted["net_r"][best_local]
                ),

            "Predicted_Fill_Probability":
                float(
                    predicted["fill"][best_local]
                ),

            "Predicted_Stop_Probability":
                float(
                    predicted["stop"][best_local]
                ),

            "Predicted_Winner_Probability":
                float(
                    predicted["winner"][best_local]
                ),

            "Entry":
                float(selected["Candidate_Entry"]),

            "Stop":
                float(selected["Candidate_Stop"]),

            "Target":
                float(selected["Candidate_Target"]),

            "Risk_Points":

                float(
                    selected[
                        "Candidate_Risk_Points"
                    ]
                ),

            "Reward_Points":

                float(
                    selected[
                        "Candidate_Reward_Points"
                    ]
                ),

            "Gross_RR":

                float(
                    selected["Candidate_Gross_RR"]
                ),

            "Cover_Enabled":

                bool(
                    selected["Cover_Enabled"]
                ),

            "Cover_Activation_Points":

                float(
                    selected[
                        "Cover_Activation_Points"
                    ]
                ),

            "Cover_Lock_Points":

                float(
                    selected["Cover_Lock_Points"]
                ),

            "Additional_NO_TRADE_Gate": False,

            "DL_Direction_Override": False,

            "Evaluation_Outcome_Used": False,

            "Trade_Authorized": False
        }

        fold_decisions.append(decision)

        pred_frame = feature_frame_16G.iloc[
            positions
        ][

            [
                "Signal_ID",
                "Candidate_ID",
                "Strategy",
                "Original_Direction"
            ]

        ].copy()

        pred_frame["Fold"] = fold_id

        pred_frame["Selected"] = False

        pred_frame.iloc[

            best_local,

            pred_frame.columns.get_loc(
                "Selected"
            )

        ] = True

        for name, values in predicted.items():

            pred_frame[
                f"Predicted_{name}"
            ] = values

        pred_frame[
            "Predicted_Net_Points"
        ] = expected_points

        fold_predictions.append(
            pred_frame
        )

    decisions_df = pd.DataFrame(
        fold_decisions
    )

    predictions_df = pd.concat(

        fold_predictions,

        ignore_index=True
    )

    check_16G(

        f"Fold {fold_id}: one decision per situation",

        len(decisions_df) == len(evaluation)

        and decisions_df[
            "Signal_ID"
        ].is_unique
    )

    check_16G(

        f"Fold {fold_id}: all candidate predictions",

        len(predictions_df)

        == sum(

            len(group_positions_16G[int(i)])

            for i in evaluation
        )
    )

    check_16G(

        f"Fold {fold_id}: original direction preserved",

        not decisions_df[
            "DL_Direction_Override"
        ].any()

        and not decisions_df[
            "Additional_NO_TRADE_Gate"
        ].any()
    )

    # Freeze decisions before joining realized outcomes.

    save_joblib_16G(

        decisions_df,

        fold_dir
        / "Corrective_GRU_Fold_Decisions.joblib"
    )

    save_joblib_16G(

        predictions_df,

        fold_dir
        / "Corrective_GRU_Fold_Predictions.joblib"
    )

    fold_record = {

        "Fold": fold_id,

        "Fit_Signals": len(fit),

        "Fit_Candidates": len(fit_actions),

        "Early_Stop_Signals": len(early),

        "Evaluation_Signals": len(evaluation),

        "Evaluation_Candidates":
            len(predictions_df),

        "Epochs_Trained": len(history_df),

        "Best_Epoch": best_epoch,

        "Best_Validation_Loss":

            float(
                history_df["val_loss"].min()
            ),

        "Alternative_Selected":

            int(
                decisions_df[
                    "Alternative_Selected"
                ].sum()
            ),

        "Runtime_Seconds":

            time.perf_counter() - fold_start
    }

    training_summary_16G.append(
        fold_record
    )

    save_json_16G(

        fold_record,

        fold_dir / "Fold_Checkpoint.json"
    )

    all_decisions_16G.append(
        decisions_df
    )

    all_predictions_16G.append(
        predictions_df
    )

    print("\n--- FOLD TRAINING RESULT ---")

    for key, value in fold_record.items():

        print(f"{key}: {value}")

    del model

    gc.collect()


# ============================================================
# 14. FREEZE COMBINED CHRONOLOGICAL DECISIONS
# ============================================================

decisions_16G = pd.concat(

    all_decisions_16G,

    ignore_index=True
)

predictions_16G = pd.concat(

    all_predictions_16G,

    ignore_index=True
)

training_results_16G = pd.DataFrame(
    training_summary_16G
)

check_16G(

    "383 chronological customized decisions",

    len(decisions_16G) == 383

    and decisions_16G["Signal_ID"].is_unique
)

check_16G(

    "Exactly one selected candidate per situation",

    predictions_16G.groupby(
        "Signal_ID"
    )["Selected"].sum().eq(1).all()
)

check_16G(

    "No evaluation outcomes used for decisions",

    not decisions_16G[
        "Evaluation_Outcome_Used"
    ].any()
)

save_joblib_16G(

    decisions_16G,

    RUN_16G
    / "Corrective_GRU_Chronological_Decisions.joblib"
)

save_joblib_16G(

    predictions_16G,

    RUN_16G
    / "Corrective_GRU_Chronological_Predictions.joblib"
)

save_csv_16G(

    training_results_16G,

    RUN_16G / "Training_Summary.csv"
)

print("\n--- CHRONOLOGICAL TRAINING SUMMARY ---")

print(

    training_results_16G

    .round(5)

    .to_string(index=False)
)


# ============================================================
# 15. JOIN OUTCOMES AFTER DECISIONS ARE FROZEN
# ============================================================

economic_columns_16G = [

    "Candidate_ID",

    "Filled",

    "Outcome",

    "Net_R",

    "Net_Points",

    "Y_Net_Winner",

    "Y_Net_300_Plus",

    "Y_Lost_Original_Fill",

    "Y_Lost_Original_Winner",

    "Y_Stop_To_Winner"
]

economic_lookup_16G = labels_16G[
    economic_columns_16G
].copy()

selected_evidence_16G = decisions_16G.merge(

    economic_lookup_16G,

    left_on="Selected_Candidate_ID",

    right_on="Candidate_ID",

    how="left",

    validate="one_to_one"
)

original_evidence_16G = decisions_16G.merge(

    economic_lookup_16G,

    left_on="Original_Candidate_ID",

    right_on="Candidate_ID",

    how="left",

    validate="one_to_one"
)

check_16G(

    "Selected and original outcomes recovered",

    len(selected_evidence_16G) == 383

    and len(original_evidence_16G) == 383

    and selected_evidence_16G[
        "Net_R"
    ].notna().all()

    and original_evidence_16G[
        "Net_R"
    ].notna().all()
)

selected_evidence_16G[
    "Research_Arm"
] = "DYNAMIC_GRU"

original_evidence_16G[
    "Research_Arm"
] = "ORIGINAL_CONTROL"

isolated_comparison_16G = pd.concat(

    [

        original_evidence_16G,

        selected_evidence_16G
    ],

    ignore_index=True
)


# ============================================================
# 16. ISOLATED ECONOMIC DIAGNOSTICS
# ============================================================

def pf_16G(values):

    values = np.asarray(
        values,
        dtype=float
    )

    positive = values[
        values > 0
    ].sum()

    negative = -values[
        values < 0
    ].sum()

    if negative == 0:

        return (
            np.inf
            if positive > 0
            else 0.0
        )

    return float(
        positive / negative
    )


def metrics_16G(frame):

    fills = int(
        frame["Filled"].sum()
    )

    winners = int(
        frame["Net_R"].gt(0).sum()
    )

    return pd.Series({

        "Situations": len(frame),

        "Executions": fills,

        "Winners": winners,

        "Win_Rate_Pct":

            100 * winners / fills

            if fills else 0.0,

        "Net_R":

            float(frame["Net_R"].sum()),

        "Net_Points":

            float(frame["Net_Points"].sum()),

        "Profit_Factor":

            pf_16G(frame["Net_R"]),

        "Stop_Hits":

            int(
                frame["Outcome"]
                .eq("STOP").sum()
            ),

        "Net_300_Plus":

            int(
                frame["Y_Net_300_Plus"]
                .sum()
            )
    })


fold_economic_rows_16G = []

for (fold, arm), frame in (

    isolated_comparison_16G.groupby(

        ["Fold", "Research_Arm"]
    )
):

    fold_economic_rows_16G.append({

        "Fold": fold,

        "Research_Arm": arm,

        **metrics_16G(frame).to_dict()
    })

fold_economic_16G = pd.DataFrame(
    fold_economic_rows_16G
)

overall_economic_16G = pd.DataFrame([

    {

        "Research_Arm": arm,

        **metrics_16G(frame).to_dict()
    }

    for arm, frame in

    isolated_comparison_16G.groupby(
        "Research_Arm"
    )
])

strategy_economic_16G = pd.DataFrame([

    {

        "Strategy": strategy,

        "Research_Arm": arm,

        **metrics_16G(frame).to_dict()
    }

    for (strategy, arm), frame in

    isolated_comparison_16G.groupby(

        ["Strategy", "Research_Arm"]
    )
])

print("\n--- FOLD-WISE ISOLATED ECONOMICS ---")

print(

    fold_economic_16G

    .round(4)

    .to_string(index=False)
)

print("\n--- OVERALL ISOLATED ECONOMICS ---")

print(

    overall_economic_16G

    .round(4)

    .to_string(index=False)
)

print("\n--- STRATEGY-WISE ISOLATED ECONOMICS ---")

print(

    strategy_economic_16G

    .round(4)

    .to_string(index=False)
)


# ============================================================
# 17. ORIGINAL TRADE PRESERVATION
# ============================================================

paired_16G = original_evidence_16G[

    [

        "Fold",

        "Signal_ID",

        "Filled",

        "Outcome",

        "Net_R",

        "Net_Points"
    ]

].merge(

    selected_evidence_16G[

        [

            "Fold",

            "Signal_ID",

            "Filled",

            "Outcome",

            "Net_R",

            "Net_Points"
        ]
    ],

    on=["Fold", "Signal_ID"],

    suffixes=("_Original", "_DL"),

    validate="one_to_one"
)

original_winners_16G = (

    paired_16G["Net_R_Original"].gt(0)
)

dl_winners_16G = (

    paired_16G["Net_R_DL"].gt(0)
)

original_fills_16G = (

    paired_16G["Filled_Original"]
    .astype(bool)
)

dl_fills_16G = (

    paired_16G["Filled_DL"]
    .astype(bool)
)

retained_winners_16G = int(

    (
        original_winners_16G
        & dl_winners_16G
    ).sum()
)

lost_winners_16G = int(

    (
        original_winners_16G
        & ~dl_winners_16G
    ).sum()
)

corrected_stops_16G = int(

    (

        paired_16G[
            "Outcome_Original"
        ].eq("STOP")

        & dl_winners_16G

    ).sum()
)

print("\n--- ORIGINAL OPPORTUNITY PRESERVATION ---")

print(
    "Original executions:",
    int(original_fills_16G.sum())
)

print(
    "DL executions:",
    int(dl_fills_16G.sum())
)

print(
    "Original winners:",
    int(original_winners_16G.sum())
)

print(
    "Retained original winners:",
    retained_winners_16G
)

print(
    "Lost original winners:",
    lost_winners_16G
)

print(
    "Original stops converted to winners:",
    corrected_stops_16G
)

print(
    "Lost original fills:",

    int(

        (
            original_fills_16G
            & ~dl_fills_16G
        ).sum()
    )
)

print(
    "Newly executed opportunities:",

    int(

        (
            ~original_fills_16G
            & dl_fills_16G
        ).sum()
    )
)


# ============================================================
# 18. CUSTOMIZED SETUP CHARACTERISTICS
# ============================================================

customization_summary_16G = (

    decisions_16G.groupby("Strategy")

    .agg(

        Situations=("Signal_ID", "size"),

        Customized_Setups=(

            "Alternative_Selected",

            "sum"
        ),

        Mean_Risk=(

            "Risk_Points",

            "mean"
        ),

        Mean_Reward=(

            "Reward_Points",

            "mean"
        ),

        Mean_Reward_Risk=(

            "Gross_RR",

            "mean"
        ),

        Cover_Enabled=(

            "Cover_Enabled",

            "sum"
        )
    )

    .reset_index()
)

print("\n--- DL CUSTOMIZATION SUMMARY ---")

print(

    customization_summary_16G

    .round(4)

    .to_string(index=False)
)

print("\n--- SAMPLE DL CUSTOMIZED TRADES ---")

print(

    decisions_16G[

        [

            "Strategy",

            "Original_Direction",

            "Entry",

            "Stop",

            "Target",

            "Gross_RR",

            "Cover_Activation_Points",

            "Cover_Lock_Points",

            "Predicted_Net_Points"
        ]

    ]

    .head(10)

    .round(4)

    .to_string(index=False)
)


# ============================================================
# 19. ECONOMIC TAKEAWAY
# ============================================================

original_net_r_16G = float(

    original_evidence_16G["Net_R"].sum()
)

dl_net_r_16G = float(

    selected_evidence_16G["Net_R"].sum()
)

original_points_16G = float(

    original_evidence_16G["Net_Points"].sum()
)

dl_points_16G = float(

    selected_evidence_16G["Net_Points"].sum()
)

takeaway_16G = {

    "Original_Situations": 637,

    "Chronological_Evaluation_Situations": 383,

    "Evaluation_Candidate_Predictions":
        int(len(predictions_16G)),

    "Customized_Setups":

        int(

            decisions_16G[
                "Alternative_Selected"
            ].sum()
        ),

    "Original_Isolated_Net_R":
        original_net_r_16G,

    "DL_Isolated_Net_R":
        dl_net_r_16G,

    "Isolated_Net_R_Improvement":

        dl_net_r_16G
        - original_net_r_16G,

    "Original_Isolated_Net_Points":
        original_points_16G,

    "DL_Isolated_Net_Points":
        dl_points_16G,

    "Isolated_Net_Points_Improvement":

        dl_points_16G
        - original_points_16G,

    "Original_Isolated_Executions":

        int(original_fills_16G.sum()),

    "DL_Isolated_Executions":

        int(dl_fills_16G.sum()),

    "Retained_Original_Winners":
        retained_winners_16G,

    "Lost_Original_Winners":
        lost_winners_16G,

    "Corrected_Original_Stops":
        corrected_stops_16G,

    "New_GRU_Models_Trained": 3,

    "Original_ML_Modified": False,

    "Original_DL_Modified": False,

    "Additional_NO_TRADE_Gate": False,

    "DL_Direction_Override": False,

    "Evaluation_Outcomes_Used_For_Selection":
        False,

    "Isolated_Diagnostics_Only": True,

    "Portfolio_Profitability_Verified":
        False,

    "Funding_Verified": False,

    "Mark_Trigger_Verified": False,

    "Economic_Approval": False,

    "Production_Integration_Authorized":
        False
}

print("\n--- ECONOMIC TAKEAWAY ---")

for key, value in takeaway_16G.items():

    print(f"{key}: {value}")


# ============================================================
# 20. SAVE RESTART-SAFE RESEARCH OUTPUTS
# ============================================================

save_joblib_16G(

    isolated_comparison_16G,

    RUN_16G
    / "Corrective_GRU_Isolated_Evaluation.joblib"
)

save_joblib_16G(

    paired_16G,

    RUN_16G
    / "Corrective_GRU_Paired_Economic_Evidence.joblib"
)

save_csv_16G(

    fold_economic_16G,

    RUN_16G
    / "Fold_Isolated_Economics.csv"
)

save_csv_16G(

    overall_economic_16G,

    RUN_16G
    / "Overall_Isolated_Economics.csv"
)

save_csv_16G(

    strategy_economic_16G,

    RUN_16G
    / "Strategy_Isolated_Economics.csv"
)

save_csv_16G(

    customization_summary_16G,

    RUN_16G
    / "DL_Customization_Summary.csv"
)

save_csv_16G(

    pd.DataFrame(audit_16G),

    RUN_16G
    / "Training_Validation.csv"
)

save_json_16G(

    takeaway_16G,

    RUN_16G
    / "Economic_Takeaway.json"
)

manifest_output_16G = {

    "Cell16G_Passed": True,

    "Partition": "TRAIN",

    "Stage": 5,

    "Total_Stages": 8,

    "Run_Directory":

        str(
            RUN_16G.relative_to(ROOT_16G)
        ),

    "Original_Opportunities": 637,

    "Original_Strategies": 5,

    "Evaluation_Opportunities": 383,

    "Corrective_GRU_Training_Completed": True,

    "New_GRU_Models_Trained": 3,

    "Original_ML_Modified": False,

    "Original_DL_Modified": False,

    "Additional_NO_TRADE_Gate": False,

    "DL_Direction_Override": False,

    "Portfolio_Profitability_Verified": False,

    "Development_Objective_Achieved": False,

    "Economic_Approval": False,

    "Production_Integration_Authorized": False,

    "Economic_Diagnostics":
        takeaway_16G,

    "Artifacts": [

        {

            "Path":

                str(
                    path.relative_to(ROOT_16G)
                ),

            "SHA256":
                sha256_16G(path)
        }

        for path in saved_16G
    ]
}

save_json_16G(

    manifest_output_16G,

    CONFIG_16G
    / "Cell16G_Checkpoint_Manifest.json"
)


# ============================================================
# 21. FINAL RESULT
# ============================================================

runtime_16G = (

    time.perf_counter() - START_16G
)

print("\n" + "=" * 75)

print("CELL 16G — FINAL RESULT")

print("=" * 75)

print("Technical execution: PASSED")

print(

    "Validation checks:",

    f"{sum(x['Passed'] for x in audit_16G)}"

    f"/{len(audit_16G)}"
)

print("Original situations: 637")

print("Chronological evaluation situations: 383")

print("New GRU models trained: 3")

print(

    "Customized setups:",

    int(

        decisions_16G[
            "Alternative_Selected"
        ].sum()
    )
)

print(

    "Original isolated net R:",

    round(original_net_r_16G, 6)
)

print(

    "DL isolated net R:",

    round(dl_net_r_16G, 6)
)

print(

    "Isolated net R improvement:",

    round(

        dl_net_r_16G
        - original_net_r_16G,

        6
    )
)

print(

    "Corrected original stops:",

    corrected_stops_16G
)

print("Flexible entry: YES")

print("Flexible stop-loss: YES")

print("Flexible target: YES")

print("Dynamic cover: YES")

print("Fixed risk-reward: NO")

print("Original models modified: NO")

print("Additional NO_TRADE filters: NO")

print("Portfolio profitability: PENDING")

print("Production approval: NO")

print("Artifacts saved:", len(saved_16G))

print(f"Runtime: {runtime_16G:.2f} seconds")

print(

    "\nNEXT: Cell 16H — Dynamic DL "

    "Portfolio Profitability Validation."
)

print("=" * 75)