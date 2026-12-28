# ============================================================
# CELL 16D — DL DYNAMIC SETUP OPTIMIZATION LEARNING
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

START_16D = time.perf_counter()

print("=" * 75)
print("CELL 16D — DL DYNAMIC SETUP OPTIMIZATION LEARNING")
print("=" * 75)


# ============================================================
# 01. RECOVER PROJECT AND VERIFIED ARTIFACTS
# ============================================================

ROOT_16D = next(
    (
        p for p in [Path.cwd(), *Path.cwd().parents]
        if (p / "BTCUSD_V3_Integration").is_dir()
    ),
    None
)

if ROOT_16D is None:
    raise RuntimeError("V3 project root not found.")

V3_16D = ROOT_16D / "BTCUSD_V3_Integration"
CONFIG_16D = V3_16D / "06_Configuration"

RUN_16D = (
    V3_16D
    / "02_Models"
    / "Dynamic_GRU_Setup_Optimization"
    / datetime.now(timezone.utc).strftime(
        "%Y%m%d_%H%M%S_%f"
    )
)

RUN_16D.mkdir(
    parents=True,
    exist_ok=False
)

audit_16D = []
saved_16D = []


def check_16D(name, condition):

    passed = bool(condition)

    audit_16D.append({
        "Check": name,
        "Passed": passed
    })

    if not passed:
        raise RuntimeError(f"[FAIL] {name}")

    print(f"[PASS] {name}")


def sha256_16D(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()


def manifest_16D(cell):

    path = (
        CONFIG_16D
        / f"Cell{cell}_Checkpoint_Manifest.json"
    )

    with open(path, encoding="utf-8") as f:
        m = json.load(f)

    if not m.get(f"Cell{cell}_Passed", False):
        raise RuntimeError(
            f"Cell {cell} has not passed."
        )

    return m


def artifact_16D(m, filename):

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
        path = ROOT_16D / path

    if not path.is_file():
        raise FileNotFoundError(path)

    if sha256_16D(path) != item["SHA256"]:
        raise RuntimeError(
            f"Artifact hash mismatch: {filename}"
        )

    return joblib.load(path)


m16B_16D = manifest_16D("16B")
m16C_16D = manifest_16D("16C")
m14B_16D = manifest_16D("14B")

candidates_16D = artifact_16D(
    m16B_16D,
    "V3_TRAIN_Dynamic_Candidate_Library.joblib"
)

context_16D = artifact_16D(
    m16B_16D,
    "V3_TRAIN_Dynamic_Market_Context.joblib"
)

labels_16D = artifact_16D(
    m16C_16D,
    "V3_TRAIN_Dynamic_Economic_Labels.joblib"
)

ready_16D = artifact_16D(
    m14B_16D,
    "V3_TRAIN_Unified_DL_Ready.joblib"
)

check_16D(
    "Verified construction and replay artifacts recovered",
    True
)

check_16D(
    "Complete candidate and label populations",
    len(candidates_16D) == 478375
    and len(labels_16D) == 478375
)

check_16D(
    "Unique candidate identities",
    candidates_16D["Candidate_ID"].is_unique
    and labels_16D["Candidate_ID"].is_unique
)

check_16D(
    "TRAIN partition only",
    candidates_16D["Partition"].eq("TRAIN").all()
    and labels_16D["Partition"].eq("TRAIN").all()
)

check_16D(
    "Candidate and label identity parity",
    set(candidates_16D["Candidate_ID"])
    == set(labels_16D["Candidate_ID"])
)

check_16D(
    "Original opportunities preserved",
    candidates_16D["Signal_ID"].nunique() == 637
)

check_16D(
    "Original risk limit preserved",
    candidates_16D["Candidate_Risk_R"]
    .le(1.0 + 1e-8).all()
)

check_16D(
    "No additional NO_TRADE gate",
    not candidates_16D[
        "Additional_NO_TRADE_Gate"
    ].any()
)


# ============================================================
# 02. FROZEN TRAINING CONFIGURATION
# ============================================================

LOOKBACK_16D = 32
SEED_16D = 1604

GRU_UNITS_16D = 16
DROPOUT_16D = 0.20
L2_16D = 0.001

BATCH_SIZE_16D = 8
MAX_EPOCHS_16D = 60
PATIENCE_16D = 8

LEARNING_RATE_16D = 0.001

# Numerical scaling for the net-points target.
# This is not a minimum profit requirement.

POINTS_SCALE_16D = 1000.0

# Expected net points is the primary selection objective.
# Original control is always included in comparison.

contract_16D = {

    "Partition": "TRAIN",

    "Model": "Dynamic_GRU",

    "Lookback": LOOKBACK_16D,

    "GRU_Units": GRU_UNITS_16D,

    "Dropout": DROPOUT_16D,

    "L2": L2_16D,

    "Batch_Size_Signals": BATCH_SIZE_16D,

    "Max_Epochs": MAX_EPOCHS_16D,

    "Early_Stop_Patience": PATIENCE_16D,

    "Learning_Rate": LEARNING_RATE_16D,

    "Points_Target_Scale": POINTS_SCALE_16D,

    "Signal_Level_Weighting": True,

    "Fit_Only_Preprocessing": True,

    "Embargo_Hours": 12,

    "Primary_Selection_Objective":
        "PREDICTED_NET_POINTS",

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

signal_index_16D = (
    ready_16D["Signal_Index"]
    .reset_index(drop=True)
    .copy()
)

signal_index_16D["Decision_Time"] = (
    pd.to_datetime(
        signal_index_16D["Decision_Time"],
        utc=True
    )
)

X_SEQ_16D = np.asarray(
    ready_16D["X_Sequences"][LOOKBACK_16D],
    dtype=np.float32
)

X_STATIC_BASE_16D = np.asarray(
    ready_16D["X_Signal"],
    dtype=np.float32
)

signal_feature_names_16D = list(
    ready_16D["Signal_Feature_Names"]
)

check_16D(
    "Original signal index recovered",
    len(signal_index_16D) == 637
    and signal_index_16D["Signal_ID"].is_unique
)

check_16D(
    "Causal sequential input shape",
    X_SEQ_16D.shape == (637, 32, 51)
)

check_16D(
    "Original static input shape",
    X_STATIC_BASE_16D.shape == (637, 12)
)

check_16D(
    "Finite original learning inputs",
    np.isfinite(X_SEQ_16D).all()
    and np.isfinite(X_STATIC_BASE_16D).all()
)

signal_position_16D = {

    sid: i

    for i, sid in enumerate(
        signal_index_16D["Signal_ID"]
    )
}

context_aligned_16D = (
    context_16D
    .set_index("Signal_ID")
    .loc[signal_index_16D["Signal_ID"]]
    .reset_index()
)

check_16D(
    "Dynamic context aligned to original signals",
    context_aligned_16D["Signal_ID"]
    .tolist()
    == signal_index_16D["Signal_ID"].tolist()
)

check_16D(
    "Dynamic context is causal",
    (
        pd.to_datetime(
            context_aligned_16D[
                "Last_Feature_Close"
            ],
            utc=True
        )
        <= signal_index_16D["Decision_Time"]
    ).all()
)


# ============================================================
# 04. ADD MARKET-DEPENDENT CONTEXT FEATURES
# ============================================================

market_close_16D = (
    context_aligned_16D["Market_Close"]
    .to_numpy(dtype=float)
)

if (market_close_16D <= 0).any():
    raise RuntimeError("Invalid market close.")

context_columns_16D = [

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

context_features_16D = []

for col in context_columns_16D:

    context_features_16D.append(

        context_aligned_16D[col]
        .to_numpy(dtype=float)

        / market_close_16D
    )

context_features_16D.append(

    context_aligned_16D["Efficiency_4H"]
    .to_numpy(dtype=float)
)

X_CONTEXT_16D = np.column_stack(
    context_features_16D
).astype(np.float32)

X_STATIC_16D = np.column_stack([
    X_STATIC_BASE_16D,
    X_CONTEXT_16D
]).astype(np.float32)

static_names_16D = (

    signal_feature_names_16D

    + [
        f"{c}_Relative"
        for c in context_columns_16D
    ]

    + ["Efficiency_4H"]
)

check_16D(
    "Combined static market inputs",
    X_STATIC_16D.shape == (637, 23)
    and np.isfinite(X_STATIC_16D).all()
)

print("\n--- MARKET INPUTS ---")
print("Sequence shape:", X_SEQ_16D.shape)
print("Static shape:", X_STATIC_16D.shape)


# ============================================================
# 05. BUILD FLEXIBLE NUMERICAL ACTION FEATURES
# ============================================================

# Candidate IDs and future outcomes are not inputs.
# Every action is represented by its numerical geometry.

feature_frame_16D = candidates_16D[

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

feature_frame_16D["Signal_Row"] = (

    feature_frame_16D["Signal_ID"]

    .map(signal_position_16D)
)

check_16D(
    "All candidates aligned to causal signals",
    feature_frame_16D["Signal_Row"]
    .notna().all()
)

feature_frame_16D["Signal_Row"] = (

    feature_frame_16D["Signal_Row"]

    .astype(int)
)

feature_frame_16D = (

    feature_frame_16D.sort_values(
        [
            "Signal_Row",
            "Is_Exact_Original_Control",
            "Candidate_ID"
        ],
        ascending=[True, False, True]
    )

    .reset_index(drop=True)
)

risk_16D = (
    feature_frame_16D["Original_Risk"]
    .to_numpy(float)
)

price_16D = (
    feature_frame_16D["Market_Close"]
    .to_numpy(float)
)

sign_16D = np.where(

    feature_frame_16D[
        "Original_Direction"
    ].eq("BUY"),

    1.0,
    -1.0
)

check_16D(
    "Positive action normalization denominators",
    (risk_16D > 0).all()
    and (price_16D > 0).all()
)

action_features_16D = {

    "Entry_Distance_R":

        sign_16D * (
            price_16D
            - feature_frame_16D[
                "Candidate_Entry"
            ].to_numpy(float)
        ) / risk_16D,

    "Entry_Improvement_R":

        feature_frame_16D[
            "Entry_Improvement_Points"
        ].to_numpy(float) / risk_16D,

    "Stop_Risk_R":

        feature_frame_16D[
            "Candidate_Risk_Points"
        ].to_numpy(float) / risk_16D,

    "Target_Reward_R":

        feature_frame_16D[
            "Candidate_Reward_Points"
        ].to_numpy(float) / risk_16D,

    "Log_Gross_RR":

        np.log1p(
            feature_frame_16D[
                "Candidate_Gross_RR"
            ].to_numpy(float)
        ),

    "Risk_Pct":

        feature_frame_16D[
            "Candidate_Risk_Points"
        ].to_numpy(float) / price_16D,

    "Reward_Pct":

        feature_frame_16D[
            "Candidate_Reward_Points"
        ].to_numpy(float) / price_16D,

    "Validity_Bars":

        feature_frame_16D[
            "Replay_Validity_Bars"
        ].to_numpy(float),

    "Cover_Enabled":

        feature_frame_16D[
            "Cover_Enabled"
        ].to_numpy(float),

    "Cover_Activation_R":

        feature_frame_16D[
            "Cover_Activation_Points"
        ].to_numpy(float) / risk_16D,

    "Cover_Lock_R":

        feature_frame_16D[
            "Cover_Lock_Points"
        ].to_numpy(float) / risk_16D,

    "Cover_Cost_Adjusted_BE":

        feature_frame_16D[
            "Cover_Cost_Adjusted_BE"
        ].to_numpy(float),

    "Original_Control":

        feature_frame_16D[
            "Is_Exact_Original_Control"
        ].to_numpy(float)
}

action_names_16D = list(
    action_features_16D.keys()
)

X_ACTION_FLAT_16D = np.column_stack(
    list(action_features_16D.values())
).astype(np.float32)

check_16D(
    "Finite numerical action features",
    X_ACTION_FLAT_16D.shape
    == (478375, 13)
    and np.isfinite(
        X_ACTION_FLAT_16D
    ).all()
)

print("Action feature shape:", X_ACTION_FLAT_16D.shape)


# ============================================================
# 06. ALIGN ECONOMIC LEARNING TARGETS
# ============================================================

aligned_labels_16D = (

    labels_16D
    .set_index("Candidate_ID")

    .loc[
        feature_frame_16D["Candidate_ID"]
    ]

    .reset_index()
)

check_16D(
    "Action and economic label alignment",
    aligned_labels_16D["Signal_ID"]
    .tolist()
    == feature_frame_16D["Signal_ID"]
    .tolist()
)

check_16D(
    "Economic labels are future-outcome targets only",
    aligned_labels_16D["Label_Only"].all()
)

Y_FLAT_16D = {

    "net_r":

        aligned_labels_16D["Y_Net_R"]
        .to_numpy(np.float32),

    "net_points":

        aligned_labels_16D["Y_Net_Points"]
        .to_numpy(np.float32)
        / POINTS_SCALE_16D,

    "fill":

        aligned_labels_16D["Y_Fill"]
        .to_numpy(np.float32),

    "stop":

        aligned_labels_16D["Y_Stop"]
        .to_numpy(np.float32),

    "winner":

        aligned_labels_16D["Y_Net_Winner"]
        .to_numpy(np.float32),

    "lost_winner":

        aligned_labels_16D[
            "Y_Lost_Original_Winner"
        ].to_numpy(np.float32),

    "stop_correction":

        aligned_labels_16D[
            "Y_Stop_To_Winner"
        ].to_numpy(np.float32),

    "cover_improvement":

        aligned_labels_16D[
            "Y_Cover_Improvement"
        ].to_numpy(np.float32)
}

check_16D(
    "All eight economic targets finite",
    all(
        len(y) == 478375
        and np.isfinite(y).all()

        for y in Y_FLAT_16D.values()
    )
)

TARGET_NAMES_16D = list(
    Y_FLAT_16D.keys()
)


# ============================================================
# 07. GROUP CANDIDATES BY MARKET SITUATION
# ============================================================

group_positions_16D = {

    int(i): np.asarray(
        positions,
        dtype=int
    )

    for i, positions in (

        feature_frame_16D
        .groupby("Signal_Row")
        .indices.items()
    )
}

candidate_counts_16D = np.array([

    len(group_positions_16D[i])

    for i in range(637)
])

MAX_ACTIONS_16D = int(
    candidate_counts_16D.max()
)

check_16D(
    "All 637 signal groups available",
    len(group_positions_16D) == 637
)

check_16D(
    "One original control in every signal group",
    feature_frame_16D.groupby(
        "Signal_Row"
    )["Is_Exact_Original_Control"]
    .sum().eq(1).all()
)

check_16D(
    "Original control is first in every group",
    all(

        bool(
            feature_frame_16D.iloc[
                positions[0]
            ]["Is_Exact_Original_Control"]
        )

        for positions in
        group_positions_16D.values()
    )
)

print("\n--- GROUPED LEARNING POPULATION ---")

print("Market situations:", 637)

print(
    "Minimum candidates:",
    candidate_counts_16D.min()
)

print(
    "Average candidates:",
    round(candidate_counts_16D.mean(), 2)
)

print(
    "Maximum candidates:",
    MAX_ACTIONS_16D
)


# ============================================================
# 08. VERIFY CHRONOLOGICAL FOLDS AND EMBARGO
# ============================================================

folds_16D = ready_16D["Folds"]

decision_times_16D = (
    signal_index_16D["Decision_Time"]
)

embargo_16D = pd.Timedelta(hours=12)

evaluation_seen_16D = set()

for fold in folds_16D:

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

    check_16D(
        f"Fold {fold_id}: disjoint populations",

        not fit_set.intersection(early_set)

        and not fit_set.intersection(eval_set)

        and not early_set.intersection(eval_set)
    )

    check_16D(
        f"Fold {fold_id}: twelve-hour embargo",

        decision_times_16D.iloc[fit].max()
        + embargo_16D

        <= decision_times_16D.iloc[early].min()

        and

        decision_times_16D.iloc[early].max()
        + embargo_16D

        <= decision_times_16D.iloc[evaluation].min()
    )

    check_16D(
        f"Fold {fold_id}: unique evaluation population",

        not evaluation_seen_16D.intersection(
            eval_set
        )
    )

    evaluation_seen_16D.update(eval_set)

    print(
        f"Fold {fold_id}: "
        f"Fit={len(fit)}, "
        f"EarlyStop={len(early)}, "
        f"Evaluation={len(evaluation)}"
    )

check_16D(
    "383 chronological evaluation situations",
    len(evaluation_seen_16D) == 383
)


# ============================================================
# 09. SIGNAL-GROUPED TRAINING BATCHES
# ============================================================

# Pad only within a batch.
# Padded candidates receive zero loss weight.
#
# Every real signal contributes equal total weight.
# Candidate rows are not treated as independent signals.

class SignalBatch16D(keras.utils.Sequence):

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

            len(group_positions_16D[int(i)])

            for i in rows
        )

        seq = X_SEQ_16D[rows]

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
                X_STATIC_16D[rows]
            )

            .astype(np.float32)
        )

        actions = np.zeros(

            (
                batch_n,
                max_actions,
                len(action_names_16D)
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

            for name in TARGET_NAMES_16D
        }

        for j, i in enumerate(rows):

            positions = group_positions_16D[
                int(i)
            ]

            n = len(positions)

            actions[j, :n] = (

                self.action_scaler.transform(

                    X_ACTION_FLAT_16D[
                        positions
                    ]
                )

                .astype(np.float32)
            )

            # Equal total loss weight per signal.

            weights[j, :n] = (
                max_actions / n
            )

            for name in TARGET_NAMES_16D:

                targets[name][j, :n, 0] = (

                    Y_FLAT_16D[name][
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

            for name in TARGET_NAMES_16D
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

def build_model_16D(seed):

    keras.utils.set_random_seed(seed)

    reg = regularizers.l2(L2_16D)

    seq_input = keras.Input(

        shape=(
            LOOKBACK_16D,
            X_SEQ_16D.shape[-1]
        ),

        name="market_sequence"
    )

    static_input = keras.Input(

        shape=(
            X_STATIC_16D.shape[-1],
        ),

        name="market_static"
    )

    action_input = keras.Input(

        shape=(
            None,
            len(action_names_16D)
        ),

        name="execution_action"
    )

    market_context = layers.GRU(

        GRU_UNITS_16D,

        dropout=DROPOUT_16D,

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
        DROPOUT_16D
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
        DROPOUT_16D
    )(combined)

    outputs = {}

    regression_heads = [

        "net_r",

        "net_points",

        "cover_improvement"
    ]

    classification_heads = [

        "fill",

        "stop",

        "winner",

        "lost_winner",

        "stop_correction"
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

        name="Dynamic_GRU_Economic_Optimizer"
    )

    # MSE targets conditional expected return.
    # Auxiliary classification losses provide
    # additional execution and failure evidence.

    losses = {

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

            learning_rate=LEARNING_RATE_16D,

            clipnorm=1.0
        ),

        loss=losses,

        loss_weights=loss_weights
    )

    return model


# ============================================================
# 11. ARTIFACT SAVING HELPERS
# ============================================================

def save_joblib_16D(obj, path):

    path = Path(path)

    temp = path.with_suffix(".tmp")

    joblib.dump(
        obj, temp,
        compress=3
    )

    temp.replace(path)

    saved_16D.append(path)


def save_json_16D(obj, path):

    path = Path(path)

    temp = path.with_suffix(".tmp")

    with open(temp, "w", encoding="utf-8") as f:

        json.dump(
            obj, f,
            indent=2,
            default=str
        )

    temp.replace(path)

    saved_16D.append(path)


def save_csv_16D(df, path):

    path = Path(path)

    df.to_csv(path, index=False)

    saved_16D.append(path)


contract_16D.update({

    "Sequence_Features": 51,

    "Static_Features": static_names_16D,

    "Action_Features": action_names_16D,

    "Economic_Targets": TARGET_NAMES_16D,

    "Original_Situations": 637,

    "Candidate_Outcomes": 478375,

    "Selection_Rule":

        "MAXIMUM_PREDICTED_NET_POINTS_"
        "INCLUDING_ORIGINAL_CONTROL",

    "Evaluation_Outcomes_Used_For_Selection":
        False
})

save_json_16D(

    contract_16D,

    RUN_16D
    / "Frozen_Dynamic_GRU_Training_Contract.json"
)


# ============================================================
# 12. CHRONOLOGICAL MODEL TRAINING
# ============================================================

all_decisions_16D = []
all_predictions_16D = []
training_summary_16D = []

for fold in folds_16D:

    fold_start = time.perf_counter()

    fold_id = int(fold["Fold"])

    print("\n" + "=" * 75)

    print(
        f"FOLD {fold_id} — DYNAMIC GRU TRAINING"
    )

    print("=" * 75)

    fold_dir = RUN_16D / f"Fold_{fold_id}"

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

        group_positions_16D[int(i)]

        for i in fit
    ])

    # --------------------------------------------------------
    # FIT-ONLY PREPROCESSING
    # --------------------------------------------------------

    sequence_scaler = StandardScaler()

    sequence_scaler.fit(

        X_SEQ_16D[fit].reshape(

            -1,

            X_SEQ_16D.shape[-1]
        )
    )

    static_scaler = StandardScaler()

    static_scaler.fit(
        X_STATIC_16D[fit]
    )

    action_scaler = StandardScaler()

    action_scaler_weights = np.concatenate([

        np.full(

            len(group_positions_16D[int(i)]),

            1.0 / len(
                group_positions_16D[int(i)]
            )
        )

        for i in fit
    ])

    action_scaler.fit(

        X_ACTION_FLAT_16D[fit_actions],

        sample_weight=action_scaler_weights
    )

    save_joblib_16D(

        {

            "Sequence_Scaler":
                sequence_scaler,

            "Static_Scaler":
                static_scaler,

            "Action_Scaler":
                action_scaler,

            "Fit_Indices": fit,

            "Static_Feature_Names":
                static_names_16D,

            "Action_Feature_Names":
                action_names_16D,

            "Points_Target_Scale":
                POINTS_SCALE_16D
        },

        fold_dir
        / "Fit_Only_Scalers.joblib"
    )

    train_batches = SignalBatch16D(

        fit,

        sequence_scaler,

        static_scaler,

        action_scaler,

        batch_size=BATCH_SIZE_16D,

        shuffle=True,

        seed=SEED_16D + fold_id
    )

    early_batches = SignalBatch16D(

        early,

        sequence_scaler,

        static_scaler,

        action_scaler,

        batch_size=BATCH_SIZE_16D,

        shuffle=False
    )

    # Validate one actual training batch.

    bx, by, bw = train_batches[0]

    check_16D(

        f"Fold {fold_id}: equal signal loss weights",

        np.allclose(

            bw["net_r"].sum(axis=1),

            bw["net_r"].shape[1]
        )
    )

    check_16D(

        f"Fold {fold_id}: finite batch inputs",

        all(

            np.isfinite(x).all()

            for x in bx.values()
        )
    )

    keras.backend.clear_session()

    gc.collect()

    model = build_model_16D(
        SEED_16D + fold_id
    )

    model_path = (
        fold_dir / "Dynamic_GRU_Best.keras"
    )

    callbacks = [

        keras.callbacks.EarlyStopping(

            monitor="val_loss",

            patience=PATIENCE_16D,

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

        epochs=MAX_EPOCHS_16D,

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

    check_16D(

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

    save_csv_16D(

        history_df,

        fold_dir / "Training_History.csv"
    )

    check_16D(

        f"Fold {fold_id}: best model saved",

        model_path.is_file()
    )

    saved_16D.append(model_path)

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

            decision_times_16D.iloc[int(i)]
    )

    for signal_row in evaluation:

        signal_row = int(signal_row)

        positions = group_positions_16D[
            signal_row
        ]

        seq = X_SEQ_16D[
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

            X_STATIC_16D[
                signal_row:signal_row + 1
            ]

        ).astype(np.float32)

        actions = action_scaler.transform(

            X_ACTION_FLAT_16D[positions]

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

            * POINTS_SCALE_16D
        )

        # ----------------------------------------------------
        # FROZEN SELECTION
        # ----------------------------------------------------
        # Primary objective: expected net points.
        #
        # Original setup is candidate position zero.
        # No fill threshold.
        # No probability gate.
        # No forced NO_TRADE.
        #
        # If all alternatives are worse than original,
        # retain the original setup.
        # ----------------------------------------------------

        best_local = int(
            np.argmax(expected_points)
        )

        selected_position = int(
            positions[best_local]
        )

        selected = feature_frame_16D.iloc[
            selected_position
        ]

        signal = signal_index_16D.iloc[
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
                feature_frame_16D.iloc[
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

        pred_frame = feature_frame_16D.iloc[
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

    check_16D(

        f"Fold {fold_id}: one decision per situation",

        len(decisions_df) == len(evaluation)

        and decisions_df[
            "Signal_ID"
        ].is_unique
    )

    check_16D(

        f"Fold {fold_id}: all candidate predictions",

        len(predictions_df)

        == sum(

            len(group_positions_16D[int(i)])

            for i in evaluation
        )
    )

    check_16D(

        f"Fold {fold_id}: original direction preserved",

        not decisions_df[
            "DL_Direction_Override"
        ].any()

        and not decisions_df[
            "Additional_NO_TRADE_Gate"
        ].any()
    )

    # Freeze decisions before joining realized outcomes.

    save_joblib_16D(

        decisions_df,

        fold_dir
        / "Dynamic_GRU_Fold_Decisions.joblib"
    )

    save_joblib_16D(

        predictions_df,

        fold_dir
        / "Dynamic_GRU_Fold_Predictions.joblib"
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

    training_summary_16D.append(
        fold_record
    )

    save_json_16D(

        fold_record,

        fold_dir / "Fold_Checkpoint.json"
    )

    all_decisions_16D.append(
        decisions_df
    )

    all_predictions_16D.append(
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

decisions_16D = pd.concat(

    all_decisions_16D,

    ignore_index=True
)

predictions_16D = pd.concat(

    all_predictions_16D,

    ignore_index=True
)

training_results_16D = pd.DataFrame(
    training_summary_16D
)

check_16D(

    "383 chronological customized decisions",

    len(decisions_16D) == 383

    and decisions_16D["Signal_ID"].is_unique
)

check_16D(

    "Exactly one selected candidate per situation",

    predictions_16D.groupby(
        "Signal_ID"
    )["Selected"].sum().eq(1).all()
)

check_16D(

    "No evaluation outcomes used for decisions",

    not decisions_16D[
        "Evaluation_Outcome_Used"
    ].any()
)

save_joblib_16D(

    decisions_16D,

    RUN_16D
    / "Dynamic_GRU_Chronological_Decisions.joblib"
)

save_joblib_16D(

    predictions_16D,

    RUN_16D
    / "Dynamic_GRU_Chronological_Predictions.joblib"
)

save_csv_16D(

    training_results_16D,

    RUN_16D / "Training_Summary.csv"
)

print("\n--- CHRONOLOGICAL TRAINING SUMMARY ---")

print(

    training_results_16D

    .round(5)

    .to_string(index=False)
)


# ============================================================
# 15. JOIN OUTCOMES AFTER DECISIONS ARE FROZEN
# ============================================================

economic_columns_16D = [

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

economic_lookup_16D = labels_16D[
    economic_columns_16D
].copy()

selected_evidence_16D = decisions_16D.merge(

    economic_lookup_16D,

    left_on="Selected_Candidate_ID",

    right_on="Candidate_ID",

    how="left",

    validate="one_to_one"
)

original_evidence_16D = decisions_16D.merge(

    economic_lookup_16D,

    left_on="Original_Candidate_ID",

    right_on="Candidate_ID",

    how="left",

    validate="one_to_one"
)

check_16D(

    "Selected and original outcomes recovered",

    len(selected_evidence_16D) == 383

    and len(original_evidence_16D) == 383

    and selected_evidence_16D[
        "Net_R"
    ].notna().all()

    and original_evidence_16D[
        "Net_R"
    ].notna().all()
)

selected_evidence_16D[
    "Research_Arm"
] = "DYNAMIC_GRU"

original_evidence_16D[
    "Research_Arm"
] = "ORIGINAL_CONTROL"

isolated_comparison_16D = pd.concat(

    [

        original_evidence_16D,

        selected_evidence_16D
    ],

    ignore_index=True
)


# ============================================================
# 16. ISOLATED ECONOMIC DIAGNOSTICS
# ============================================================

def pf_16D(values):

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


def metrics_16D(frame):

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

            pf_16D(frame["Net_R"]),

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


fold_economic_rows_16D = []

for (fold, arm), frame in (

    isolated_comparison_16D.groupby(

        ["Fold", "Research_Arm"]
    )
):

    fold_economic_rows_16D.append({

        "Fold": fold,

        "Research_Arm": arm,

        **metrics_16D(frame).to_dict()
    })

fold_economic_16D = pd.DataFrame(
    fold_economic_rows_16D
)

overall_economic_16D = pd.DataFrame([

    {

        "Research_Arm": arm,

        **metrics_16D(frame).to_dict()
    }

    for arm, frame in

    isolated_comparison_16D.groupby(
        "Research_Arm"
    )
])

strategy_economic_16D = pd.DataFrame([

    {

        "Strategy": strategy,

        "Research_Arm": arm,

        **metrics_16D(frame).to_dict()
    }

    for (strategy, arm), frame in

    isolated_comparison_16D.groupby(

        ["Strategy", "Research_Arm"]
    )
])

print("\n--- FOLD-WISE ISOLATED ECONOMICS ---")

print(

    fold_economic_16D

    .round(4)

    .to_string(index=False)
)

print("\n--- OVERALL ISOLATED ECONOMICS ---")

print(

    overall_economic_16D

    .round(4)

    .to_string(index=False)
)

print("\n--- STRATEGY-WISE ISOLATED ECONOMICS ---")

print(

    strategy_economic_16D

    .round(4)

    .to_string(index=False)
)


# ============================================================
# 17. ORIGINAL TRADE PRESERVATION
# ============================================================

paired_16D = original_evidence_16D[

    [

        "Fold",

        "Signal_ID",

        "Filled",

        "Outcome",

        "Net_R",

        "Net_Points"
    ]

].merge(

    selected_evidence_16D[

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

original_winners_16D = (

    paired_16D["Net_R_Original"].gt(0)
)

dl_winners_16D = (

    paired_16D["Net_R_DL"].gt(0)
)

original_fills_16D = (

    paired_16D["Filled_Original"]
    .astype(bool)
)

dl_fills_16D = (

    paired_16D["Filled_DL"]
    .astype(bool)
)

retained_winners_16D = int(

    (
        original_winners_16D
        & dl_winners_16D
    ).sum()
)

lost_winners_16D = int(

    (
        original_winners_16D
        & ~dl_winners_16D
    ).sum()
)

corrected_stops_16D = int(

    (

        paired_16D[
            "Outcome_Original"
        ].eq("STOP")

        & dl_winners_16D

    ).sum()
)

print("\n--- ORIGINAL OPPORTUNITY PRESERVATION ---")

print(
    "Original executions:",
    int(original_fills_16D.sum())
)

print(
    "DL executions:",
    int(dl_fills_16D.sum())
)

print(
    "Original winners:",
    int(original_winners_16D.sum())
)

print(
    "Retained original winners:",
    retained_winners_16D
)

print(
    "Lost original winners:",
    lost_winners_16D
)

print(
    "Original stops converted to winners:",
    corrected_stops_16D
)

print(
    "Lost original fills:",

    int(

        (
            original_fills_16D
            & ~dl_fills_16D
        ).sum()
    )
)

print(
    "Newly executed opportunities:",

    int(

        (
            ~original_fills_16D
            & dl_fills_16D
        ).sum()
    )
)


# ============================================================
# 18. CUSTOMIZED SETUP CHARACTERISTICS
# ============================================================

customization_summary_16D = (

    decisions_16D.groupby("Strategy")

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

    customization_summary_16D

    .round(4)

    .to_string(index=False)
)

print("\n--- SAMPLE DL CUSTOMIZED TRADES ---")

print(

    decisions_16D[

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

original_net_r_16D = float(

    original_evidence_16D["Net_R"].sum()
)

dl_net_r_16D = float(

    selected_evidence_16D["Net_R"].sum()
)

original_points_16D = float(

    original_evidence_16D["Net_Points"].sum()
)

dl_points_16D = float(

    selected_evidence_16D["Net_Points"].sum()
)

takeaway_16D = {

    "Original_Situations": 637,

    "Chronological_Evaluation_Situations": 383,

    "Evaluation_Candidate_Predictions":
        int(len(predictions_16D)),

    "Customized_Setups":

        int(

            decisions_16D[
                "Alternative_Selected"
            ].sum()
        ),

    "Original_Isolated_Net_R":
        original_net_r_16D,

    "DL_Isolated_Net_R":
        dl_net_r_16D,

    "Isolated_Net_R_Improvement":

        dl_net_r_16D
        - original_net_r_16D,

    "Original_Isolated_Net_Points":
        original_points_16D,

    "DL_Isolated_Net_Points":
        dl_points_16D,

    "Isolated_Net_Points_Improvement":

        dl_points_16D
        - original_points_16D,

    "Original_Isolated_Executions":

        int(original_fills_16D.sum()),

    "DL_Isolated_Executions":

        int(dl_fills_16D.sum()),

    "Retained_Original_Winners":
        retained_winners_16D,

    "Lost_Original_Winners":
        lost_winners_16D,

    "Corrected_Original_Stops":
        corrected_stops_16D,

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

for key, value in takeaway_16D.items():

    print(f"{key}: {value}")


# ============================================================
# 20. SAVE RESTART-SAFE RESEARCH OUTPUTS
# ============================================================

save_joblib_16D(

    isolated_comparison_16D,

    RUN_16D
    / "Dynamic_GRU_Isolated_Evaluation.joblib"
)

save_joblib_16D(

    paired_16D,

    RUN_16D
    / "Dynamic_GRU_Paired_Economic_Evidence.joblib"
)

save_csv_16D(

    fold_economic_16D,

    RUN_16D
    / "Fold_Isolated_Economics.csv"
)

save_csv_16D(

    overall_economic_16D,

    RUN_16D
    / "Overall_Isolated_Economics.csv"
)

save_csv_16D(

    strategy_economic_16D,

    RUN_16D
    / "Strategy_Isolated_Economics.csv"
)

save_csv_16D(

    customization_summary_16D,

    RUN_16D
    / "DL_Customization_Summary.csv"
)

save_csv_16D(

    pd.DataFrame(audit_16D),

    RUN_16D
    / "Training_Validation.csv"
)

save_json_16D(

    takeaway_16D,

    RUN_16D
    / "Economic_Takeaway.json"
)

manifest_output_16D = {

    "Cell16D_Passed": True,

    "Partition": "TRAIN",

    "Stage": 5,

    "Total_Stages": 8,

    "Run_Directory":

        str(
            RUN_16D.relative_to(ROOT_16D)
        ),

    "Original_Opportunities": 637,

    "Original_Strategies": 5,

    "Evaluation_Opportunities": 383,

    "Dynamic_GRU_Training_Completed": True,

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
        takeaway_16D,

    "Artifacts": [

        {

            "Path":

                str(
                    path.relative_to(ROOT_16D)
                ),

            "SHA256":
                sha256_16D(path)
        }

        for path in saved_16D
    ]
}

save_json_16D(

    manifest_output_16D,

    CONFIG_16D
    / "Cell16D_Checkpoint_Manifest.json"
)


# ============================================================
# 21. FINAL RESULT
# ============================================================

runtime_16D = (

    time.perf_counter() - START_16D
)

print("\n" + "=" * 75)

print("CELL 16D — FINAL RESULT")

print("=" * 75)

print("Technical execution: PASSED")

print(

    "Validation checks:",

    f"{sum(x['Passed'] for x in audit_16D)}"

    f"/{len(audit_16D)}"
)

print("Original situations: 637")

print("Chronological evaluation situations: 383")

print("New GRU models trained: 3")

print(

    "Customized setups:",

    int(

        decisions_16D[
            "Alternative_Selected"
        ].sum()
    )
)

print(

    "Original isolated net R:",

    round(original_net_r_16D, 6)
)

print(

    "DL isolated net R:",

    round(dl_net_r_16D, 6)
)

print(

    "Isolated net R improvement:",

    round(

        dl_net_r_16D
        - original_net_r_16D,

        6
    )
)

print(

    "Corrected original stops:",

    corrected_stops_16D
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

print("Artifacts saved:", len(saved_16D))

print(f"Runtime: {runtime_16D:.2f} seconds")

print(

    "\nNEXT: Cell 16E — Dynamic DL "

    "Portfolio Profitability Validation."
)

print("=" * 75)