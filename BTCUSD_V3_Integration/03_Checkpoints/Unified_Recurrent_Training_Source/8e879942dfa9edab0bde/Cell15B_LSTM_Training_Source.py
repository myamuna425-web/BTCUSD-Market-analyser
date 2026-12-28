# ============================================================
# BTCUSD V3 — ML + DL INTEGRATION
# STAGE 4 OF 8
# CELL 15B — LSTM STRATEGY-SPECIFIC SETUP RECOGNITION
# ============================================================

import os
import time
import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

import tensorflow as tf

from tensorflow import keras
from tensorflow.keras import layers, regularizers
from sklearn.preprocessing import StandardScaler

START_15B = time.perf_counter()

print("=" * 80)
print("CELL 15B — LSTM STRATEGY-SPECIFIC SETUP RECOGNITION")
print("=" * 80)

# ============================================================
# 1. RESEARCH CONFIGURATION
# ============================================================

SEED = 1501
LOOKBACK = 32
LSTM_UNITS = 16
DROPOUT = 0.20
MAX_EPOCHS = 60
PATIENCE = 8
BATCH_SIZE = 16
LEARNING_RATE = 0.001
L2_RATE = 0.001

N_SIGNALS = 637
N_ACTIONS = 111

CONTROL = "ORIGINAL_CONTROL__CONTROL"

EMBARGO = pd.Timedelta(hours=12)

TOL = 1e-8

keras.utils.set_random_seed(SEED)

try:
    tf.config.experimental.enable_op_determinism()
except Exception:
    pass

cwd = Path.cwd().resolve()

PROJECT_ROOT = next(
    (
        p for p in [cwd, *cwd.parents]
        if (p / "BTCUSD_V3_Integration").is_dir()
    ),
    None
)

assert PROJECT_ROOT is not None

V3_ROOT = PROJECT_ROOT / "BTCUSD_V3_Integration"

CONFIG_DIR = V3_ROOT / "06_Configuration"
MODEL_DIR = V3_ROOT / "02_Models"

print("TensorFlow:", tf.__version__)
print("Keras:", keras.__version__)
print("GPU devices:", len(tf.config.list_physical_devices("GPU")))

# ============================================================
# 2. CHECKPOINT UTILITIES
# ============================================================

def sha256_15B(path):

    h = hashlib.sha256()

    with Path(path).open("rb") as f:

        for block in iter(
            lambda: f.read(1048576), b""
        ):
            h.update(block)

    return h.hexdigest()


def read_json_15B(path):

    return json.loads(
        Path(path).read_text(encoding="utf-8")
    )


def save_json_15B(data, path):

    path = Path(path)

    temp = path.with_suffix(".tmp")

    temp.write_text(
        json.dumps(data, indent=2, default=str),
        encoding="utf-8"
    )

    temp.replace(path)


def save_joblib_15B(data, path):

    path = Path(path)

    temp = path.with_suffix(".tmp")

    joblib.dump(data, temp, compress=3)

    temp.replace(path)


def relative_15B(path):

    return str(
        Path(path).resolve().relative_to(PROJECT_ROOT)
    )


def manifest_15B(cell):

    path = (
        CONFIG_DIR
        / f"Cell{cell}_Checkpoint_Manifest.json"
    )

    manifest = read_json_15B(path)

    assert manifest.get(
        f"Cell{cell}_Passed"
    ) is True, cell

    assert manifest.get(
        "Partition", "TRAIN"
    ) == "TRAIN"

    return manifest


def artifact_15B(manifest, filename):

    matches = [
        item
        for item in manifest["Artifacts"]
        if Path(item["Path"]).name == filename
    ]

    assert len(matches) == 1, filename

    item = matches[0]

    path = PROJECT_ROOT / item["Path"]

    assert path.is_file(), path

    assert sha256_15B(path) == item["SHA256"], path

    return path


# ============================================================
# 3. VERIFY TRAINING AUTHORIZATION
# ============================================================

m14B = manifest_15B("14B")
m14A = manifest_15B("14A")
m13B = manifest_15B("13B")

assert m14B["Stage_3_Fully_Completed"]

assert m14B["DL_Research_Dataset_Ready"]

assert m14B[
    "Conditional_Research_Training_Authorized"
]

assert not m14B[
    "Production_Integration_Authorized"
]

ready_path = artifact_15B(
    m14B,
    "V3_TRAIN_Unified_DL_Ready.joblib"
)

contract_path = artifact_15B(
    m14B,
    "Unified_DL_Training_Contract.json"
)

isolated_path = artifact_15B(
    m13B,
    "V3_TRAIN_Unified_Isolated_Outcomes.joblib"
)

portfolio_path = artifact_15B(
    m13B,
    "V3_TRAIN_Unified_Portfolio_Outcomes.joblib"
)

static_path = artifact_15B(
    m14A,
    "V3_TRAIN_Strategy_Specific_Portfolio_Evaluation.joblib"
)

print("[PASS] Conditional LSTM research authorized")

# ============================================================
# 4. VERIFY ORIGINAL MODEL INTEGRITY
# ============================================================

model_manifest = read_json_15B(
    CONFIG_DIR / "Cell02_Recovery_Manifest.json"
)

model_records = []

for group in ["ML_Models", "DL_Models"]:

    for item in model_manifest[group]:

        path = PROJECT_ROOT / item["Path"]

        passed = (
            path.is_file()
            and sha256_15B(path) == item["SHA256"]
        )

        model_records.append({

            "Model": path.name,
            "Group": group,
            "Path": item["Path"],
            "SHA256": item["SHA256"],
            "Initial_Hash_Match": passed
        })

model_integrity_15B_df = pd.DataFrame(
    model_records
)

assert len(model_integrity_15B_df) == 18

assert model_integrity_15B_df[
    "Initial_Hash_Match"
].all()

print("[PASS] All 18 original models preserved")

# ============================================================
# 5. LOAD PERMANENT LEARNING PACKAGE
# ============================================================

package = joblib.load(ready_path)

previous_contract = read_json_15B(contract_path)

signal_index = package[
    "Signal_Index"
].copy().reset_index(drop=True)

signal_index["Decision_Time"] = pd.to_datetime(
    signal_index["Decision_Time"],
    utc=True
)

config_order = list(
    package["Configuration_Order"]
)

control_position = int(
    package["Control_Position"]
)

assert config_order[control_position] == CONTROL

X_SEQ = np.asarray(
    package["X_Sequences"][LOOKBACK],
    dtype=np.float32
)

X_SIGNAL = np.asarray(
    package["X_Signal"],
    dtype=np.float32
)

X_ACTION = np.asarray(
    package["X_Action"],
    dtype=np.float32
)

Y = package["Y_Action"]

PAIR = package["Pairwise_Targets"]

folds = package["Folds"]

action_masks = package["Action_Masks"]

assert X_SEQ.shape == (637, 32, 51)

assert X_SIGNAL.shape == (637, 12)

assert X_ACTION.shape == (637, 111, 11)

assert len(config_order) == 111

assert len(signal_index) == 637

assert signal_index["Signal_ID"].is_unique

assert signal_index["Partition"].eq("TRAIN").all()

assert len(folds) == 3

for array in [X_SEQ, X_SIGNAL, X_ACTION]:

    assert np.isfinite(array).all()

print("[PASS] All causal learning inputs recovered")

# ============================================================
# 6. DEFINE MULTI-TASK LEARNING TARGETS
# ============================================================

TARGETS = {

    "net_r":
        Y["Y_Net_R"],

    "advantage":
        PAIR["Net_R_Advantage"],

    "fill":
        PAIR["Candidate_Fill"],

    "lost_fill":
        PAIR["Lost_Original_Fill"],

    "lost_winner":
        PAIR["Lost_Original_Winner"],

    "corrected_stop":
        PAIR["Corrected_Original_Stop"],

    "net_winner":
        PAIR["Candidate_Net_Winner"]
}

REGRESSION_HEADS = [
    "net_r",
    "advantage"
]

CLASSIFICATION_HEADS = [
    "fill",
    "lost_fill",
    "lost_winner",
    "corrected_stop",
    "net_winner"
]

for name, values in TARGETS.items():

    values = np.asarray(
        values,
        dtype=np.float32
    )

    assert values.shape == (637, 111)

    assert np.isfinite(values).all()

    if name in CLASSIFICATION_HEADS:

        assert np.isin(values, [0, 1]).all()

    TARGETS[name] = values

LOSS_WEIGHTS = {

    "net_r": 1.0,

    "advantage": 1.0,

    "fill": 0.25,

    "lost_fill": 0.25,

    "lost_winner": 0.50,

    "corrected_stop": 0.10,

    "net_winner": 0.25
}

print("[PASS] Seven LSTM learning objectives prepared")

# ============================================================
# 7. VERIFY CHRONOLOGICAL PARTITIONS
# ============================================================

fold_audit_records = []

seen_eval = set()

for fold in folds:

    number = int(fold["Fold"])

    fit = np.asarray(
        fold["Fit_Indices"], dtype=int
    )

    early = np.asarray(
        fold["Early_Stop_Indices"], dtype=int
    )

    evaluation = np.asarray(
        fold["Evaluation_Indices"], dtype=int
    )

    for idx in [fit, early, evaluation]:

        assert len(idx) > 0

        assert len(np.unique(idx)) == len(idx)

        assert idx.min() >= 0

        assert idx.max() < 637

    assert not set(fit) & set(early)

    assert not set(fit) & set(evaluation)

    assert not set(early) & set(evaluation)

    fit_end = signal_index.iloc[fit][
        "Decision_Time"
    ].max()

    early_start = signal_index.iloc[early][
        "Decision_Time"
    ].min()

    early_end = signal_index.iloc[early][
        "Decision_Time"
    ].max()

    eval_start = signal_index.iloc[evaluation][
        "Decision_Time"
    ].min()

    assert fit_end + EMBARGO <= early_start

    assert early_end + EMBARGO <= eval_start

    assert not seen_eval & set(evaluation)

    seen_eval.update(evaluation)

    mask = np.asarray(
        action_masks[number],
        dtype=bool
    )

    assert mask.shape == (637, 111)

    assert mask[:, control_position].all()

    assert mask.sum(axis=1).max() <= 2

    fold_audit_records.append({

        "Fold": number,

        "Fit_Signals": len(fit),

        "Early_Stop_Signals": len(early),

        "Evaluation_Signals": len(evaluation),

        "Fit_Action_Records": len(fit) * 111,

        "Eligible_Evaluation_Actions":
            int(mask[evaluation].sum()),

        "Embargo_Passed": True
    })

fold_audit_15B_df = pd.DataFrame(
    fold_audit_records
)

assert len(seen_eval) == 383

assert fold_audit_15B_df[
    "Eligible_Evaluation_Actions"
].sum() == 744

print("\n--- CHRONOLOGICAL TRAINING AUDIT ---")

print(
    fold_audit_15B_df.to_string(index=False)
)

# ============================================================
# 8. CREATE NEW LSTM RESEARCH DIRECTORY
# ============================================================

RUN_ID = pd.Timestamp.now(
    tz="UTC"
).strftime("%Y%m%d_%H%M%S_%f")

RUN_DIR = (

    MODEL_DIR

    / "Unified_LSTM_Setup_Recognition"

    / RUN_ID
)

RUN_DIR.mkdir(
    parents=True,
    exist_ok=False
)

saved = []

print("\nNew model directory:", RUN_DIR)

# ============================================================
# 9. FREEZE TRAINING CONTRACT
# ============================================================

training_contract = {

    "Model_Type": "LSTM",

    "Partition": "TRAIN",

    "Lookback": LOOKBACK,

    "Sequence_Features": 51,

    "Signal_Features": 12,

    "Action_Features": 11,

    "LSTM_Units": LSTM_UNITS,

    "Dropout": DROPOUT,

    "L2": L2_RATE,

    "Max_Epochs": MAX_EPOCHS,

    "Patience": PATIENCE,

    "Batch_Size_Signals": BATCH_SIZE,

    "Learning_Rate": LEARNING_RATE,

    "Loss_Weights": LOSS_WEIGHTS,

    "Random_Seed": SEED,

    "Training_Actions":
        "ALL_111_ACTIONS_PER_FIT_SIGNAL",

    "Early_Stop_Actions":
        "FROZEN_ELIGIBLE_ACTIONS_ONLY",

    "Inference_Actions":
        "FROZEN_STRATEGY_SPECIFIC_MASK",

    "Selection_Rule":
        "ALTERNATIVE_IF_PREDICTED_NET_R_ADVANTAGE_POSITIVE",

    "Fallback":
        "ORIGINAL_CONTROL",

    "Auxiliary_Heads_Used_As_Trade_Gates": False,

    "Scaling":
        "FIT_ONLY",

    "Additional_NO_TRADE_Gate": False,

    "DL_Direction_Override": False,

    "Original_Models_Modified": False,

    "Economic_Approval": False,

    "Production_Integration_Authorized": False
}

training_contract_path = (
    RUN_DIR / "Frozen_LSTM_Training_Contract.json"
)

save_json_15B(
    training_contract,
    training_contract_path
)

saved.append(training_contract_path)

# ============================================================
# 10. FIT-ONLY FEATURE SCALING
# ============================================================

def scale_inputs_15B(fit_idx):

    sequence_scaler = StandardScaler()

    signal_scaler = StandardScaler()

    action_scaler = StandardScaler()

    # Fit only on chronological fitting signals.

    sequence_scaler.fit(

        X_SEQ[fit_idx].reshape(-1, 51)
    )

    signal_scaler.fit(

        X_SIGNAL[fit_idx]
    )

    action_scaler.fit(

        X_ACTION[fit_idx].reshape(-1, 11)
    )

    sequence_scaled = sequence_scaler.transform(

        X_SEQ.reshape(-1, 51)

    ).reshape(X_SEQ.shape).astype(np.float32)

    signal_scaled = signal_scaler.transform(

        X_SIGNAL

    ).astype(np.float32)

    action_scaled = action_scaler.transform(

        X_ACTION.reshape(-1, 11)

    ).reshape(X_ACTION.shape).astype(np.float32)

    for array in [

        sequence_scaled,

        signal_scaled,

        action_scaled
    ]:

        assert np.isfinite(array).all()

    scalers = {

        "Sequence_Scaler": sequence_scaler,

        "Signal_Scaler": signal_scaler,

        "Action_Scaler": action_scaler,

        "Fit_Indices": fit_idx.copy(),

        "Fit_Signal_IDs":

            signal_index.iloc[fit_idx][
                "Signal_ID"
            ].tolist(),

        "Signal_Feature_Names":

            package["Signal_Feature_Names"],

        "Action_Feature_Names":

            package["Action_Feature_Names"],

        "Sequence_Provenance":

            "VERIFIED_CELL14B"
    }

    return (

        sequence_scaled,

        signal_scaled,

        action_scaled,

        scalers
    )


# ============================================================
# 11. BUILD COMPACT MULTI-TASK LSTM
# ============================================================

def build_lstm_15B():

    reg = regularizers.l2(L2_RATE)

    sequence_input = keras.Input(

        shape=(LOOKBACK, 51),

        name="sequence"
    )

    signal_input = keras.Input(

        shape=(12,),

        name="signal"
    )

    action_input = keras.Input(

        shape=(111, 11),

        name="action"
    )

    # Encode each market situation once.

    sequence_encoded = layers.LSTM(

        LSTM_UNITS,

        dropout=DROPOUT,

        recurrent_dropout=0.0,

        kernel_regularizer=reg,

        recurrent_regularizer=reg,

        name="market_lstm"

    )(sequence_input)

    signal_encoded = layers.Dense(

        8,

        activation="relu",

        kernel_regularizer=reg,

        name="signal_encoder"

    )(signal_input)

    market_context = layers.Concatenate()(

        [sequence_encoded, signal_encoded]
    )

    market_context = layers.Dropout(

        DROPOUT

    )(market_context)

    # Share the same market context across 111 actions.

    repeated_context = layers.RepeatVector(

        N_ACTIONS

    )(market_context)

    action_encoded = layers.Dense(

        8,

        activation="relu",

        kernel_regularizer=reg,

        name="action_encoder"

    )(action_input)

    combined = layers.Concatenate()(

        [repeated_context, action_encoded]
    )

    combined = layers.Dense(

        16,

        activation="relu",

        kernel_regularizer=reg,

        name="combined_dense"

    )(combined)

    combined = layers.Dropout(

        DROPOUT

    )(combined)

    outputs = {}

    for name in REGRESSION_HEADS:

        outputs[name] = layers.Dense(

            1,

            activation="linear",

            name=name

        )(combined)

    for name in CLASSIFICATION_HEADS:

        outputs[name] = layers.Dense(

            1,

            activation="sigmoid",

            name=name

        )(combined)

    model = keras.Model(

        inputs={

            "sequence": sequence_input,

            "signal": signal_input,

            "action": action_input
        },

        outputs=outputs,

        name="Unified_LSTM_Setup_Recognition"
    )

    losses = {

        name: keras.losses.Huber(delta=1.0)

        for name in REGRESSION_HEADS
    }

    losses.update({

        name: keras.losses.BinaryCrossentropy()

        for name in CLASSIFICATION_HEADS
    })

    model.compile(

        optimizer=keras.optimizers.Adam(

            learning_rate=LEARNING_RATE,

            clipnorm=1.0
        ),

        loss=losses,

        loss_weights=LOSS_WEIGHTS
    )

    return model


# ============================================================
# 12. INPUT AND TARGET HELPERS
# ============================================================

def inputs_15B(indices, seq, sig, act):

    return {

        "sequence": seq[indices],

        "signal": sig[indices],

        "action": act[indices]
    }


def targets_15B(indices):

    return {

        name: values[indices, :, None]

        for name, values in TARGETS.items()
    }


def weights_15B(mask):

    mask = np.asarray(
        mask,
        dtype=np.float32
    )

    counts = mask.sum(
        axis=1,
        keepdims=True
    )

    assert np.all(counts > 0)

    # Equal total weight per market situation.
    # Normalize because Keras reduces over the action axis.

    weights = mask * (
        N_ACTIONS / counts
    )

    return {

        name: weights.copy()

        for name in TARGETS
    }


# ============================================================
# 13. TRAINING PROGRESS CALLBACK
# ============================================================

class TrainingProgress15B(keras.callbacks.Callback):

    def __init__(self, fold_number):

        super().__init__()

        self.fold_number = fold_number

        self.started = time.perf_counter()

    def on_epoch_end(self, epoch, logs=None):

        logs = logs or {}

        elapsed = (
            time.perf_counter() - self.started
        )

        print(

            f"Fold {self.fold_number} | "

            f"Epoch {epoch + 1:02d}/{MAX_EPOCHS} | "

            f"Loss={logs.get('loss', np.nan):.5f} | "

            f"Val_Loss={logs.get('val_loss', np.nan):.5f} | "

            f"Elapsed={elapsed:.1f}s",

            flush=True
        )


# ============================================================
# 14. FROZEN SETUP SELECTION FUNCTION
# ============================================================

def select_setup_15B(
    predicted_advantage,
    eligible_mask,
    control_position
):

    scores = np.asarray(

        predicted_advantage,

        dtype=float
    )

    eligible_mask = np.asarray(

        eligible_mask,

        dtype=bool
    )

    assert scores.shape == eligible_mask.shape

    assert eligible_mask[
        control_position
    ]

    assert np.isfinite(scores).all()

    # The original setup has exactly zero advantage
    # relative to itself.

    scores = scores.copy()

    scores[control_position] = 0.0

    scores[~eligible_mask] = -np.inf

    best = int(np.argmax(scores))

    if scores[best] <= 0:

        return control_position

    return best


# Synthetic selection tests.

test_mask = np.array([True, True, False])

assert select_setup_15B(
    [0, 0.5, 10],
    test_mask,
    0
) == 1

assert select_setup_15B(
    [0, -0.5, 10],
    test_mask,
    0
) == 0

assert select_setup_15B(
    [0, 0, 10],
    test_mask,
    0
) == 0

assert select_setup_15B(
    [0, 1, 10],
    [True, False, False],
    0
) == 0

print("[PASS] Four setup selection tests passed")

# ============================================================
# 15. TRAIN LSTM ACROSS CHRONOLOGICAL FOLDS
# ============================================================

prediction_records = []

decision_records = []

training_records = []

support_records = []

scaling_records = []

for fold in folds:

    fold_start = time.perf_counter()

    number = int(fold["Fold"])

    print("\n" + "=" * 70)

    print(f"LSTM TRAINING — FOLD {number}")

    print("=" * 70)

    fit_idx = np.asarray(

        fold["Fit_Indices"],

        dtype=int
    )

    early_idx = np.asarray(

        fold["Early_Stop_Indices"],

        dtype=int
    )

    eval_idx = np.asarray(

        fold["Evaluation_Indices"],

        dtype=int
    )

    mask = np.asarray(

        action_masks[number],

        dtype=bool
    )

    fold_dir = RUN_DIR / f"Fold_{number}"

    fold_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    # --------------------------------------------------------
    # A. Fit-only scaling
    # --------------------------------------------------------

    seq, sig, act, scalers = scale_inputs_15B(
        fit_idx
    )

    scaler_path = fold_dir / "Fit_Only_Scalers.joblib"

    save_joblib_15B(
        scalers,
        scaler_path
    )

    saved.append(scaler_path)

    scaling_records.append({

        "Fold": number,

        "Fit_Signals": len(fit_idx),

        "Early_Stop_Signals_Used_In_Scaling": 0,

        "Evaluation_Signals_Used_In_Scaling": 0,

        "Fit_Only_Scaling": True
    })

    # --------------------------------------------------------
    # B. Learning support
    # --------------------------------------------------------

    for name in CLASSIFICATION_HEADS:

        values = TARGETS[name][fit_idx]

        positive = int(values.sum())

        support_records.append({

            "Fold": number,

            "Target": name,

            "Positive_Examples": positive,

            "Negative_Examples":

                int(values.size - positive),

            "Positive_Rate_Pct":

                float(100 * values.mean()),

            "Both_Classes_Present":

                bool(
                    positive > 0
                    and positive < values.size
                )
        })

    # --------------------------------------------------------
    # C. Prepare grouped training inputs
    # --------------------------------------------------------

    train_x = inputs_15B(
        fit_idx, seq, sig, act
    )

    train_y = targets_15B(fit_idx)

    early_x = inputs_15B(
        early_idx, seq, sig, act
    )

    early_y = targets_15B(early_idx)

    # All fitting actions provide learning evidence.

    train_weights = weights_15B(

        np.ones(
            (len(fit_idx), 111),
            dtype=bool
        )
    )

    # Early stopping evaluates only eligible setups.

    early_weights = weights_15B(

        mask[early_idx]
    )

    # --------------------------------------------------------
    # D. Create a fresh LSTM model
    # --------------------------------------------------------

    keras.backend.clear_session()

    keras.utils.set_random_seed(
        SEED + number
    )

    model = build_lstm_15B()

    parameter_count = model.count_params()

    print("Model parameters:", parameter_count)

    print("Fit signals:", len(fit_idx))

    print("Early-stop signals:", len(early_idx))

    print("Evaluation signals:", len(eval_idx))

    print("Fit action records:", len(fit_idx) * 111)

    best_model_path = fold_dir / "LSTM_Best.keras"

    callbacks = [

        keras.callbacks.EarlyStopping(

            monitor="val_loss",

            patience=PATIENCE,

            min_delta=0.0,

            restore_best_weights=True
        ),

        keras.callbacks.ModelCheckpoint(

            filepath=str(best_model_path),

            monitor="val_loss",

            save_best_only=True
        ),

        keras.callbacks.TerminateOnNaN(),

        TrainingProgress15B(number)
    ]

    # --------------------------------------------------------
    # E. Train without evaluation data
    # --------------------------------------------------------

    history = model.fit(

        train_x,

        train_y,

        sample_weight=train_weights,

        validation_data=(

            early_x,

            early_y,

            early_weights
        ),

        epochs=MAX_EPOCHS,

        batch_size=BATCH_SIZE,

        shuffle=True,

        callbacks=callbacks,

        verbose=0
    )

    history_df = pd.DataFrame(
        history.history
    )

    assert len(history_df) > 0

    assert np.isfinite(
        history_df["loss"]
    ).all()

    assert np.isfinite(
        history_df["val_loss"]
    ).all()

    history_df.insert(

        0,

        "Epoch",

        np.arange(1, len(history_df) + 1)
    )

    history_path = fold_dir / "Training_History.csv"

    history_df.to_csv(
        history_path,
        index=False
    )

    saved.append(history_path)

    assert best_model_path.is_file()

    saved.append(best_model_path)

    best_epoch = int(

        history_df["val_loss"].idxmin() + 1
    )

    best_row = history_df.iloc[
        best_epoch - 1
    ]

    # --------------------------------------------------------
    # F. Reload and verify best model
    # --------------------------------------------------------

    best_model = keras.models.load_model(
        best_model_path
    )

    probe_x = inputs_15B(

        early_idx[:2],

        seq,

        sig,

        act
    )

    probe_original = model.predict(
        probe_x,
        verbose=0
    )

    probe_reloaded = best_model.predict(
        probe_x,
        verbose=0
    )

    for name in TARGETS:

        assert np.allclose(

            probe_original[name],

            probe_reloaded[name],

            atol=1e-5,

            rtol=1e-5
        ), name

    print("[PASS] Saved LSTM reload parity verified")

    # --------------------------------------------------------
    # G. Predict chronological evaluation signals
    # --------------------------------------------------------

    eval_x = inputs_15B(
        eval_idx, seq, sig, act
    )

    predictions = best_model.predict(

        eval_x,

        batch_size=BATCH_SIZE,

        verbose=0
    )

    predictions = {

        name: np.asarray(values).squeeze(-1)

        for name, values in predictions.items()
    }

    for name, values in predictions.items():

        assert values.shape == (
            len(eval_idx), 111
        )

        assert np.isfinite(values).all()

    # --------------------------------------------------------
    # H. Select one setup per market situation
    # --------------------------------------------------------

    # No realized evaluation outcomes enter this loop.

    fold_decisions = []

    fold_predictions = []

    for local_row, signal_row in enumerate(eval_idx):

        signal = signal_index.iloc[
            signal_row
        ]

        eligible = mask[signal_row]

        eligible_positions = np.flatnonzero(
            eligible
        )

        predicted_advantage = predictions[
            "advantage"
        ][local_row]

        selected_position = select_setup_15B(

            predicted_advantage,

            eligible,

            control_position
        )

        assert eligible[selected_position]

        selected_config = config_order[
            selected_position
        ]

        decision = {

            "Fold": number,

            "Signal_Row": int(signal_row),

            "Signal_ID": signal["Signal_ID"],

            "Decision_Time": signal["Decision_Time"],

            "Partition": "TRAIN",

            "Strategy": signal["Strategy"],

            "Original_Direction":

                signal["Original_Direction"],

            "Selected_Configuration":
                selected_config,

            "Selected_Position":
                selected_position,

            "Alternative_Selected":

                selected_position != control_position,

            "Predicted_Net_R":

                float(
                    predictions["net_r"][
                        local_row, selected_position
                    ]
                ),

            "Predicted_Advantage":

                float(
                    predicted_advantage[selected_position]
                )
                if selected_position != control_position
                else 0.0,

            "Eligible_Setups":
                len(eligible_positions),

            "Additional_NO_TRADE_Gate": False,

            "DL_Direction_Override": False,

            "Evaluation_Outcome_Used": False,

            "Trade_Authorized": False
        }

        fold_decisions.append(decision)

        for position in eligible_positions:

            record = {

                "Fold": number,

                "Signal_Row": int(signal_row),

                "Signal_ID": signal["Signal_ID"],

                "Decision_Time": signal["Decision_Time"],

                "Strategy": signal["Strategy"],

                "Configuration_ID":
                    config_order[position],

                "Configuration_Position":
                    int(position),

                "Selected":
                    position == selected_position
            }

            for name in TARGETS:

                record[f"Predicted_{name}"] = float(

                    predictions[name][
                        local_row, position
                    ]
                )

            fold_predictions.append(record)

    fold_decisions_df = pd.DataFrame(
        fold_decisions
    )

    fold_predictions_df = pd.DataFrame(
        fold_predictions
    )

    assert len(fold_decisions_df) == len(eval_idx)

    assert fold_decisions_df[
        "Signal_ID"
    ].is_unique

    # --------------------------------------------------------
    # I. Save permanent fold checkpoints
    # --------------------------------------------------------

    fold_decisions_path = (
        fold_dir / "LSTM_Fold_Decisions.joblib"
    )

    fold_predictions_path = (
        fold_dir / "LSTM_Fold_Predictions.joblib"
    )

    save_joblib_15B(
        fold_decisions_df,
        fold_decisions_path
    )

    save_joblib_15B(
        fold_predictions_df,
        fold_predictions_path
    )

    saved.extend([

        fold_decisions_path,

        fold_predictions_path
    ])

    fold_seconds = (

        time.perf_counter() - fold_start
    )

    training_record = {

        "Fold": number,

        "Parameters": parameter_count,

        "Epochs_Completed": len(history_df),

        "Best_Epoch": best_epoch,

        "Best_Train_Loss":

            float(best_row["loss"]),

        "Best_Validation_Loss":

            float(best_row["val_loss"]),

        "Validation_Train_Gap":

            float(
                best_row["val_loss"]
                - best_row["loss"]
            ),

        "Fit_Signals": len(fit_idx),

        "Early_Stop_Signals": len(early_idx),

        "Evaluation_Signals": len(eval_idx),

        "Alternative_Selected":

            int(
                fold_decisions_df[
                    "Alternative_Selected"
                ].sum()
            ),

        "Model_Reload_Parity": True,

        "Runtime_Seconds": fold_seconds
    }

    training_records.append(
        training_record
    )

    fold_manifest_path = (
        fold_dir / "Fold_Checkpoint.json"
    )

    fold_files = [

        scaler_path,

        best_model_path,

        history_path,

        fold_decisions_path,

        fold_predictions_path
    ]

    save_json_15B({

        "Fold": number,

        "Fold_Completed": True,

        "Training_Record": training_record,

        "Artifacts": [

            {

                "Path": relative_15B(path),

                "SHA256": sha256_15B(path)
            }

            for path in fold_files
        ]

    }, fold_manifest_path)

    saved.append(fold_manifest_path)

    prediction_records.extend(
        fold_predictions
    )

    decision_records.extend(
        fold_decisions
    )

    print("\n--- FOLD TRAINING SUMMARY ---")

    print("Best epoch:", best_epoch)

    print(

        "Best validation loss:",

        round(
            float(best_row["val_loss"]),
            6
        )
    )

    print(

        "Alternative selections:",

        training_record["Alternative_Selected"]
    )

    print(

        "Fold runtime:",

        round(fold_seconds, 2),

        "seconds"
    )

    print("[PASS] Fold checkpoint saved")

    del model, best_model

    del train_x, train_y

    del early_x, early_y

    keras.backend.clear_session()

# ============================================================
# 16. COMBINE FROZEN LSTM DECISIONS
# ============================================================

predictions_15B_df = pd.DataFrame(
    prediction_records
)

decisions_15B_df = pd.DataFrame(
    decision_records
)

training_15B_df = pd.DataFrame(
    training_records
)

support_15B_df = pd.DataFrame(
    support_records
)

scaling_15B_df = pd.DataFrame(
    scaling_records
)

assert len(decisions_15B_df) == 383

assert len(predictions_15B_df) == 744

assert decisions_15B_df["Signal_ID"].is_unique

assert set(
    decisions_15B_df["Signal_Row"]
) == seen_eval

assert predictions_15B_df.groupby(

    ["Fold", "Signal_ID"]

)["Selected"].sum().eq(1).all()

assert not decisions_15B_df[
    "Additional_NO_TRADE_Gate"
].any()

assert not decisions_15B_df[
    "DL_Direction_Override"
].any()

decision_path = (
    RUN_DIR / "LSTM_Chronological_Decisions.joblib"
)

prediction_path = (
    RUN_DIR / "LSTM_Chronological_Predictions.joblib"
)

save_joblib_15B(
    decisions_15B_df,
    decision_path
)

save_joblib_15B(
    predictions_15B_df,
    prediction_path
)

saved.extend([

    decision_path,

    prediction_path
])

decision_hash = sha256_15B(
    decision_path
)

print("[PASS] All 383 LSTM decisions frozen")

# ============================================================
# 17. LOAD HISTORICAL EXECUTION OUTCOMES
# ============================================================

# Realized outcomes are joined only after
# all LSTM decisions have been saved.

isolated = joblib.load(isolated_path)

historical_portfolio = joblib.load(
    portfolio_path
)

static_portfolio = joblib.load(
    static_path
)

assert len(isolated) == 70707

assert isolated["Partition"].eq("TRAIN").all()

lookup = isolated.set_index(

    ["Signal_ID", "Configuration_ID"]
)

assert lookup.index.is_unique

# ============================================================
# 18. BUILD ORIGINAL AND LSTM REPLAY ARMS
# ============================================================

isolated_records = []

for decision in decisions_15B_df.to_dict(
    "records"
):

    for arm, configuration in [

        ("ORIGINAL_CONTROL", CONTROL),

        (
            "LSTM_ADAPTIVE",

            decision["Selected_Configuration"]
        )
    ]:

        result = lookup.loc[

            (
                decision["Signal_ID"],
                configuration
            )

        ].to_dict()

        result.update({

            "Signal_ID": decision["Signal_ID"],

            "Configuration_ID": configuration,

            "Fold": decision["Fold"],

            "Research_Arm": arm
        })

        isolated_records.append(result)

isolated_eval_15B_df = pd.DataFrame(
    isolated_records
)

assert len(isolated_eval_15B_df) == 766

# ============================================================
# 19. PORTFOLIO OCCUPANCY REPLAY
# ============================================================

# Reuse isolated execution paths generated by the
# verified Cell 13B execution engine.
# No new fill, stop, target or cover rules.

def portfolio_15B(frame):

    frame = frame.sort_values(

        ["Decision_Time", "Signal_ID"]
    )

    assert frame["Signal_ID"].is_unique

    assert not frame["Decision_Time"].duplicated().any()

    busy_until = None

    records = []

    for row in frame.to_dict("records"):

        result = dict(row)

        decision = pd.Timestamp(
            row["Decision_Time"]
        )

        if (

            busy_until is not None

            and decision < busy_until
        ):

            result.update({

                "Outcome": "BLOCKED",

                "Reason":
                    "ACTIVE_ORDER_OR_POSITION",

                "Filled": False,

                "Fill_Price": np.nan,

                "Exit_Price": np.nan,

                "Fill_Time": pd.NaT,

                "Exit_Time": pd.NaT,

                "Release_Time": busy_until,

                "Fill_Bar": np.nan,

                "Exit_Bar": np.nan,

                "Holding_Bars_Inclusive": np.nan,

                "Gross_Points": 0.0,

                "Gross_R": 0.0,

                "Net_Points": 0.0,

                "Net_R": 0.0,

                "Fee_Points": 0.0,

                "GST_Points": 0.0,

                "Slippage_Points": 0.0,

                "Total_Cost_Points": 0.0,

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

                "MFE_Points_Observed": np.nan,

                "MAE_Points_Observed": np.nan,

                "Excursion_Exact": False,

                "Actual_Risk_Points": np.nan,

                "Actual_Reward_Points": np.nan,

                "Actual_Risk_Retention": np.nan,

                "Unmanaged_Outcome": None,

                "Unmanaged_Net_R": np.nan
            })

        else:

            release = pd.Timestamp(
                result["Release_Time"]
            )

            assert not pd.isna(release)

            assert release >= decision

            busy_until = release

        records.append(result)

    return pd.DataFrame(records)


# ============================================================
# 20. VERIFY PORTFOLIO ENGINE PARITY
# ============================================================

def parity_15B(actual, expected):

    actual = actual.set_index("Signal_ID")

    expected = expected.set_index("Signal_ID")

    assert actual.index.is_unique

    assert expected.index.is_unique

    assert set(actual.index) == set(expected.index)

    expected = expected.loc[actual.index]

    fields = [

        "Outcome",

        "Reason",

        "Filled",

        "Fill_Time",

        "Exit_Time",

        "Release_Time",

        "Fill_Price",

        "Exit_Price",

        "Gross_R",

        "Net_R",

        "Net_Points",

        "Total_Cost_Points"
    ]

    records = []

    for field in fields:

        left = actual[field]

        right = expected[field]

        if field in [

            "Fill_Price",

            "Exit_Price",

            "Gross_R",

            "Net_R",

            "Net_Points",

            "Total_Cost_Points"
        ]:

            matched = np.isclose(

                left.to_numpy(float),

                right.to_numpy(float),

                atol=TOL,

                rtol=0,

                equal_nan=True
            )

        else:

            matched = (

                left.eq(right)

                | (left.isna() & right.isna())

            ).to_numpy()

        records.append({

            "Field": field,

            "Records": len(matched),

            "Mismatches": int((~matched).sum()),

            "Passed": bool(matched.all())
        })

    return pd.DataFrame(records)


full_control = isolated.loc[

    isolated["Configuration_ID"].eq(CONTROL)
]

historical_control = historical_portfolio.loc[

    historical_portfolio[
        "Configuration_ID"
    ].eq(CONTROL)
]

control_replay = portfolio_15B(
    full_control
)

parity_control_15B_df = parity_15B(

    control_replay,

    historical_control
)

assert parity_control_15B_df["Passed"].all()

assert control_replay["Filled"].sum() == 254

assert np.isclose(

    control_replay["Net_R"].sum(),

    -49.549328,

    atol=1e-5
)

print("[PASS] Full historical control replay parity")

# ============================================================
# 21. REPLAY CHRONOLOGICAL EVALUATION PORTFOLIOS
# ============================================================

portfolio_frames = []

for (fold_number, arm), group in (

    isolated_eval_15B_df.groupby(

        ["Fold", "Research_Arm"],

        sort=True
    )
):

    replay = portfolio_15B(group)

    assert len(replay) == len(group)

    portfolio_frames.append(replay)

portfolio_eval_15B_df = pd.concat(

    portfolio_frames,

    ignore_index=True
)

assert len(portfolio_eval_15B_df) == 766

# Compare against the exact Cell 14A evaluation control.

original_eval = portfolio_eval_15B_df.loc[

    portfolio_eval_15B_df[
        "Research_Arm"
    ].eq("ORIGINAL_CONTROL")
]

previous_original = static_portfolio.loc[

    static_portfolio[
        "Research_Arm"
    ].eq("ORIGINAL_CONTROL")
]

evaluation_parity_15B_df = parity_15B(

    original_eval,

    previous_original
)

assert evaluation_parity_15B_df["Passed"].all()

assert original_eval["Filled"].sum() == 149

# Reproduce the static mixed-setup arm as well.

static_isolated_records = []

static_selected = static_portfolio.loc[

    static_portfolio[
        "Research_Arm"
    ].eq("STRATEGY_SPECIFIC")
]

for row in static_selected.to_dict("records"):

    result = lookup.loc[

        (
            row["Signal_ID"],
            row["Configuration_ID"]
        )

    ].to_dict()

    result.update({

        "Signal_ID": row["Signal_ID"],

        "Configuration_ID":
            row["Configuration_ID"],

        "Fold": row["Fold"],

        "Research_Arm": "STRATEGY_SPECIFIC"
    })

    static_isolated_records.append(result)

static_isolated = pd.DataFrame(
    static_isolated_records
)

static_reconstructed = pd.concat([

    portfolio_15B(group)

    for _, group in static_isolated.groupby("Fold")

], ignore_index=True)

static_parity_15B_df = parity_15B(

    static_reconstructed,

    static_selected
)

assert static_parity_15B_df["Passed"].all()

print("[PASS] Evaluation control parity verified")

print("[PASS] Static mixed-setup replay parity verified")

# ============================================================
# 22. ECONOMIC RECONCILIATION
# ============================================================

for frame in [

    isolated_eval_15B_df,

    portfolio_eval_15B_df
]:

    assert np.allclose(

        frame["Net_Points"],

        frame["Gross_Points"]
        - frame["Total_Cost_Points"],

        atol=TOL,

        rtol=0
    )

    assert np.allclose(

        frame["Net_R"],

        frame["Net_Points"]
        / frame["Original_Risk"],

        atol=TOL,

        rtol=0
    )

    assert np.allclose(

        frame.loc[
            ~frame["Filled"].astype(bool),
            "Net_R"
        ],

        0.0
    )

print("[PASS] Net profitability after costs reconciled")

# ============================================================
# 23. ECONOMIC METRICS
# ============================================================

def metrics_15B(frame):

    frame = frame.sort_values(
        "Decision_Time"
    )

    net = frame["Net_R"].to_numpy(float)

    points = frame["Net_Points"].to_numpy(float)

    filled = frame["Filled"].to_numpy(bool)

    winners = net > TOL

    losers = net < -TOL

    gross_profit = net[winners].sum()

    gross_loss = -net[losers].sum()

    pf = (

        gross_profit / gross_loss

        if gross_loss > TOL

        else (

            np.inf

            if gross_profit > TOL

            else np.nan
        )
    )

    equity = np.r_[0.0, np.cumsum(net)]

    drawdown = (

        np.maximum.accumulate(equity)

        - equity
    )

    executions = int(filled.sum())

    return {

        "Opportunities": len(frame),

        "Executions": executions,

        "Net_Winners": int(winners.sum()),

        "Net_Losers": int(losers.sum()),

        "Net_R": float(net.sum()),

        "Net_Points": float(points.sum()),

        "Profit_Factor": float(pf),

        "Win_Rate_Pct":

            float(
                100 * winners.sum() / executions
            )
            if executions else 0.0,

        "Expectancy_R":

            float(net.sum() / executions)

            if executions else 0.0,

        "Maximum_Drawdown_R":

            float(drawdown.max()),

        "Net_300_Plus_Trades":

            int((points >= 300).sum()),

        "Stop_Exits":

            int(frame["Outcome"].eq("STOP").sum()),

        "Target_Exits":

            int(frame["Outcome"].eq("TARGET").sum()),

        "Protected_Exits":

            int(
                frame["Outcome"].eq(
                    "PROTECTED_EXIT"
                ).sum()
            )
    }


# ============================================================
# 24. COMPARE THREE RESEARCH ARMS
# ============================================================

comparison_portfolio = pd.concat([

    portfolio_eval_15B_df,

    static_selected

], ignore_index=True)

comparison_isolated = pd.concat([

    isolated_eval_15B_df,

    static_isolated

], ignore_index=True)

summary_records = []

for replay_type, frame in [

    ("ISOLATED", comparison_isolated),

    ("PORTFOLIO", comparison_portfolio)
]:

    for (fold_number, arm), group in (

        frame.groupby(["Fold", "Research_Arm"])
    ):

        summary_records.append({

            "Replay_Type": replay_type,

            "Fold": fold_number,

            "Research_Arm": arm,

            **metrics_15B(group)
        })

    for arm, group in frame.groupby("Research_Arm"):

        summary_records.append({

            "Replay_Type": replay_type,

            "Fold": "ALL",

            "Research_Arm": arm,

            **metrics_15B(group)
        })

economic_summary_15B_df = pd.DataFrame(
    summary_records
)

print("\n--- LSTM PORTFOLIO COMPARISON ---")

print(

    economic_summary_15B_df.loc[

        economic_summary_15B_df[
            "Replay_Type"
        ].eq("PORTFOLIO"),

        [

            "Fold",

            "Research_Arm",

            "Executions",

            "Net_R",

            "Net_Points",

            "Profit_Factor",

            "Maximum_Drawdown_R"
        ]

    ].round(4).to_string(index=False)
)

# ============================================================
# 25. PAIRED TRADE PRESERVATION AUDIT
# ============================================================

retention_records = []

for replay_type, frame in [

    ("ISOLATED", isolated_eval_15B_df),

    ("PORTFOLIO", portfolio_eval_15B_df)
]:

    groups = list(
        frame.groupby("Fold")
    )

    groups.append(("ALL", frame))

    for fold_number, group in groups:

        control = group.loc[

            group["Research_Arm"].eq(
                "ORIGINAL_CONTROL"
            )

        ].set_index("Signal_ID")

        lstm = group.loc[

            group["Research_Arm"].eq(
                "LSTM_ADAPTIVE"
            )

        ].set_index("Signal_ID").loc[
            control.index
        ]

        cf = control["Filled"].to_numpy(bool)

        gf = lstm["Filled"].to_numpy(bool)

        cn = control["Net_R"].to_numpy(float)

        gn = lstm["Net_R"].to_numpy(float)

        cw = cn > TOL

        gw = gn > TOL

        cs = control["Outcome"].eq(
            "STOP"
        ).to_numpy()

        retention_records.append({

            "Replay_Type": replay_type,

            "Fold": fold_number,

            "Original_Executions":
                int(cf.sum()),

            "LSTM_Executions":
                int(gf.sum()),

            "Execution_Retention_Pct":

                float(100 * gf.sum() / cf.sum())

                if cf.sum() else np.nan,

            "Retained_Original_Fills":

                int((cf & gf).sum()),

            "Lost_Original_Fills":

                int((cf & ~gf).sum()),

            "New_Fills":

                int((~cf & gf).sum()),

            "Original_Winners":

                int(cw.sum()),

            "Retained_Original_Winners":

                int((cw & gw).sum()),

            "Lost_Original_Winners":

                int((cw & ~gw).sum()),

            "Original_Winner_Retention_Pct":

                float(
                    100 * (cw & gw).sum() / cw.sum()
                )

                if cw.sum() else np.nan,

            "Original_Stop_To_Winner":

                int((cs & gw).sum()),

            "Original_Loss_To_Winner":

                int(
                    ((cn < -TOL) & gw).sum()
                ),

            "Net_R_Improvement":

                float((gn - cn).sum())
        })

retention_15B_df = pd.DataFrame(
    retention_records
)

print("\n--- LSTM OPPORTUNITY PRESERVATION ---")

print(

    retention_15B_df.loc[

        retention_15B_df[
            "Replay_Type"
        ].eq("PORTFOLIO")

    ].round(4).to_string(index=False)
)

# ============================================================
# 26. SETUP RECOGNITION QUALITY
# ============================================================

# Evaluation labels are used only for measurement.
# Tied outcomes are excluded from decisive accuracy.

recognition_records = []

for decision in decisions_15B_df.to_dict(
    "records"
):

    row = decision["Signal_Row"]

    fold_number = decision["Fold"]

    selected = decision["Selected_Position"]

    eligible = np.asarray(

        action_masks[fold_number][row],

        dtype=bool
    )

    positions = np.flatnonzero(eligible)

    actual_net = TARGETS["net_r"][row]

    control_net = float(
        actual_net[control_position]
    )

    selected_net = float(
        actual_net[selected]
    )

    oracle_net = float(
        actual_net[positions].max()
    )

    alternative_positions = positions[

        positions != control_position
    ]

    adaptive = len(alternative_positions) > 0

    decisive = False

    actual_alternative_better = False

    correct = None

    if adaptive:

        alternative = int(
            alternative_positions[0]
        )

        actual_advantage = float(

            actual_net[alternative]

            - control_net
        )

        decisive = abs(actual_advantage) > 1e-6

        actual_alternative_better = (
            actual_advantage > 1e-6
        )

        if decisive:

            correct = (

                decision["Alternative_Selected"]

                == actual_alternative_better
            )

    recognition_records.append({

        "Fold": fold_number,

        "Signal_ID": decision["Signal_ID"],

        "Strategy": decision["Strategy"],

        "Adaptive_Opportunity": adaptive,

        "Decisive_Outcome": decisive,

        "Alternative_Selected":

            decision["Alternative_Selected"],

        "Actual_Alternative_Better":

            actual_alternative_better,

        "Correct_Recognition": correct,

        "Original_Net_R": control_net,

        "Selected_Net_R": selected_net,

        "Restricted_Oracle_Net_R": oracle_net,

        "Selection_Regret_R":

            oracle_net - selected_net
    })

recognition_15B_df = pd.DataFrame(
    recognition_records
)

recognition_summary_records = []

groups = list(
    recognition_15B_df.groupby("Fold")
)

groups.append(("ALL", recognition_15B_df))

for fold_number, group in groups:

    decisive = group.loc[
        group["Decisive_Outcome"]
    ]

    accuracy = (

        float(
            100
            * decisive["Correct_Recognition"]
            .astype(bool).mean()
        )

        if len(decisive) else np.nan
    )

    recognition_summary_records.append({

        "Fold": fold_number,

        "Opportunities": len(group),

        "Adaptive_Opportunities":

            int(group["Adaptive_Opportunity"].sum()),

        "Decisive_Opportunities":
            len(decisive),

        "Alternative_Selections":

            int(group["Alternative_Selected"].sum()),

        "Decisive_Recognition_Accuracy_Pct":
            accuracy,

        "Original_Isolated_Net_R":

            float(group["Original_Net_R"].sum()),

        "LSTM_Isolated_Net_R":

            float(group["Selected_Net_R"].sum()),

        "Restricted_Oracle_Net_R":

            float(group["Restricted_Oracle_Net_R"].sum()),

        "Selection_Regret_R":

            float(group["Selection_Regret_R"].sum())
    })

recognition_summary_15B_df = pd.DataFrame(
    recognition_summary_records
)

print("\n--- SETUP RECOGNITION QUALITY ---")

print(

    recognition_summary_15B_df.round(4)
    .to_string(index=False)
)

# ============================================================
# 27. STRATEGY-SPECIFIC PERFORMANCE
# ============================================================

strategy_records = []

for (strategy, arm), group in (

    comparison_portfolio.groupby(

        ["Strategy", "Research_Arm"]
    )
):

    strategy_records.append({

        "Strategy": strategy,

        "Research_Arm": arm,

        **metrics_15B(group)
    })

strategy_15B_df = pd.DataFrame(
    strategy_records
)

print("\n--- STRATEGY-SPECIFIC LSTM PERFORMANCE ---")

print(

    strategy_15B_df[[

        "Strategy",

        "Research_Arm",

        "Executions",

        "Net_R",

        "Profit_Factor"

    ]].round(4).to_string(index=False)
)

# ============================================================
# 28. OVERFITTING DIAGNOSTICS
# ============================================================

training_15B_df["Very_Early_Best_Epoch"] = (

    training_15B_df["Best_Epoch"] <= 3
)

training_15B_df["Positive_Validation_Gap"] = (

    training_15B_df["Validation_Train_Gap"] > 0
)

print("\n--- LSTM TRAINING STABILITY ---")

print(

    training_15B_df[[

        "Fold",

        "Parameters",

        "Epochs_Completed",

        "Best_Epoch",

        "Best_Train_Loss",

        "Best_Validation_Loss",

        "Validation_Train_Gap",

        "Very_Early_Best_Epoch",

        "Alternative_Selected"

    ]].round(5).to_string(index=False)
)

# ============================================================
# 29. ECONOMIC OBJECTIVE ASSESSMENT
# ============================================================

overall = economic_summary_15B_df.loc[

    economic_summary_15B_df[
        "Replay_Type"
    ].eq("PORTFOLIO")

    & economic_summary_15B_df[
        "Fold"
    ].eq("ALL")

].set_index("Research_Arm")

original_result = overall.loc[
    "ORIGINAL_CONTROL"
]

static_result = overall.loc[
    "STRATEGY_SPECIFIC"
]

lstm_result = overall.loc[
    "LSTM_ADAPTIVE"
]

positive_profit = bool(

    lstm_result["Net_R"] > TOL

    and lstm_result["Net_Points"] > TOL

    and lstm_result["Profit_Factor"] > 1
)

execution_preserved = bool(

    lstm_result["Executions"]

    >= original_result["Executions"]
)

joint_objective = bool(

    positive_profit

    and execution_preserved
)

takeaway = {

    "Evaluation_Opportunities": 383,

    "Original_Executions":

        int(original_result["Executions"]),

    "Static_Executions":

        int(static_result["Executions"]),

    "LSTM_Executions":

        int(lstm_result["Executions"]),

    "Original_Net_R":

        float(original_result["Net_R"]),

    "Static_Net_R":

        float(static_result["Net_R"]),

    "LSTM_Net_R":

        float(lstm_result["Net_R"]),

    "LSTM_Net_Points":

        float(lstm_result["Net_Points"]),

    "LSTM_Profit_Factor":

        float(lstm_result["Profit_Factor"]),

    "LSTM_Improvement_Vs_Original_R":

        float(

            lstm_result["Net_R"]

            - original_result["Net_R"]
        ),

    "LSTM_Improvement_Vs_Static_R":

        float(

            lstm_result["Net_R"]

            - static_result["Net_R"]
        ),

    "Execution_Retention_Pct":

        float(

            100 * lstm_result["Executions"]

            / original_result["Executions"]
        ),

    "Alternative_Selections":

        int(
            decisions_15B_df[
                "Alternative_Selected"
            ].sum()
        ),

    "Positive_Profit":
        positive_profit,

    "Execution_Count_Preserved":
        execution_preserved,

    "Joint_Research_Objective":
        joint_objective,

    "Economic_Approval": False,

    "Production_Integration_Authorized": False
}

# ============================================================
# 30. FINAL ORIGINAL MODEL INTEGRITY
# ============================================================

model_integrity_15B_df["Final_Hash_Match"] = [

    sha256_15B(

        PROJECT_ROOT / row["Path"]

    ) == row["SHA256"]

    for row in model_integrity_15B_df.to_dict(
        "records"
    )
]

assert model_integrity_15B_df[
    "Final_Hash_Match"
].all()

# ============================================================
# 31. FINAL TECHNICAL AUDIT
# ============================================================

audit = {

    "Original 18 models preserved":

        model_integrity_15B_df[
            "Final_Hash_Match"
        ].all(),

    "All 637 original situations preserved":

        len(signal_index) == 637,

    "All five original strategies preserved":

        signal_index["Strategy"].nunique() == 5,

    "All 111 configurations preserved":

        len(config_order) == 111,

    "All three LSTM folds trained":

        len(training_15B_df) == 3,

    "Fit-only scaling":

        scaling_15B_df[
            "Fit_Only_Scaling"
        ].all(),

    "Twelve-hour embargo verified":

        fold_audit_15B_df[
            "Embargo_Passed"
        ].all(),

    "All seven learning heads trained":

        len(TARGETS) == 7,

    "Saved model reload parity":

        training_15B_df[
            "Model_Reload_Parity"
        ].all(),

    "All evaluation situations preserved":

        len(decisions_15B_df) == 383,

    "All eligible action predictions preserved":

        len(predictions_15B_df) == 744,

    "One setup per evaluation signal":

        decisions_15B_df["Signal_ID"].is_unique,

    "Original fallback available":

        all(

            mask[:, control_position].all()

            for mask in action_masks.values()
        ),

    "No additional NO_TRADE gate":

        not decisions_15B_df[
            "Additional_NO_TRADE_Gate"
        ].any(),

    "No DL direction override":

        not decisions_15B_df[
            "DL_Direction_Override"
        ].any(),

    "Evaluation outcomes excluded from selection":

        not decisions_15B_df[
            "Evaluation_Outcome_Used"
        ].any(),

    "Full historical portfolio parity":

        parity_control_15B_df["Passed"].all(),

    "Evaluation portfolio parity":

        evaluation_parity_15B_df["Passed"].all(),

    "Static mixed-setup parity":

        static_parity_15B_df["Passed"].all(),

    "Economic reconciliation verified":

        np.allclose(

            portfolio_eval_15B_df["Net_Points"],

            portfolio_eval_15B_df["Gross_Points"]

            - portfolio_eval_15B_df["Total_Cost_Points"],

            atol=TOL,

            rtol=0
        ),

    "Frozen decisions unchanged":

        sha256_15B(decision_path) == decision_hash,

    "TRAIN partition preserved":

        decisions_15B_df[
            "Partition"
        ].eq("TRAIN").all(),

    "No trading authorization":

        not decisions_15B_df[
            "Trade_Authorized"
        ].any()
}

audit = {

    key: bool(value)

    for key, value in audit.items()
}

final_audit_15B_df = pd.DataFrame({

    "Check": list(audit.keys()),

    "Passed": list(audit.values())
})

print("\n--- CELL 15B FINAL AUDIT ---")

for name, passed in audit.items():

    print(

        f"{'PASS' if passed else 'FAIL'} | {name}"
    )

assert all(audit.values()), "LSTM technical audit failed"

# ============================================================
# 32. SAVE PERMANENT RESEARCH ARTIFACTS
# ============================================================

tables = {

    "Chronological_Fold_Audit":
        fold_audit_15B_df,

    "Training_Stability":
        training_15B_df,

    "Classification_Target_Support":
        support_15B_df,

    "Fit_Only_Scaling_Audit":
        scaling_15B_df,

    "Historical_Portfolio_Parity":
        parity_control_15B_df,

    "Evaluation_Portfolio_Parity":
        evaluation_parity_15B_df,

    "Static_Mixed_Setup_Parity":
        static_parity_15B_df,

    "Economic_Summary":
        economic_summary_15B_df,

    "Opportunity_Retention":
        retention_15B_df,

    "Setup_Recognition_Details":
        recognition_15B_df,

    "Setup_Recognition_Summary":
        recognition_summary_15B_df,

    "Strategy_Performance":
        strategy_15B_df,

    "Original_Model_Integrity":
        model_integrity_15B_df,

    "Final_Audit":
        final_audit_15B_df
}

for name, frame in tables.items():

    path = RUN_DIR / f"{name}.csv"

    frame.to_csv(
        path,
        index=False
    )

    saved.append(path)

datasets = {

    "LSTM_Isolated_Evaluation.joblib":

        isolated_eval_15B_df,

    "LSTM_Portfolio_Evaluation.joblib":

        portfolio_eval_15B_df,

    "LSTM_Three_Arm_Comparison.joblib":

        comparison_portfolio
}

for name, data in datasets.items():

    path = RUN_DIR / name

    save_joblib_15B(
        data,
        path
    )

    saved.append(path)

takeaway_path = RUN_DIR / "Economic_Takeaway.json"

save_json_15B(
    takeaway,
    takeaway_path
)

saved.append(takeaway_path)

# ============================================================
# 33. FREEZE LSTM RESEARCH CONTRACT
# ============================================================

contract_15B = {

    **previous_contract,

    "Stage": 4,

    "Stage_4_Fully_Completed": False,

    "LSTM_Training_Completed": True,

    "LSTM_Chronological_Evaluation_Completed": True,

    "LSTM_Training_Configuration":
        training_contract,

    "Original_Models_Preserved": 18,

    "Original_Opportunities": 637,

    "Evaluation_Opportunities": 383,

    "Eligible_Evaluation_Actions": 744,

    "LSTM_Models_Trained": 3,

    "Original_DL_Weights_Modified": False,

    "New_Training_Performed": True,

    "Economic_Diagnostics": takeaway,

    "Economic_Approval": False,

    "Production_Integration_Authorized": False,

    "Next_Cell":

        "15C — GRU vs LSTM Comparison"
}

contract_save_path = (

    RUN_DIR

    / "LSTM_Research_Contract.json"
)

save_json_15B(

    contract_15B,

    contract_save_path
)

saved.append(contract_save_path)

# ============================================================
# 34. SAVE FINAL CHECKPOINT MANIFEST
# ============================================================

manifest = {

    "Cell15B_Passed": True,

    "Partition": "TRAIN",

    "Stage": 4,

    "Total_Stages": 8,

    "Run_ID": RUN_ID,

    "Run_Directory":
        relative_15B(RUN_DIR),

    "Stage_1_Fully_Completed": True,

    "Stage_2_Fully_Completed": True,

    "Stage_3_Fully_Completed": True,

    "Stage_4_Fully_Completed": False,

    "Original_Models_Preserved": 18,

    "Original_Strategies": 5,

    "Original_Opportunities": 637,

    "Configurations_Preserved": 111,

    "LSTM_Models_Trained": 3,

    "Chronological_Folds": 3,

    "Evaluation_Opportunities": 383,

    "Eligible_Evaluation_Actions": 744,

    "LSTM_Training_Completed": True,

    "Portfolio_Parity_Verified": True,

    "Economic_Diagnostics": takeaway,

    "New_Training_Performed": True,

    "Economic_Approval": False,

    "Production_Integration_Authorized": False,

    "Artifacts": [

        {

            "Path": relative_15B(path),

            "SHA256": sha256_15B(path)
        }

        for path in saved
    ]
}

manifest_path = (

    CONFIG_DIR

    / "Cell15B_Checkpoint_Manifest.json"
)

save_json_15B(

    manifest,

    manifest_path
)

# ============================================================
# 35. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 80)

print("CELL 15B — FINAL SUMMARY")

print("=" * 80)

print(

    "Audit checks passed:",

    sum(audit.values()),

    "/",

    len(audit)
)

print("Original models preserved: 18")

print("Original strategies preserved: 5")

print("Original opportunities preserved: 637")

print("Unified configurations preserved: 111")

print("New LSTM models trained: 3")

print("Chronological folds: 3")

print("Evaluation opportunities: 383")

print("Eligible evaluation predictions: 744")

print("Learning objectives: 7")

print("Sequence lookback: 32")

print("\n--- ECONOMIC TAKEAWAY ---")

for key, value in takeaway.items():

    if isinstance(value, float):

        value = round(value, 6)

    print(f"{key}: {value}")

print(

    "\nPermanent artifacts saved:",

    len(saved)
)

print(

    "Total runtime:",

    round(
        time.perf_counter() - START_15B,
        2
    ),

    "seconds"
)

print("\nCell 15B: PASSED")

print("Original ML modified: NO")

print("Original DL weights modified: NO")

print("Original strategies modified: NO")

print("Additional NO_TRADE filters: NO")

print("DL direction override: NO")

print("New LSTM training performed: YES")

print("Economic approval: NO")

print("Production integration authorized: NO")

print("\nStage 1: COMPLETED")

print("Stage 2: COMPLETED")

print("Stage 3: COMPLETED")

print("Stage 4: IN PROGRESS")

print("\nNext cell:", contract_15B["Next_Cell"])

print("\nCheckpoint saved:", manifest_path)

print("=" * 80)