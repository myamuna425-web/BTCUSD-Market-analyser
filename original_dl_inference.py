
from itertools import product
import numpy as np
import pandas as pd

# Original configuration contract

DIRECTIONS = ("BUY", "SELL")
OFFSETS = (0, 25, 50, 100, 150, 200, 300)
VALIDITY = (1, 2, 4)
HORIZONS = (4, 8, 12, 24, 48)

TARGET_INDICES = {
    "Entry_Touched": [0, 1, 2],
    "Execution_Status": [0, 1, 2],
    "Net_R": [0, 1, 2, 3],
    "Pre_Target_Depth_ATR": [0, 3],
    "Target_Reached": [0, 3]
}

OUTPUT_WIDTHS = {
    "Entry_Touched": 1,
    "Execution_Status": 5,
    "Net_R": 1,
    "Pre_Target_Depth_ATR": 1,
    "Target_Reached": 1
}

EXPECTED_COUNTS = {
    "Entry_Touched": 42,
    "Execution_Status": 42,
    "Net_R": 210,
    "Pre_Target_Depth_ATR": 10,
    "Target_Reached": 10
}


def encode_configuration(
    direction, offset, validity, horizon
):
    if direction not in DIRECTIONS:
        raise ValueError("Invalid direction")

    if offset not in OFFSETS:
        raise ValueError("Invalid offset")

    if validity not in VALIDITY:
        raise ValueError("Invalid validity")

    if horizon not in HORIZONS:
        raise ValueError("Invalid horizon")

    return np.array([
        1.0 if direction == "BUY" else -1.0,
        offset / 300.0,
        validity / 4.0,
        horizon / 48.0
    ], dtype=np.float32)


def build_configuration_registry():

    rows = list(product(
        DIRECTIONS,
        OFFSETS,
        VALIDITY,
        HORIZONS
    ))

    frame = pd.DataFrame(
        rows,
        columns=[
            "Direction",
            "Offset_Points",
            "Validity_Bars",
            "Horizon_Bars"
        ]
    )

    frame.insert(
        0, "Configuration_ID",
        np.arange(len(frame))
    )

    matrix = np.stack([
        encode_configuration(*row)
        for row in rows
    ])

    return frame, matrix


def build_model_inputs(sequence, target):

    if target not in TARGET_INDICES:
        raise ValueError("Unknown target")

    sequence = np.asarray(sequence)

    if sequence.shape == (64, 62):
        sequence = sequence[None, ...]

    if sequence.shape != (1, 64, 62):
        raise ValueError(
            f"Invalid sequence shape: {sequence.shape}"
        )

    if sequence.dtype != np.float32:
        raise ValueError("Expected float32 sequence")

    if not np.isfinite(sequence).all():
        raise ValueError("Non-finite market sequence")

    frame, matrix = build_configuration_registry()

    conditions = matrix[:, TARGET_INDICES[target]]

    unique, inverse = np.unique(
        conditions,
        axis=0,
        return_inverse=True
    )

    count = EXPECTED_COUNTS[target]

    if len(unique) != count:
        raise RuntimeError(
            "Configuration count mismatch"
        )

    inputs = {
        "market_sequence": np.repeat(
            sequence, count, axis=0
        ),
        "configuration": unique.astype(np.float32)
    }

    return frame, inputs, inverse


def validate_predictions(target, predictions, count):

    predictions = np.asarray(predictions)

    expected = (count, OUTPUT_WIDTHS[target])

    if predictions.shape != expected:
        raise ValueError(
            f"{target}: expected {expected}, "
            f"received {predictions.shape}"
        )

    if not np.isfinite(predictions).all():
        raise ValueError("Non-finite predictions")

    if target in (
        "Entry_Touched",
        "Target_Reached",
        "Execution_Status"
    ):
        if not (
            (predictions >= 0).all()
            and (predictions <= 1).all()
        ):
            raise ValueError("Invalid probability")

    if target == "Execution_Status":
        if not np.allclose(
            predictions.sum(axis=1),
            1.0,
            atol=1e-5,
            rtol=0
        ):
            raise ValueError(
                "Invalid class probability sum"
            )

    if target == "Pre_Target_Depth_ATR":
        if (predictions < 0).any():
            raise ValueError("Negative depth")

    return predictions


def predict_target(model, sequence, target):

    frame, inputs, inverse = build_model_inputs(
        sequence, target
    )

    predictions = model(
        inputs,
        training=False
    )

    predictions = validate_predictions(
        target,
        predictions,
        EXPECTED_COUNTS[target]
    )

    expanded = predictions[inverse]

    if target == "Execution_Status":

        # Preserve original output indices.
        # Do not invent execution class names.

        for index in range(5):
            frame[f"Execution_Class_{index}_P"] = (
                expanded[:, index]
            )

        frame["Execution_Class_Index"] = (
            expanded.argmax(axis=1)
        )

    else:
        frame[target] = expanded[:, 0]

    frame["Diagnostic_Only"] = True
    frame["Production_Ready"] = False

    return frame


def self_test():

    print("=" * 70)
    print("STEP 9F.5A — ORIGINAL DL INFERENCE CONTRACT")
    print("=" * 70)

    frame, matrix = build_configuration_registry()

    assert len(frame) == 210
    assert matrix.shape == (210, 4)
    assert matrix.dtype == np.float32
    assert np.isfinite(matrix).all()

    assert not frame.duplicated(
        subset=[
            "Direction",
            "Offset_Points",
            "Validity_Bars",
            "Horizon_Bars"
        ]
    ).any()

    sequence = np.zeros(
        (1, 64, 62),
        dtype=np.float32
    )

    passed = 0

    for target, indices in TARGET_INDICES.items():

        _, inputs, inverse = build_model_inputs(
            sequence, target
        )

        count = EXPECTED_COUNTS[target]

        assert inputs["market_sequence"].shape == (
            count, 64, 62
        )

        assert inputs["configuration"].shape == (
            count, len(indices)
        )

        assert np.array_equal(
            inputs["configuration"][inverse],
            matrix[:, indices]
        )

        assert inputs["configuration"].dtype == (
            np.float32
        )

        if target == "Execution_Status":
            dummy = np.full(
                (count, 5), 0.2,
                dtype=np.float32
            )
        else:
            dummy = np.full(
                (count, 1), 0.5,
                dtype=np.float32
            )

        validate_predictions(
            target, dummy, count
        )

        passed += 1

        print(
            f"[PASS] {target}: "
            f"{count} configurations, "
            f"input width {len(indices)}"
        )

    print("\n--- FINAL SUMMARY ---")
    print("Full configurations:", len(frame))
    print("Configuration shape:", matrix.shape)
    print("Target contracts:", f"{passed}/5")
    print("Original models modified: NO")
    print("Model retraining: NO")
    print("Actual model inference: NOT RUN")
    print("Execution class names: PENDING")
    print("Production ready: NO")
    print("STATUS: STRUCTURAL CONTRACT PASSED")


if __name__ == "__main__":
    self_test()
