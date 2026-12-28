
"""
BTCUSD RESEARCH APP V3
============================================================
FILE 03: dl_engine.py
VERSION: 3.0.1

Corrections:
    - Named Keras input handling.
    - GRU and LSTM input structure compatibility.
    - Actual 62-feature model signature validation.
    - Configuration input dimension validation.
    - Original checkpoint integrity checks.

Restrictions:
    - No model retraining.
    - No original weight modification.
    - No additional NO_TRADE filters.
    - No direction override.
    - No automatic trading.
    - No unverified market inference.
============================================================
"""

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Optional
import argparse
import hashlib
import json

import numpy as np
import pandas as pd

from feature_engineering import (
    FeatureBundle,
    DL_FEATURES,
    DL_LOOKBACK,
    DL_FEATURE_COUNT,
    build_all_features,
)

from ml_engine import (
    discover_project_root,
    calculate_sha256,
    create_test_history,
)


# ============================================================
# 01. CONFIGURATION
# ============================================================

MODULE_VERSION = "3.0.1"

ARCHITECTURES = [
    "GRU",
    "LSTM",
]

TARGETS = [
    "Entry_Touched",
    "Execution_Status",
    "Net_R",
    "Pre_Target_Depth_ATR",
    "Target_Reached",
]

GRU_RUN_ID = "20261130_072817_875354"

LSTM_RUN_ID = "db49f48247e19d27d9d59a3c"

ORIGINAL_MODEL_LOOKBACK = 64

ORIGINAL_MODEL_FEATURE_COUNT = 62

DL_SEQUENCE_PARITY_VERIFIED = False

DL_PREPROCESSING_VERIFIED = False

DL_OUTPUT_DECODING_VERIFIED = False

CONFIGURATION_DIMENSIONS = {
    "Entry_Touched": 3,
    "Execution_Status": 3,
    "Net_R": 4,
    "Pre_Target_Depth_ATR": 2,
    "Target_Reached": 2,
}

OUTPUT_DIMENSIONS = {
    "Entry_Touched": 1,
    "Execution_Status": 5,
    "Net_R": 1,
    "Pre_Target_Depth_ATR": 1,
    "Target_Reached": 1,
}


class DLEngineError(RuntimeError):
    """DL loading, validation or inference error."""


# ============================================================
# 02. ORIGINAL MODEL REGISTRY
# ============================================================

MODEL_REGISTRY = {}

for architecture in ARCHITECTURES:
    for target in TARGETS:

        name = f"{architecture}_{target}"

        MODEL_REGISTRY[name] = {
            "architecture": architecture,
            "target": target,
            "filename": (
                f"{architecture}_{target}_best.keras"
            ),
            "run_id": (
                GRU_RUN_ID
                if architecture == "GRU"
                else LSTM_RUN_ID
            ),
            "configuration_dimension": (
                CONFIGURATION_DIMENSIONS[target]
            ),
            "output_dimension": (
                OUTPUT_DIMENSIONS[target]
            ),
        }


# ============================================================
# 03. OBSERVED CHECKPOINT HASHES
# ============================================================

# These hashes were recorded from the previous
# successful local model-loading report.
#
# They detect changes relative to that report.
# They do not replace independent original
# research-manifest weight verification.

OBSERVED_CHECKPOINT_HASHES = {

    "GRU_Entry_Touched":
        "bc9f13f3029142637fa195256cdd58e71e1b7e9ef4ec0b99c801c86415e39c07",

    "GRU_Execution_Status":
        "1362317b0776553568581d68622f95ff211fe252cf98f53edaddf64ac6da4ad9",

    "GRU_Net_R":
        "e40ec36b645f653102a4255ce552d2f1a25b880425d0819336506f6a1daf5128",

    "GRU_Pre_Target_Depth_ATR":
        "a6a4304fd594cab62f99557df75a1bed5b165f39c47374e33f563edf294cfb62",

    "GRU_Target_Reached":
        "ba423e6f58b992ae1a4e8ab75d6ded974766219bade0e22cc84230577f212802",

    "LSTM_Entry_Touched":
        "f6430283d493ceb17d2e920fcc6811abc01d42981c6da298a4ba0d1ca038fa66",

    "LSTM_Execution_Status":
        "1c17e1cfc3681245b106df5726a0ce7a65a54e45e542fc4eaaa8bf37ae3f3432",

    "LSTM_Net_R":
        "63742dd728a02e9a09d5629a7a51fdb36d337d465da8bd1c7431b82e7f75dac2",

    "LSTM_Pre_Target_Depth_ATR":
        "24a500c53a998f8e26e8d4e94e6ea6e15d1f6cdf3e16ece3151ca3d6669f540f",

    "LSTM_Target_Reached":
        "c115ad3667bb37b5ba5de9be1daa55abc3348acfd8560a5615321f95220b3b03",
}


# ============================================================
# 04. STRUCTURED OUTPUT CONTRACTS
# ============================================================

@dataclass
class DLHeadResult:

    model_name: str
    architecture: str
    target: str
    raw_output: list
    output_shape: list
    model_sha256: str
    diagnostic_only: bool
    interpreted: bool = False

    def to_dict(self):
        return asdict(self)


@dataclass
class DLAnalysis:

    decision_time: Optional[str]
    predictions: Dict[str, DLHeadResult]
    validation: dict

    def to_dict(self):

        return {
            "decision_time": self.decision_time,

            "predictions": {
                name: result.to_dict()
                for name, result
                in self.predictions.items()
            },

            "validation": self.validation,
        }


# ============================================================
# 05. TENSORFLOW IMPORT
# ============================================================

def import_tensorflow():

    try:
        import tensorflow as tf

    except ImportError as exc:

        raise DLEngineError(
            "TensorFlow is unavailable. "
            "Activate the ml_dl environment."
        ) from exc

    return tf


# ============================================================
# 06. MODEL WEIGHT FINGERPRINT
# ============================================================

def calculate_weight_fingerprint(model):

    digest = hashlib.sha256()

    for weight in model.get_weights():

        array = np.ascontiguousarray(weight)

        digest.update(
            str(array.shape).encode("utf-8")
        )

        digest.update(
            str(array.dtype).encode("utf-8")
        )

        digest.update(array.tobytes())

    return digest.hexdigest()


# ============================================================
# 07. DL DIRECTORY DISCOVERY
# ============================================================

def discover_dl_directory(project_root):

    root = Path(project_root).resolve()

    module_directory = Path(
        __file__
    ).resolve().parent

    candidates = [
        root / "09_DL_Entry_Optimization",
        root / "models" / "dl",
        root / "DL_Models",
        module_directory / "models" / "dl",
    ]

    available = [
        path.resolve()
        for path in candidates
        if path.is_dir()
    ]

    available = list(dict.fromkeys(available))

    if not available:

        raise DLEngineError(
            "Original DL directory not found.\n"
            + "\n".join(
                str(path)
                for path in candidates
            )
        )

    return available


# ============================================================
# 08. CHECKPOINT DISCOVERY
# ============================================================

def locate_dl_checkpoint(
    model_name,
    search_directories,
):

    registry = MODEL_REGISTRY[model_name]

    expected_name = registry["filename"].lower()

    expected_run = registry["run_id"]

    matches = []

    for directory in search_directories:

        for path in directory.rglob("*.keras"):

            if path.name.lower() != expected_name:
                continue

            if expected_run not in path.parts:
                continue

            matches.append(path.resolve())

    matches = list(dict.fromkeys(matches))

    if not matches:

        raise DLEngineError(
            f"Frozen checkpoint not found: {model_name}\n"
            f"Expected filename: {expected_name}\n"
            f"Expected run: {expected_run}"
        )

    if len(matches) > 1:

        hashes = {
            calculate_sha256(path)
            for path in matches
        }

        if len(hashes) > 1:

            raise DLEngineError(
                f"Conflicting checkpoints: {model_name}\n"
                + "\n".join(
                    str(path)
                    for path in matches
                )
            )

    return matches[0]


# ============================================================
# 09. RESEARCH MANIFEST DISCOVERY
# ============================================================

def locate_research_manifest(
    architecture,
    search_directories,
):

    filenames = {
        "GRU": "GRU_Frozen_Research_Package.json",
        "LSTM": "Stage13_Frozen_Package.json",
    }

    filename = filenames[architecture]

    matches = []

    for directory in search_directories:

        matches.extend(
            path.resolve()
            for path in directory.rglob(filename)
        )

    matches = list(dict.fromkeys(matches))

    if not matches:
        return None

    if len(matches) > 1:

        hashes = {
            calculate_sha256(path)
            for path in matches
        }

        if len(hashes) > 1:

            raise DLEngineError(
                f"Conflicting manifests: {architecture}"
            )

    return matches[0]


def load_research_manifest(path):

    if path is None:
        return None

    with Path(path).open(
        "r",
        encoding="utf-8-sig",
    ) as file:

        manifest = json.load(file)

    if not isinstance(manifest, dict):

        raise DLEngineError(
            "Invalid research manifest."
        )

    return manifest


# ============================================================
# 10. MODEL SIGNATURE INSPECTION
# ============================================================

def normalize_shape(shape):

    return [
        None if dimension is None
        else int(dimension)
        for dimension in shape
    ]


def normalize_input_name(name):

    return str(name).split(":")[0]


def inspect_model_inputs(model):

    signatures = []

    for tensor in model.inputs:

        signatures.append({
            "name": normalize_input_name(
                tensor.name
            ),

            "shape": normalize_shape(
                tensor.shape
            ),

            "dtype": str(tensor.dtype),
        })

    if not signatures:

        raise DLEngineError(
            "Missing model input signatures."
        )

    return signatures


def inspect_model_outputs(model):

    signatures = []

    for tensor in model.outputs:

        signatures.append({
            "name": str(tensor.name),

            "shape": normalize_shape(
                tensor.shape
            ),

            "dtype": str(tensor.dtype),
        })

    if not signatures:

        raise DLEngineError(
            "Missing model output signatures."
        )

    return signatures


# ============================================================
# 11. ARCHITECTURE VALIDATION
# ============================================================

def collect_layer_types(model):

    visited = set()

    layer_types = []

    def visit(layer):

        if id(layer) in visited:
            return

        visited.add(id(layer))

        layer_types.append(
            type(layer).__name__
        )

        for child in getattr(
            layer,
            "layers",
            [],
        ):
            visit(child)

        for attribute in [
            "layer",
            "forward_layer",
            "backward_layer",
            "cell",
        ]:

            child = getattr(
                layer,
                attribute,
                None,
            )

            if child is not None:
                visit(child)

    visit(model)

    return layer_types


def validate_architecture(
    model,
    expected_architecture,
):

    layer_types = collect_layer_types(model)

    accepted = {
        expected_architecture,
        f"{expected_architecture}Cell",
    }

    if not any(
        layer in accepted
        for layer in layer_types
    ):

        raise DLEngineError(
            f"Expected architecture not found: "
            f"{expected_architecture}"
        )

    return layer_types


# ============================================================
# 12. ORIGINAL INPUT/OUTPUT CONTRACT
# ============================================================

def validate_model_signature(
    model_name,
    input_signatures,
    output_signatures,
):

    registry = MODEL_REGISTRY[model_name]

    expected_inputs = {
        "market_sequence": [
            None,
            ORIGINAL_MODEL_LOOKBACK,
            ORIGINAL_MODEL_FEATURE_COUNT,
        ],

        "configuration": [
            None,
            registry["configuration_dimension"],
        ],
    }

    actual_inputs = {
        item["name"]: item["shape"]
        for item in input_signatures
    }

    if len(input_signatures) != 2:

        raise DLEngineError(
            f"{model_name}: expected two inputs."
        )

    if actual_inputs != expected_inputs:

        raise DLEngineError(
            f"{model_name}: input signature mismatch.\n"
            f"Expected: {expected_inputs}\n"
            f"Actual: {actual_inputs}"
        )

    for signature in input_signatures:

        if signature["dtype"] != "float32":

            raise DLEngineError(
                f"{model_name}: unexpected input dtype."
            )

    expected_output = [
        None,
        registry["output_dimension"],
    ]

    if len(output_signatures) != 1:

        raise DLEngineError(
            f"{model_name}: expected one output."
        )

    if output_signatures[0]["shape"] != expected_output:

        raise DLEngineError(
            f"{model_name}: output signature mismatch."
        )

    return True


# ============================================================
# 13. ORIGINAL MODEL LOADING
# ============================================================

def load_frozen_head(
    model_name,
    search_directories,
    trusted_local_models=False,
):

    if not trusted_local_models:

        raise DLEngineError(
            "Only trusted original Keras models "
            "may be loaded."
        )

    tf = import_tensorflow()

    registry = MODEL_REGISTRY[model_name]

    path = locate_dl_checkpoint(
        model_name,
        search_directories,
    )

    file_hash_before = calculate_sha256(path)

    expected_hash = OBSERVED_CHECKPOINT_HASHES[
        model_name
    ]

    if file_hash_before != expected_hash:

        raise DLEngineError(
            f"{model_name}: checkpoint hash differs "
            "from the previous local loading report."
        )

    try:

        model = tf.keras.models.load_model(
            str(path),
            compile=False,
            safe_mode=True,
        )

    except Exception as exc:

        raise DLEngineError(
            f"Unable to load {model_name}.\n"
            f"Path: {path}\n"
            f"Error: {exc}"
        ) from exc

    layer_types = validate_architecture(
        model,
        registry["architecture"],
    )

    input_signatures = inspect_model_inputs(model)

    output_signatures = inspect_model_outputs(model)

    signature_verified = validate_model_signature(
        model_name,
        input_signatures,
        output_signatures,
    )

    file_hash_after = calculate_sha256(path)

    if file_hash_before != file_hash_after:

        raise DLEngineError(
            f"{model_name}: file changed during loading."
        )

    metadata = {
        "model_name": model_name,

        "architecture": registry["architecture"],

        "target": registry["target"],

        "path": str(path),

        "run_id": registry["run_id"],

        "file_sha256": file_hash_before,

        "observed_checkpoint_hash_verified": True,

        "runtime_weight_fingerprint": (
            calculate_weight_fingerprint(model)
        ),

        "original_weight_hash_verified": False,

        "size_bytes": path.stat().st_size,

        "input_signatures": input_signatures,

        "output_signatures": output_signatures,

        "signature_verified": signature_verified,

        "input_structure": type(model.input).__name__,

        "layer_types": layer_types,

        "parameter_count": int(
            model.count_params()
        ),

        "loaded": True,
    }

    return model, metadata


# ============================================================
# 14. MARKET SEQUENCE VALIDATION
# ============================================================

def validate_market_sequence(bundle):

    if not isinstance(bundle, FeatureBundle):

        raise DLEngineError(
            "Expected FeatureBundle from File 01."
        )

    if bundle.dl_sequence is None:

        raise DLEngineError(
            "Diagnostic DL sequence unavailable."
        )

    sequence = np.asarray(
        bundle.dl_sequence
    )

    expected_shape = (
        1,
        DL_LOOKBACK,
        DL_FEATURE_COUNT,
    )

    if sequence.shape != expected_shape:

        raise DLEngineError(
            f"Expected {expected_shape}; "
            f"received {sequence.shape}"
        )

    if not np.isfinite(sequence).all():

        raise DLEngineError(
            "Non-finite market sequence."
        )

    if list(bundle.dl_feature_names) != list(DL_FEATURES):

        raise DLEngineError(
            "Diagnostic feature order mismatch."
        )

    if bundle.dl_sequence_times is None:

        raise DLEngineError(
            "Missing sequence timestamps."
        )

    timestamps = pd.DatetimeIndex(
        bundle.dl_sequence_times
    )

    if len(timestamps) != DL_LOOKBACK:

        raise DLEngineError(
            "Invalid sequence timestamp count."
        )

    if timestamps.hasnans:

        raise DLEngineError(
            "Invalid sequence timestamps."
        )

    if timestamps[-1] != bundle.decision_time:

        raise DLEngineError(
            "Sequence decision time mismatch."
        )

    if (timestamps > bundle.decision_time).any():

        raise DLEngineError(
            "Future sequence observations detected."
        )

    differences = (
        timestamps.to_series()
        .diff()
        .dropna()
    )

    if not differences.eq(
        pd.Timedelta(minutes=15)
    ).all():

        raise DLEngineError(
            "Non-contiguous sequence timestamps."
        )

    return sequence.astype(
        np.float32,
        copy=False,
    )


# ============================================================
# 15. SYNTHETIC INPUT CONSTRUCTION
# ============================================================

def create_synthetic_inputs(
    signatures,
    seed=42,
):

    """
    Construct synthetic tensors only for
    technical forward-inference testing.

    These are not market predictions.
    """

    tf = import_tensorflow()

    rng = np.random.default_rng(seed)

    named_inputs = {}

    for signature in signatures:

        shape = list(signature["shape"])

        if not shape:

            raise DLEngineError(
                "Unsupported scalar input."
            )

        if shape[0] not in (None, 1):

            raise DLEngineError(
                "Unsupported fixed batch size."
            )

        shape[0] = 1

        if any(
            dimension is None
            for dimension in shape[1:]
        ):

            raise DLEngineError(
                "Unsupported dynamic input dimension."
            )

        dtype = tf.as_dtype(
            signature["dtype"]
        )

        if dtype.is_floating:

            values = rng.normal(
                loc=0.0,
                scale=0.1,
                size=shape,
            ).astype(dtype.as_numpy_dtype)

        elif dtype.is_integer or dtype == tf.bool:

            values = np.zeros(
                shape,
                dtype=dtype.as_numpy_dtype,
            )

        else:

            raise DLEngineError(
                f"Unsupported dtype: {dtype.name}"
            )

        named_inputs[
            signature["name"]
        ] = values

    return named_inputs


# ============================================================
# 16. PREPARED INPUT VALIDATION
# ============================================================

def validate_prepared_inputs(
    arrays,
    signatures,
):

    tf = import_tensorflow()

    expected_names = [
        signature["name"]
        for signature in signatures
    ]

    if isinstance(arrays, dict):

        if set(arrays) != set(expected_names):

            raise DLEngineError(
                "Named input mismatch.\n"
                f"Expected: {expected_names}\n"
                f"Received: {list(arrays)}"
            )

        named_inputs = dict(arrays)

    else:

        if isinstance(arrays, np.ndarray):
            arrays = [arrays]

        if not isinstance(arrays, (list, tuple)):

            raise DLEngineError(
                "Expected dictionary or ordered arrays."
            )

        if len(arrays) != len(signatures):

            raise DLEngineError(
                "Model input count mismatch."
            )

        named_inputs = {
            signature["name"]: array
            for signature, array
            in zip(signatures, arrays)
        }

    validated = {}

    for signature in signatures:

        name = signature["name"]

        array = np.asarray(
            named_inputs[name]
        )

        expected_shape = signature["shape"]

        if array.ndim != len(expected_shape):

            raise DLEngineError(
                f"{name}: input rank mismatch."
            )

        if array.shape[0] != 1:

            raise DLEngineError(
                f"{name}: expected batch size one."
            )

        for actual, expected in zip(
            array.shape,
            expected_shape,
        ):

            if expected is not None:

                if actual != expected:

                    raise DLEngineError(
                        f"{name}: input shape mismatch. "
                        f"{array.shape} vs {expected_shape}"
                    )

        dtype = tf.as_dtype(
            signature["dtype"]
        )

        if array.dtype != np.dtype(
            dtype.as_numpy_dtype
        ):

            raise DLEngineError(
                f"{name}: dtype mismatch."
            )

        if not np.isfinite(array).all():

            raise DLEngineError(
                f"{name}: non-finite input."
            )

        validated[name] = array

    return validated


# ============================================================
# 17. CORRECTED KERAS INPUT PACKAGING
# ============================================================

def package_model_inputs(
    model,
    named_inputs,
):

    """
    Preserve the original Keras input structure.

    Dictionary models receive dictionaries.
    List models receive ordered lists.
    Tuple models receive ordered tuples.
    Single-input models receive one array.
    """

    expected_structure = model.input

    def resolve_tensor(tensor):

        name = normalize_input_name(
            tensor.name
        )

        if name not in named_inputs:

            raise DLEngineError(
                f"Missing named input: {name}"
            )

        return named_inputs[name]

    if isinstance(expected_structure, dict):

        packaged = {}

        for key, tensor in expected_structure.items():

            packaged[key] = resolve_tensor(
                tensor
            )

        return packaged

    if isinstance(expected_structure, list):

        return [
            resolve_tensor(tensor)
            for tensor in expected_structure
        ]

    if isinstance(expected_structure, tuple):

        return tuple(
            resolve_tensor(tensor)
            for tensor in expected_structure
        )

    return resolve_tensor(
        expected_structure
    )


# ============================================================
# 18. CORRECTED RAW FORWARD INFERENCE
# ============================================================

def forward_head(
    model,
    arrays,
    metadata,
):

    named_inputs = validate_prepared_inputs(
        arrays,
        metadata["input_signatures"],
    )

    model_input = package_model_inputs(
        model,
        named_inputs,
    )

    try:

        output = model(
            model_input,
            training=False,
        )

    except Exception as exc:

        raise DLEngineError(
            f"{metadata['model_name']}: "
            f"forward inference failed: {exc}"
        ) from exc

    if isinstance(output, dict):

        if len(output) != 1:

            raise DLEngineError(
                "Unexpected multiple model outputs."
            )

        output = next(
            iter(output.values())
        )

    elif isinstance(output, (list, tuple)):

        if len(output) != 1:

            raise DLEngineError(
                "Unexpected multiple model outputs."
            )

        output = output[0]

    output = np.asarray(output)

    expected_shape = list(
        metadata["output_signatures"][0]["shape"]
    )

    expected_shape[0] = 1

    if list(output.shape) != expected_shape:

        raise DLEngineError(
            f"{metadata['model_name']}: "
            f"output shape mismatch. "
            f"{output.shape} vs {expected_shape}"
        )

    if not np.isfinite(output).all():

        raise DLEngineError(
            "Non-finite model output."
        )

    return output


# ============================================================
# 19. MAIN DL ENGINE
# ============================================================

class DLEngine:

    def __init__(
        self,
        project_root=None,
        trusted_local_models=False,
    ):

        self.project_root = discover_project_root(
            project_root
        )

        self.search_directories = discover_dl_directory(
            self.project_root
        )

        self.trusted_local_models = (
            trusted_local_models
        )

        self.models = {}

        self.metadata = {}

        self.manifests = {}

        self.loaded = False

    # --------------------------------------------------------
    # Load original frozen models
    # --------------------------------------------------------

    def load_models(self):

        temporary_models = {}

        temporary_metadata = {}

        temporary_manifests = {}

        for architecture in ARCHITECTURES:

            path = locate_research_manifest(
                architecture,
                self.search_directories,
            )

            temporary_manifests[architecture] = {
                "path": (
                    str(path)
                    if path is not None
                    else None
                ),

                "available": path is not None,

                "content": load_research_manifest(
                    path
                ),
            }

        for model_name in MODEL_REGISTRY:

            model, metadata = load_frozen_head(
                model_name,
                self.search_directories,
                trusted_local_models=(
                    self.trusted_local_models
                ),
            )

            temporary_models[model_name] = model

            temporary_metadata[model_name] = metadata

        self.models = temporary_models

        self.metadata = temporary_metadata

        self.manifests = temporary_manifests

        self.loaded = True

        return self.metadata

    # --------------------------------------------------------
    # Ensure complete registry
    # --------------------------------------------------------

    def ensure_loaded(self):

        if not self.loaded:
            self.load_models()

        if set(self.models) != set(MODEL_REGISTRY):

            raise DLEngineError(
                "Incomplete frozen DL registry."
            )

    # --------------------------------------------------------
    # Check model file and weight integrity
    # --------------------------------------------------------

    def verify_integrity(self):

        self.ensure_loaded()

        checks = {}

        for name, model in self.models.items():

            metadata = self.metadata[name]

            current_file_hash = calculate_sha256(
                metadata["path"]
            )

            current_weight_hash = (
                calculate_weight_fingerprint(model)
            )

            checks[name] = {
                "file_unchanged": (
                    current_file_hash
                    == metadata["file_sha256"]
                ),

                "weights_unchanged": (
                    current_weight_hash
                    == metadata[
                        "runtime_weight_fingerprint"
                    ]
                ),

                "observed_hash_match": (
                    current_file_hash
                    == OBSERVED_CHECKPOINT_HASHES[name]
                ),
            }

        if not all(
            all(values.values())
            for values in checks.values()
        ):

            raise DLEngineError(
                "Frozen DL model integrity failed."
            )

        return checks

    # --------------------------------------------------------
    # Inspect File 01 market features
    # --------------------------------------------------------

    def inspect_market_features(
        self,
        bundle,
    ):

        sequence = validate_market_sequence(bundle)

        actual_count = int(
            sequence.shape[-1]
        )

        return {
            "decision_time": str(
                bundle.decision_time
            ),

            "sequence_shape": sequence.shape,

            "sequence_features": actual_count,

            "sequence_lookback": DL_LOOKBACK,

            "sequence_finite": True,

            "feature_order_verified": True,

            "original_model_features": (
                ORIGINAL_MODEL_FEATURE_COUNT
            ),

            "feature_count_difference": (
                ORIGINAL_MODEL_FEATURE_COUNT
                - actual_count
            ),

            "original_model_shape_compatible": (
                actual_count
                == ORIGINAL_MODEL_FEATURE_COUNT
            ),

            "sequence_parity_verified": (
                DL_SEQUENCE_PARITY_VERIFIED
            ),

            "preprocessing_verified": (
                DL_PREPROCESSING_VERIFIED
            ),

            "output_decoding_verified": (
                DL_OUTPUT_DECODING_VERIFIED
            ),

            "inference_ready": False,
        }

    # --------------------------------------------------------
    # Synthetic diagnostic inference
    # --------------------------------------------------------

    def run_diagnostic_inference(
        self,
        seed=42,
    ):

        self.ensure_loaded()

        integrity_before = self.verify_integrity()

        predictions = {}

        for index, name in enumerate(MODEL_REGISTRY):

            metadata = self.metadata[name]

            arrays = create_synthetic_inputs(
                metadata["input_signatures"],
                seed=seed + index,
            )

            output = forward_head(
                self.models[name],
                arrays,
                metadata,
            )

            predictions[name] = DLHeadResult(
                model_name=name,

                architecture=metadata["architecture"],

                target=metadata["target"],

                raw_output=output.tolist(),

                output_shape=list(output.shape),

                model_sha256=metadata["file_sha256"],

                diagnostic_only=True,

                interpreted=False,
            )

        integrity_after = self.verify_integrity()

        return DLAnalysis(
            decision_time=None,

            predictions=predictions,

            validation={
                "module_version": MODULE_VERSION,

                "model_count": len(self.models),

                "synthetic_inputs": True,

                "diagnostic_only": True,

                "market_prediction": False,

                "original_weight_hash_verified": False,

                "sequence_parity_verified": False,

                "preprocessing_verified": False,

                "output_decoding_verified": False,

                "integrity_before": integrity_before,

                "integrity_after": integrity_after,

                "original_weights_modified": False,

                "new_training_performed": False,

                "direction_override_applied": False,

                "additional_no_trade_filter": False,

                "automatic_trading": False,

                "production_inference_ready": False,
            },
        )

    # --------------------------------------------------------
    # Prepared tensor inference
    # --------------------------------------------------------

    def predict_prepared_inputs(
        self,
        model_name,
        prepared_inputs,
        diagnostic_only=True,
    ):

        if not diagnostic_only:

            raise DLEngineError(
                "Production DL inference is blocked. "
                "Original feature construction, "
                "preprocessing and output decoding "
                "remain unverified."
            )

        self.ensure_loaded()

        if model_name not in self.models:

            raise DLEngineError(
                f"Unknown DL model: {model_name}"
            )

        self.verify_integrity()

        metadata = self.metadata[model_name]

        output = forward_head(
            self.models[model_name],
            prepared_inputs,
            metadata,
        )

        self.verify_integrity()

        return DLHeadResult(
            model_name=model_name,

            architecture=metadata["architecture"],

            target=metadata["target"],

            raw_output=output.tolist(),

            output_shape=list(output.shape),

            model_sha256=metadata["file_sha256"],

            diagnostic_only=True,

            interpreted=False,
        )

    # --------------------------------------------------------
    # Market analysis interface for integrated engine
    # --------------------------------------------------------

    def analyze_features(
        self,
        bundle,
    ):

        inspection = self.inspect_market_features(
            bundle
        )

        return {
            "status": "PARITY_PENDING",

            "market_features": inspection,

            "predictions": None,

            "entry_optimization_applied": False,

            "direction_override_applied": False,

            "additional_no_trade_filter": False,

            "production_inference_ready": False,

            "reason": (
                "Original 62-feature sequence, "
                "configuration formulas, preprocessing "
                "and output decoding require verification."
            ),
        }

    # --------------------------------------------------------
    # Registry report
    # --------------------------------------------------------

    def get_model_report(self):

        self.ensure_loaded()

        rows = []

        for name, metadata in self.metadata.items():

            rows.append({
                "Architecture": (
                    metadata["architecture"]
                ),

                "Target": metadata["target"],

                "Inputs": len(
                    metadata["input_signatures"]
                ),

                "Input_Structure": (
                    metadata["input_structure"]
                ),

                "Input_Shapes": str([
                    item["shape"]
                    for item
                    in metadata["input_signatures"]
                ]),

                "Output_Shapes": str([
                    item["shape"]
                    for item
                    in metadata["output_signatures"]
                ]),

                "Parameters": (
                    metadata["parameter_count"]
                ),

                "Hash_Match": (
                    metadata[
                        "observed_checkpoint_hash_verified"
                    ]
                ),

                "Status": "LOADED",
            })

        return pd.DataFrame(rows)


# ============================================================
# 20. DIAGNOSTIC REPORT
# ============================================================

def print_diagnostic_report(analysis):

    print("=" * 75)

    print("BTCUSD V3 — DL DIAGNOSTIC INFERENCE")

    print("=" * 75)

    for name, result in analysis.predictions.items():

        print()

        print("Model:", name)

        print("Target:", result.target)

        print(
            "Output shape:",
            result.output_shape,
        )

        print(
            "Raw diagnostic output:",
            result.raw_output,
        )

        print("Interpreted: NO")

    print()

    print(
        "Synthetic outputs are not market predictions."
    )

    print("=" * 75)


# ============================================================
# 21. COMPLETE SELF-TEST
# ============================================================

def run_self_test(
    project_root=None,
    trusted_local_models=False,
):

    tf = import_tensorflow()

    print("=" * 75)

    print("BTCUSD V3 — DL ENGINE SELF-TEST")

    print("Module version:", MODULE_VERSION)

    print("=" * 75)

    print()

    print(
        "TensorFlow version:",
        tf.__version__,
    )

    print(
        "Available CPU devices:",
        len(
            tf.config.list_physical_devices("CPU")
        ),
    )

    print(
        "Available GPU devices:",
        len(
            tf.config.list_physical_devices("GPU")
        ),
    )

    engine = DLEngine(
        project_root=project_root,
        trusted_local_models=trusted_local_models,
    )

    print()

    print(
        "Project root:",
        engine.project_root,
    )

    print()

    print("--- FROZEN DL MODEL LOADING ---")

    engine.load_models()

    for name, metadata in engine.metadata.items():

        print()

        print(f"[PASS] {name} loaded")

        print(
            "       Path:",
            metadata["path"],
        )

        print(
            "       SHA256:",
            metadata["file_sha256"],
        )

        print(
            "       Input structure:",
            metadata["input_structure"],
        )

        print(
            "       Input signatures:",
            metadata["input_signatures"],
        )

        print(
            "       Output signatures:",
            metadata["output_signatures"],
        )

        print(
            "       Parameters:",
            metadata["parameter_count"],
        )

        print(
            "       Previous checkpoint hash match:",
            metadata[
                "observed_checkpoint_hash_verified"
            ],
        )

    print()

    print("--- FROZEN RESEARCH MANIFESTS ---")

    for architecture, manifest in (
        engine.manifests.items()
    ):

        print(
            architecture,
            "manifest available:",
            manifest["available"],
        )

        print(
            "Path:",
            manifest["path"],
        )

    print()

    print("--- MODEL REGISTRY ---")

    print(
        engine.get_model_report().to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # File 01 market sequence inspection
    # --------------------------------------------------------

    history, decision_time = create_test_history()

    bundle = build_all_features(
        history,
        decision_time,
        include_dl_diagnostics=True,
    )

    market_inspection = (
        engine.inspect_market_features(bundle)
    )

    print()

    print("--- MARKET SEQUENCE INSPECTION ---")

    print(
        "Current diagnostic sequence:",
        market_inspection["sequence_shape"],
    )

    print(
        "Original model sequence:",
        (
            1,
            ORIGINAL_MODEL_LOOKBACK,
            ORIGINAL_MODEL_FEATURE_COUNT,
        ),
    )

    print(
        "Feature count difference:",
        market_inspection[
            "feature_count_difference"
        ],
    )

    print(
        "Production market inference ready:",
        market_inspection["inference_ready"],
    )

    # --------------------------------------------------------
    # Synthetic forward inference
    # --------------------------------------------------------

    print()

    print("--- RUNNING SYNTHETIC INFERENCE ---")

    first = engine.run_diagnostic_inference(
        seed=42
    )

    print("[PASS] First inference completed")

    second = engine.run_diagnostic_inference(
        seed=42
    )

    print("[PASS] Repeated inference completed")

    checks = {}

    checks["All ten frozen heads loaded"] = (
        len(engine.models) == 10
    )

    checks["Five GRU heads loaded"] = (
        sum(
            metadata["architecture"] == "GRU"
            for metadata
            in engine.metadata.values()
        ) == 5
    )

    checks["Five LSTM heads loaded"] = (
        sum(
            metadata["architecture"] == "LSTM"
            for metadata
            in engine.metadata.values()
        ) == 5
    )

    # --------------------------------------------------------
    # Individual model validation
    # --------------------------------------------------------

    for name in MODEL_REGISTRY:

        metadata = engine.metadata[name]

        result_a = first.predictions[name]

        result_b = second.predictions[name]

        checks[f"{name}: architecture"] = bool(
            validate_architecture(
                engine.models[name],
                metadata["architecture"],
            )
        )

        checks[f"{name}: input signature"] = (
            metadata["signature_verified"]
        )

        checks[f"{name}: output shape"] = (
            result_a.output_shape
            == [
                1,
                MODEL_REGISTRY[name][
                    "output_dimension"
                ],
            ]
        )

        checks[f"{name}: finite output"] = bool(
            np.isfinite(
                np.asarray(
                    result_a.raw_output
                )
            ).all()
        )

        checks[
            f"{name}: deterministic inference"
        ] = bool(
            np.allclose(
                np.asarray(
                    result_a.raw_output
                ),
                np.asarray(
                    result_b.raw_output
                ),
                rtol=1e-6,
                atol=1e-7,
            )
        )

    # --------------------------------------------------------
    # Market sequence checks
    # --------------------------------------------------------

    checks["Diagnostic market sequence shape"] = (
        market_inspection["sequence_shape"]
        == (
            1,
            DL_LOOKBACK,
            DL_FEATURE_COUNT,
        )
    )

    checks["Diagnostic market feature order"] = (
        market_inspection[
            "feature_order_verified"
        ]
    )

    checks["Diagnostic market sequence finite"] = (
        market_inspection["sequence_finite"]
    )

    checks["Original 62-feature contract verified"] = (
        all(
            metadata["signature_verified"]
            for metadata
            in engine.metadata.values()
        )
    )

    # --------------------------------------------------------
    # Integrity checks
    # --------------------------------------------------------

    integrity = engine.verify_integrity()

    checks["All checkpoint files unchanged"] = (
        all(
            item["file_unchanged"]
            for item in integrity.values()
        )
    )

    checks["All runtime weights unchanged"] = (
        all(
            item["weights_unchanged"]
            for item in integrity.values()
        )
    )

    checks["Previous checkpoint hashes matched"] = (
        all(
            item["observed_hash_match"]
            for item in integrity.values()
        )
    )

    checks["No direction override"] = (
        not first.validation[
            "direction_override_applied"
        ]
    )

    checks["No additional NO_TRADE filter"] = (
        not first.validation[
            "additional_no_trade_filter"
        ]
    )

    # --------------------------------------------------------
    # Production inference safety
    # --------------------------------------------------------

    try:

        engine.predict_prepared_inputs(
            model_name="GRU_Entry_Touched",
            prepared_inputs={},
            diagnostic_only=False,
        )

        checks[
            "Production inference safety"
        ] = False

    except DLEngineError as exc:

        checks[
            "Production inference safety"
        ] = (
            "blocked" in str(exc).lower()
        )

    # --------------------------------------------------------
    # Invalid input count rejection
    # --------------------------------------------------------

    try:

        engine.predict_prepared_inputs(
            model_name="GRU_Entry_Touched",
            prepared_inputs={},
            diagnostic_only=True,
        )

        checks[
            "Invalid input count rejected"
        ] = False

    except DLEngineError:

        checks[
            "Invalid input count rejected"
        ] = True

    # --------------------------------------------------------
    # Invalid sequence dimensions rejection
    # --------------------------------------------------------

    try:

        engine.predict_prepared_inputs(
            model_name="GRU_Entry_Touched",

            prepared_inputs={
                "market_sequence": np.zeros(
                    (1, 64, 38),
                    dtype=np.float32,
                ),

                "configuration": np.zeros(
                    (1, 3),
                    dtype=np.float32,
                ),
            },

            diagnostic_only=True,
        )

        checks[
            "Invalid 38-feature model input rejected"
        ] = False

    except DLEngineError as exc:

        checks[
            "Invalid 38-feature model input rejected"
        ] = (
            "shape mismatch" in str(exc).lower()
        )

    # --------------------------------------------------------
    # Integrated interface safety
    # --------------------------------------------------------

    market_result = engine.analyze_features(
        bundle
    )

    checks[
        "Unverified market inference blocked"
    ] = (
        market_result["predictions"] is None
        and not market_result[
            "production_inference_ready"
        ]
    )

    # --------------------------------------------------------
    # Final report
    # --------------------------------------------------------

    print()

    print_diagnostic_report(first)

    print()

    print("--- VALIDATION CHECKS ---")

    for name, passed in checks.items():

        status = (
            "PASS"
            if passed
            else "FAIL"
        )

        print(f"[{status}] {name}")

    passed_count = sum(
        bool(value)
        for value in checks.values()
    )

    print()

    print("-" * 75)

    print(
        f"Validation checks: "
        f"{passed_count}/{len(checks)}"
    )

    print("Original GRU heads loaded: 5")

    print("Original LSTM heads loaded: 5")

    print("Named input packaging: TESTED")

    print("Checkpoint files modified: NO")

    print("Runtime model weights modified: NO")

    print("New training performed: NO")

    print("Direction override applied: NO")

    print("Additional NO_TRADE filters: NO")

    print("Protected research partitions loaded: NO")

    print("Original model sequence features: 62")

    print(
        "Current diagnostic sequence features:",
        DL_FEATURE_COUNT,
    )

    print("Original manifest weight parity: PENDING")

    print("Original sequence parity: PENDING")

    print("Original preprocessing parity: PENDING")

    print("Original output decoding: PENDING")

    print("Production inference authorized: NO")

    print("Automatic trading: NO")

    if not all(checks.values()):

        raise DLEngineError(
            "DL ENGINE SELF-TEST FAILED."
        )

    print()

    print("DL ENGINE SELF-TEST: PASSED")

    print("=" * 75)

    return {
        "engine": engine,

        "diagnostic_analysis": first,

        "market_inspection": market_inspection,

        "checks": checks,
    }


# ============================================================
# 22. DIRECT EXECUTION
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=(
            "BTCUSD V3 frozen DL engine self-test"
        )
    )

    parser.add_argument(
        "--project-root",
        type=str,
        default=None,
        help="Original Delta_Exchange directory",
    )

    parser.add_argument(
        "--trust-local-models",
        action="store_true",
        help=(
            "Confirm that the original local "
            "Keras checkpoints are trusted"
        ),
    )

    args = parser.parse_args()

    run_self_test(
        project_root=args.project_root,
        trusted_local_models=args.trust_local_models,
    )
