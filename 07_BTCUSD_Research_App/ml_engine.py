
"""
BTCUSD RESEARCH APP V3
============================================================
FILE 02: ml_engine.py

Responsibilities:
    1. Locate original frozen ML models.
    2. Load models without retraining.
    3. Validate model identity and feature schemas.
    4. Generate individual model predictions.
    5. Extract BUY, SELL and NO_TRADE probabilities.
    6. Calculate model agreement and confidence.
    7. Preserve original model decisions.
    8. Return structured ML analysis.
    9. Perform compatibility and integrity testing.

Restrictions:
    - No model retraining.
    - No model parameter modification.
    - No probability recalibration.
    - No additional NO_TRADE filters.
    - No DL direction override.
    - No automatic trading.
    - Numerical feature parity remains mandatory
      before production inference.
============================================================
"""

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Optional
import argparse
import hashlib
import json
import warnings

import joblib
import numpy as np
import pandas as pd

from feature_engineering import (
    FeatureBundle,
    FROZEN25_FEATURES,
    LAG140_FEATURES,
    LAGMOMENTUM146_FEATURES,
    build_all_features,
    validate_feature_frame,
)


# ============================================================
# 01. MODULE CONFIGURATION
# ============================================================

MODULE_VERSION = "3.0.0"

VALID_CLASSES = (
    "BUY",
    "SELL",
    "NO_TRADE",
)

PRIMARY_MODEL = "Frozen25"

MODEL_ORDER = [
    "Frozen25",
    "Lag140",
    "LagMomentum146",
]


class MLEngineError(RuntimeError):
    """ML model loading or inference error."""


# ============================================================
# 02. ORIGINAL MODEL REGISTRY
# ============================================================

MODEL_REGISTRY = {

    "Frozen25": {

        "filename": (
            "Strategy6_OOT_Frozen_Model.joblib"
        ),

        "manifest_names": [
            "Strategy6_OOT_Model_Manifest.json",
            "Strategy6_OOT_Frozen_Model_manifest.json",
        ],

        "feature_count": 25,

        "features": FROZEN25_FEATURES,

        "role": "PRIMARY",

    },

    "Lag140": {

        "filename": (
            "Strategy6_Lag140_Candidate_v1.joblib"
        ),

        "manifest_names": [
            "Strategy6_Lag140_Candidate_v1_manifest.json"
        ],

        "feature_count": 140,

        "features": LAG140_FEATURES,

        "role": "SUPPORTING",

    },

    "LagMomentum146": {

        "filename": (
            "Strategy6_LagMomentum146_Candidate_v1.joblib"
        ),

        "manifest_names": [
            "Strategy6_LagMomentum146_Candidate_v1_manifest.json"
        ],

        "feature_count": 146,

        "features": LAGMOMENTUM146_FEATURES,

        "role": "SUPPORTING",

    },

}


# ============================================================
# 03. STRUCTURED OUTPUT CONTRACTS
# ============================================================

@dataclass
class ModelPrediction:

    model_name: str

    model_role: str

    predicted_class: str

    confidence: float

    confidence_percent: float

    probability_buy: float

    probability_sell: float

    probability_no_trade: float

    probability_margin: float

    feature_count: int

    model_sha256: str

    diagnostic_only: bool

    def to_dict(self):

        return asdict(self)


@dataclass
class MLAnalysis:

    decision_time: pd.Timestamp

    primary_model: str

    primary_direction: str

    primary_confidence: float

    predictions: Dict[str, ModelPrediction]

    model_agreement: dict

    probability_summary: dict

    market_context: dict

    validation: dict

    def to_dict(self):

        return {

            "decision_time": str(
                self.decision_time
            ),

            "primary_model": self.primary_model,

            "primary_direction": (
                self.primary_direction
            ),

            "primary_confidence": (
                self.primary_confidence
            ),

            "predictions": {

                name: prediction.to_dict()

                for name, prediction
                in self.predictions.items()

            },

            "model_agreement": (
                self.model_agreement
            ),

            "probability_summary": (
                self.probability_summary
            ),

            "market_context": (
                self.market_context
            ),

            "validation": self.validation,

        }


# ============================================================
# 04. FILE INTEGRITY
# ============================================================

def calculate_sha256(path):

    path = Path(path)

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):

            digest.update(block)

    return digest.hexdigest()


def read_json(path):

    path = Path(path)

    try:

        with path.open(
            "r",
            encoding="utf-8-sig",
        ) as file:

            data = json.load(file)

    except Exception as exc:

        raise MLEngineError(
            f"Unable to read manifest: {path}"
        ) from exc

    if not isinstance(data, dict):

        raise MLEngineError(
            f"Invalid manifest format: {path}"
        )

    return data


# ============================================================
# 05. PROJECT DIRECTORY DISCOVERY
# ============================================================

def discover_project_root(project_root=None):

    if project_root is not None:

        root = Path(
            project_root
        ).expanduser().resolve()

        if not root.is_dir():

            raise MLEngineError(
                f"Project directory not found: {root}"
            )

        return root

    module_directory = Path(
        __file__
    ).resolve().parent

    current_directory = Path.cwd().resolve()

    candidates = list(dict.fromkeys([

        module_directory,

        *module_directory.parents,

        current_directory,

        *current_directory.parents,

    ]))

    for candidate in candidates:

        if (
            candidate
            / "05_ML_Training_And_Models"
        ).is_dir():

            return candidate

    return module_directory


def build_search_directories(project_root):

    root = Path(project_root).resolve()

    module_directory = Path(
        __file__
    ).resolve().parent

    candidates = [

        root / "05_ML_Training_And_Models",

        root / "models",

        root / "models" / "ml",

        root / "ML_Models",

        module_directory / "models",

        module_directory / "models" / "ml",

        module_directory,

        root,

    ]

    return [

        path

        for path in dict.fromkeys(candidates)

        if path.is_dir()

    ]


# ============================================================
# 06. MODEL FILE DISCOVERY
# ============================================================

def locate_model_file(
    model_name,
    search_directories,
):

    if model_name not in MODEL_REGISTRY:

        raise MLEngineError(
            f"Unknown model: {model_name}"
        )

    filename = MODEL_REGISTRY[
        model_name
    ]["filename"]

    matches = []

    for directory in search_directories:

        candidate = directory / filename

        if candidate.is_file():

            matches.append(
                candidate.resolve()
            )

    matches = list(dict.fromkeys(matches))

    if not matches:

        raise MLEngineError(

            f"Original model not found: {filename}\n"

            f"Searched directories:\n"

            + "\n".join(
                str(path)
                for path in search_directories
            )

        )

    if len(matches) > 1:

        hashes = {

            calculate_sha256(path)

            for path in matches

        }

        if len(hashes) > 1:

            raise MLEngineError(

                f"Conflicting copies of {filename}:\n"

                + "\n".join(
                    str(path)
                    for path in matches
                )

            )

    return matches[0]


def locate_manifest(
    model_name,
    model_path,
    search_directories,
):

    names = MODEL_REGISTRY[
        model_name
    ]["manifest_names"]

    directories = list(dict.fromkeys([

        model_path.parent,

        *search_directories,

    ]))

    matches = []

    for directory in directories:

        for name in names:

            candidate = directory / name

            if candidate.is_file():

                matches.append(
                    candidate.resolve()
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

            raise MLEngineError(
                f"Conflicting manifests for {model_name}."
            )

    return matches[0]


# ============================================================
# 07. MANIFEST UTILITIES
# ============================================================

def get_manifest_value(manifest, keys):

    if not manifest:

        return None

    lookup = {

        str(key).lower(): value

        for key, value in manifest.items()

    }

    for key in keys:

        value = lookup.get(
            key.lower()
        )

        if value is not None:

            return value

    return None


def get_manifest_features(manifest):

    value = get_manifest_value(

        manifest,

        [

            "feature_columns",

            "feature_names",

            "model_feature_columns",

            "model_feature_columns_25",

            "features",

        ],

    )

    if isinstance(value, list):

        if all(
            isinstance(item, str)
            for item in value
        ):

            return value

    return None


def get_manifest_hash(manifest):

    value = get_manifest_value(

        manifest,

        [

            "model_sha256",

            "model_file_sha256",

            "artifact_sha256",

            "sha256",

        ],

    )

    if value is None:

        return None

    if not isinstance(value, str):

        raise MLEngineError(
            "Invalid manifest SHA256 value."
        )

    value = value.strip().lower()

    if (
        len(value) != 64
        or any(
            char not in "0123456789abcdef"
            for char in value
        )
    ):

        raise MLEngineError(
            "Malformed manifest SHA256 value."
        )

    return value


# ============================================================
# 08. MODEL SCHEMA VALIDATION
# ============================================================

def get_model_feature_names(model):

    names = getattr(
        model,
        "feature_names_in_",
        None,
    )

    if names is not None:

        return [
            str(name)
            for name in names
        ]

    if hasattr(model, "steps"):

        for _, step in model.steps:

            names = getattr(
                step,
                "feature_names_in_",
                None,
            )

            if names is not None:

                return [
                    str(name)
                    for name in names
                ]

    return None


def get_model_feature_count(model):

    count = getattr(
        model,
        "n_features_in_",
        None,
    )

    if count is not None:

        return int(count)

    if hasattr(model, "steps"):

        for _, step in model.steps:

            count = getattr(
                step,
                "n_features_in_",
                None,
            )

            if count is not None:

                return int(count)

    return None


def get_model_classes(model):

    classes = getattr(
        model,
        "classes_",
        None,
    )

    if classes is None:

        if hasattr(model, "steps"):

            classes = getattr(
                model.steps[-1][1],
                "classes_",
                None,
            )

    if classes is None:

        raise MLEngineError(
            "Model does not expose classes_."
        )

    classes = [

        str(value).strip()

        for value in classes

    ]

    if (
        len(classes) != 3
        or set(classes) != set(VALID_CLASSES)
    ):

        raise MLEngineError(
            f"Unexpected model classes: {classes}"
        )

    return classes


def validate_loaded_model(
    model_name,
    model,
    manifest=None,
):

    registry = MODEL_REGISTRY[
        model_name
    ]

    expected_features = list(
        registry["features"]
    )

    expected_count = registry[
        "feature_count"
    ]

    if not callable(
        getattr(model, "predict", None)
    ):

        raise MLEngineError(
            f"{model_name}: predict() unavailable."
        )

    if not callable(
        getattr(model, "predict_proba", None)
    ):

        raise MLEngineError(
            f"{model_name}: predict_proba() unavailable."
        )

    model_features = get_model_feature_names(
        model
    )

    manifest_features = get_manifest_features(
        manifest
    )

    actual_count = get_model_feature_count(
        model
    )

    if actual_count is not None:

        if actual_count != expected_count:

            raise MLEngineError(

                f"{model_name}: feature count mismatch. "

                f"Expected={expected_count}, "

                f"Actual={actual_count}"

            )

    manifest_count = get_manifest_value(

        manifest,

        [

            "feature_count",

            "n_features",

            "n_features_in",

        ],

    )

    if manifest_count is not None:

        if int(manifest_count) != expected_count:

            raise MLEngineError(
                f"{model_name}: manifest count mismatch."
            )

    if model_features is not None:

        if model_features != expected_features:

            missing = sorted(

                set(expected_features)

                - set(model_features)

            )

            extra = sorted(

                set(model_features)

                - set(expected_features)

            )

            raise MLEngineError(

                f"{model_name}: model schema mismatch.\n"

                f"Missing: {missing}\n"

                f"Extra: {extra}\n"

                f"Exact order match: False"

            )

    if manifest_features is not None:

        if manifest_features != expected_features:

            raise MLEngineError(

                f"{model_name}: manifest feature "

                "names or order mismatch."

            )

    if (
        model_features is None
        and manifest_features is None
    ):

        raise MLEngineError(

            f"{model_name}: feature names cannot "

            "be verified from model or manifest."

        )

    classes = get_model_classes(
        model
    )

    return {

        "feature_count": expected_count,

        "feature_names_verified": True,

        "feature_order_verified": True,

        "classes": classes,

        "predict_available": True,

        "predict_proba_available": True,

        "schema_passed": True,

    }


# ============================================================
# 09. MODEL LOADING
# ============================================================

def load_original_model(
    model_name,
    search_directories,
    trusted_local_models=False,
):

    # Joblib uses pickle-based serialization.
    # Only load original files from trusted sources.

    if not trusted_local_models:

        raise MLEngineError(

            "Model loading requires explicit confirmation "

            "that the local joblib files are trusted."

        )

    model_path = locate_model_file(

        model_name,

        search_directories,

    )

    manifest_path = locate_manifest(

        model_name,

        model_path,

        search_directories,

    )

    manifest = (

        read_json(manifest_path)

        if manifest_path is not None

        else None

    )

    hash_before = calculate_sha256(
        model_path
    )

    expected_hash = get_manifest_hash(
        manifest
    )

    if expected_hash is not None:

        if hash_before != expected_hash:

            raise MLEngineError(

                f"{model_name}: original model "

                "SHA256 mismatch."

            )

    try:

        with warnings.catch_warnings(
            record=True
        ) as captured:

            warnings.simplefilter("always")

            model = joblib.load(
                model_path
            )

        warning_messages = [

            str(item.message)

            for item in captured

        ]

    except Exception as exc:

        raise MLEngineError(

            f"{model_name}: model loading failed.\n"

            f"Path: {model_path}\n"

            f"Error: {exc}"

        ) from exc

    # Do not silently accept incompatible sklearn versions.

    for item in captured:

        if (
            item.category.__name__
            == "InconsistentVersionWarning"
        ):

            raise MLEngineError(

                f"{model_name}: scikit-learn version "

                f"incompatibility: {item.message}"

            )

    schema = validate_loaded_model(

        model_name,

        model,

        manifest,

    )

    hash_after = calculate_sha256(
        model_path
    )

    if hash_before != hash_after:

        raise MLEngineError(
            f"{model_name}: model file changed during load."
        )

    metadata = {

        "model_name": model_name,

        "role": MODEL_REGISTRY[
            model_name
        ]["role"],

        "path": str(model_path),

        "manifest_path": (

            str(manifest_path)

            if manifest_path is not None

            else None

        ),

        "manifest_available": (
            manifest is not None
        ),

        "manifest_hash_verified": (
            expected_hash is not None
        ),

        "sha256": hash_before,

        "size_bytes": model_path.stat().st_size,

        "model_type": type(model).__name__,

        "schema": schema,

        "warnings": warning_messages,

        "loaded": True,

    }

    return model, metadata


# ============================================================
# 10. FEATURE BUNDLE VALIDATION
# ============================================================

def validate_ml_feature_bundle(bundle):

    if not isinstance(
        bundle,
        FeatureBundle,
    ):

        raise MLEngineError(
            "Expected FeatureBundle from File 01."
        )

    frames = {

        "Frozen25": bundle.frozen25,

        "Lag140": bundle.lag140,

        "LagMomentum146": (
            bundle.lagmomentum146
        ),

    }

    for model_name, frame in frames.items():

        validate_feature_frame(

            frame,

            MODEL_REGISTRY[
                model_name
            ]["features"],

            model_name,

        )

    if not bundle.validation.get(
        "completed_candles_only",
        False,
    ):

        raise MLEngineError(
            "Completed-candle validation missing."
        )

    if bundle.validation.get(
        "future_candles_used",
        True,
    ):

        raise MLEngineError(
            "Future candle usage detected."
        )

    if any(

        timestamp > bundle.decision_time

        for timestamp
        in bundle.source_times.values()

    ):

        raise MLEngineError(
            "Invalid feature source timestamp."
        )

    if not np.array_equal(

        bundle.frozen25.to_numpy(),

        frames["Frozen25"].to_numpy(),

    ):

        raise MLEngineError(
            "Frozen25 feature integrity failed."
        )

    if not np.array_equal(

        bundle.lag140.to_numpy(),

        bundle.lagmomentum146[
            LAG140_FEATURES
        ].to_numpy(),

    ):

        raise MLEngineError(
            "Lag140 base feature mismatch."
        )

    return frames


# ============================================================
# 11. INDIVIDUAL MODEL PREDICTION
# ============================================================

def predict_single_model(
    model_name,
    model,
    feature_frame,
    metadata,
    diagnostic_only=True,
):

    registry = MODEL_REGISTRY[
        model_name
    ]

    validate_feature_frame(

        feature_frame,

        registry["features"],

        model_name,

    )

    try:

        predicted = model.predict(
            feature_frame
        )

        probabilities = model.predict_proba(
            feature_frame
        )

    except Exception as exc:

        raise MLEngineError(

            f"{model_name}: prediction failed: {exc}"

        ) from exc

    predicted = np.asarray(
        predicted
    )

    probabilities = np.asarray(

        probabilities,

        dtype=np.float64,

    )

    if predicted.shape != (1,):

        raise MLEngineError(

            f"{model_name}: invalid prediction shape "

            f"{predicted.shape}"

        )

    if probabilities.shape != (1, 3):

        raise MLEngineError(

            f"{model_name}: invalid probability shape "

            f"{probabilities.shape}"

        )

    if not np.isfinite(
        probabilities
    ).all():

        raise MLEngineError(
            f"{model_name}: invalid probabilities."
        )

    if (
        (probabilities < 0).any()
        or (probabilities > 1).any()
    ):

        raise MLEngineError(
            f"{model_name}: probability bounds failed."
        )

    if not np.isclose(

        probabilities.sum(),

        1.0,

        atol=1e-6,

        rtol=0,

    ):

        raise MLEngineError(
            f"{model_name}: probabilities do not sum to 1."
        )

    classes = get_model_classes(
        model
    )

    # Map probabilities using original class order.
    # Never assume BUY, SELL and NO_TRADE positions.

    probability_map = {

        label: float(probabilities[0, index])

        for index, label in enumerate(classes)

    }

    predicted_class = str(
        predicted[0]
    ).strip()

    if predicted_class not in VALID_CLASSES:

        raise MLEngineError(

            f"{model_name}: unexpected predicted "

            f"class {predicted_class}"

        )

    # Preserve the original predict() decision.
    # Confidence is its associated probability.

    confidence = probability_map[
        predicted_class
    ]

    sorted_probabilities = sorted(

        probability_map.values(),

        reverse=True,

    )

    margin = (

        sorted_probabilities[0]

        - sorted_probabilities[1]

    )

    return ModelPrediction(

        model_name=model_name,

        model_role=registry["role"],

        predicted_class=predicted_class,

        confidence=confidence,

        confidence_percent=confidence * 100,

        probability_buy=probability_map["BUY"],

        probability_sell=probability_map["SELL"],

        probability_no_trade=(
            probability_map["NO_TRADE"]
        ),

        probability_margin=margin,

        feature_count=registry["feature_count"],

        model_sha256=metadata["sha256"],

        diagnostic_only=diagnostic_only,

    )


# ============================================================
# 12. MODEL AGREEMENT ANALYSIS
# ============================================================

def analyze_model_agreement(predictions):

    if set(predictions) != set(MODEL_ORDER):

        raise MLEngineError(
            "All three model predictions are required."
        )

    votes = {

        label: 0

        for label in VALID_CLASSES

    }

    for prediction in predictions.values():

        votes[
            prediction.predicted_class
        ] += 1

    primary_direction = predictions[
        PRIMARY_MODEL
    ].predicted_class

    primary_agreement = sum(

        prediction.predicted_class
        == primary_direction

        for prediction in predictions.values()

    )

    unique_directions = {

        prediction.predicted_class

        for prediction in predictions.values()

    }

    if len(unique_directions) == 1:

        agreement_type = "UNANIMOUS"

    elif len(unique_directions) == 2:

        agreement_type = "PARTIAL_AGREEMENT"

    else:

        agreement_type = "FULL_DISAGREEMENT"

    directional_conflict = (

        votes["BUY"] > 0

        and votes["SELL"] > 0

    )

    return {

        "buy_votes": votes["BUY"],

        "sell_votes": votes["SELL"],

        "no_trade_votes": votes["NO_TRADE"],

        "agreement_type": agreement_type,

        "primary_direction": primary_direction,

        "models_agreeing_with_primary": (
            primary_agreement
        ),

        "agreement_percent": (

            primary_agreement

            / len(predictions)

            * 100

        ),

        "directional_conflict": (
            directional_conflict
        ),

        "primary_direction_overridden": False,

        "additional_no_trade_filter": False,

    }


# ============================================================
# 13. PROBABILITY SUMMARY
# ============================================================

def summarize_probabilities(predictions):

    values = list(
        predictions.values()
    )

    mean_buy = float(np.mean([

        item.probability_buy

        for item in values

    ]))

    mean_sell = float(np.mean([

        item.probability_sell

        for item in values

    ]))

    mean_no_trade = float(np.mean([

        item.probability_no_trade

        for item in values

    ]))

    primary = predictions[
        PRIMARY_MODEL
    ]

    return {

        "primary_buy_probability": (
            primary.probability_buy
        ),

        "primary_sell_probability": (
            primary.probability_sell
        ),

        "primary_no_trade_probability": (
            primary.probability_no_trade
        ),

        "mean_buy_probability": mean_buy,

        "mean_sell_probability": mean_sell,

        "mean_no_trade_probability": mean_no_trade,

        "mean_model_confidence": float(np.mean([

            item.confidence

            for item in values

        ])),

        "summary_is_diagnostic": True,

        "ensemble_decision_applied": False,

        "probability_recalibration_applied": False,

    }


# ============================================================
# 14. MAIN ML ENGINE
# ============================================================

class MLEngine:

    def __init__(

        self,

        project_root=None,

        trusted_local_models=False,

    ):

        self.project_root = discover_project_root(
            project_root
        )

        self.search_directories = (
            build_search_directories(
                self.project_root
            )
        )

        self.trusted_local_models = (
            trusted_local_models
        )

        self.models = {}

        self.metadata = {}

        self.loaded = False

    # --------------------------------------------------------
    # Load original frozen models
    # --------------------------------------------------------

    def load_models(self):

        temporary_models = {}

        temporary_metadata = {}

        for model_name in MODEL_ORDER:

            model, metadata = load_original_model(

                model_name,

                self.search_directories,

                trusted_local_models=(
                    self.trusted_local_models
                ),

            )

            temporary_models[
                model_name
            ] = model

            temporary_metadata[
                model_name
            ] = metadata

        self.models = temporary_models

        self.metadata = temporary_metadata

        self.loaded = True

        return self.metadata

    # --------------------------------------------------------
    # Ensure all models are available
    # --------------------------------------------------------

    def ensure_loaded(self):

        if not self.loaded:

            self.load_models()

        if set(self.models) != set(MODEL_ORDER):

            raise MLEngineError(
                "Incomplete ML model registry."
            )

    # --------------------------------------------------------
    # Verify model files remain unchanged
    # --------------------------------------------------------

    def verify_integrity(self):

        self.ensure_loaded()

        checks = {}

        for name, metadata in self.metadata.items():

            current_hash = calculate_sha256(
                metadata["path"]
            )

            checks[name] = (

                current_hash

                == metadata["sha256"]

            )

        if not all(checks.values()):

            raise MLEngineError(
                "Original model file integrity failed."
            )

        return checks

    # --------------------------------------------------------
    # Predict from File 01 output
    # --------------------------------------------------------

    def analyze_features(

        self,

        bundle,

        diagnostic_only=True,

    ):

        self.ensure_loaded()

        frames = validate_ml_feature_bundle(
            bundle
        )

        parity_verified = bool(

            bundle.validation.get(

                "ml_numerical_parity_verified",

                False,

            )

        )

        if (
            not diagnostic_only
            and not parity_verified
        ):

            raise MLEngineError(

                "Production inference blocked: "

                "original ML numerical feature "

                "parity has not been verified."

            )

        integrity_before = (
            self.verify_integrity()
        )

        predictions = {}

        for model_name in MODEL_ORDER:

            predictions[model_name] = (
                predict_single_model(

                    model_name,

                    self.models[model_name],

                    frames[model_name],

                    self.metadata[model_name],

                    diagnostic_only=diagnostic_only,

                )
            )

        agreement = analyze_model_agreement(
            predictions
        )

        probability_summary = (
            summarize_probabilities(
                predictions
            )
        )

        primary = predictions[
            PRIMARY_MODEL
        ]

        integrity_after = (
            self.verify_integrity()
        )

        validation = {

            "module_version": MODULE_VERSION,

            "all_models_loaded": True,

            "model_count": len(self.models),

            "feature_schemas_verified": True,

            "completed_candles_only": True,

            "future_candles_used": False,

            "ml_numerical_parity_verified": (
                parity_verified
            ),

            "diagnostic_only": diagnostic_only,

            "production_inference_ready": (

                parity_verified

                and not diagnostic_only

            ),

            "integrity_before": integrity_before,

            "integrity_after": integrity_after,

            "original_models_modified": False,

            "original_strategies_modified": False,

            "new_training_performed": False,

            "additional_no_trade_filter": False,

            "direction_override_applied": False,

            "ensemble_decision_applied": False,

            "automatic_trading": False,

            "final_trade_decision_generated": False,

        }

        return MLAnalysis(

            decision_time=bundle.decision_time,

            primary_model=PRIMARY_MODEL,

            primary_direction=(
                primary.predicted_class
            ),

            primary_confidence=primary.confidence,

            predictions=predictions,

            model_agreement=agreement,

            probability_summary=probability_summary,

            market_context=bundle.market_context,

            validation=validation,

        )

    # --------------------------------------------------------
    # Predict directly from historical candles
    # --------------------------------------------------------

    def analyze_history(

        self,

        history,

        decision_time,

        diagnostic_only=True,

    ):

        bundle = build_all_features(

            history,

            decision_time,

            include_dl_diagnostics=False,

        )

        return self.analyze_features(

            bundle,

            diagnostic_only=diagnostic_only,

        )

    # --------------------------------------------------------
    # Model metadata report
    # --------------------------------------------------------

    def get_model_report(self):

        self.ensure_loaded()

        rows = []

        for name in MODEL_ORDER:

            metadata = self.metadata[name]

            rows.append({

                "Model": name,

                "Role": metadata["role"],

                "Features": metadata[
                    "schema"
                ]["feature_count"],

                "Model_Type": metadata["model_type"],

                "Size_MB": round(

                    metadata["size_bytes"]

                    / (1024 ** 2),

                    4,

                ),

                "Manifest_Available": (
                    metadata["manifest_available"]
                ),

                "Manifest_Hash_Verified": (
                    metadata["manifest_hash_verified"]
                ),

                "Schema_Verified": (
                    metadata["schema"]["schema_passed"]
                ),

                "Status": "LOADED",

            })

        return pd.DataFrame(rows)


# ============================================================
# 15. DISPLAY UTILITIES
# ============================================================

def prediction_dataframe(analysis):

    rows = []

    for name in MODEL_ORDER:

        prediction = analysis.predictions[
            name
        ]

        rows.append({

            "Model": name,

            "Role": prediction.model_role,

            "Prediction": prediction.predicted_class,

            "BUY_%": round(

                prediction.probability_buy * 100,

                4,

            ),

            "SELL_%": round(

                prediction.probability_sell * 100,

                4,

            ),

            "NO_TRADE_%": round(

                prediction.probability_no_trade * 100,

                4,

            ),

            "Confidence_%": round(

                prediction.confidence_percent,

                4,

            ),

        })

    return pd.DataFrame(rows)


def print_ml_analysis(analysis):

    print("=" * 75)

    print("BTCUSD V3 — ML MARKET ANALYSIS")

    print("=" * 75)

    print(
        "Decision time:",
        analysis.decision_time,
    )

    print()

    print(
        prediction_dataframe(
            analysis
        ).to_string(index=False)
    )

    print()

    print("-" * 75)

    print(
        "Primary model:",
        analysis.primary_model,
    )

    print(
        "Primary prediction:",
        analysis.primary_direction,
    )

    print(

        "Primary confidence:",

        f"{analysis.primary_confidence * 100:.2f}%",

    )

    print(

        "Model agreement:",

        analysis.model_agreement[
            "agreement_type"
        ],

    )

    print(

        "Agreement with primary:",

        f"{analysis.model_agreement['agreement_percent']:.2f}%",

    )

    print(

        "Directional conflict:",

        analysis.model_agreement[
            "directional_conflict"
        ],

    )

    print(

        "Diagnostic only:",

        analysis.validation[
            "diagnostic_only"
        ],

    )

    print(

        "Final trade decision generated:",

        analysis.validation[
            "final_trade_decision_generated"
        ],

    )

    print("=" * 75)


# ============================================================
# 16. SYNTHETIC TEST DATA
# ============================================================

def create_test_history(n=4096):

    rng = np.random.default_rng(42)

    times = pd.date_range(

        "2026-01-01",

        periods=n,

        freq="15min",

        tz="UTC",

    )

    close = 70000 + np.cumsum(

        rng.normal(0, 35, n)

    )

    open_price = np.concatenate([

        [close[0]],

        close[:-1],

    ])

    high = np.maximum(

        open_price,

        close,

    ) + rng.uniform(5, 60, n)

    low = np.minimum(

        open_price,

        close,

    ) - rng.uniform(5, 60, n)

    volume = rng.uniform(

        100,

        5000,

        n,

    )

    history = pd.DataFrame({

        "time": times,

        "open": open_price,

        "high": high,

        "low": low,

        "close": close,

        "volume": volume,

    })

    decision_time = (

        times[-1]

        + pd.Timedelta(minutes=15)

    )

    return history, decision_time


# ============================================================
# 17. COMPLETE ML ENGINE SELF-TEST
# ============================================================

def run_self_test(

    project_root=None,

    trusted_local_models=False,

):

    print("=" * 75)

    print("BTCUSD V3 — ML ENGINE SELF-TEST")

    print("=" * 75)

    engine = MLEngine(

        project_root=project_root,

        trusted_local_models=trusted_local_models,

    )

    print()

    print(
        "Project root:",
        engine.project_root,
    )

    print()

    print("--- MODEL LOADING ---")

    engine.load_models()

    for name in MODEL_ORDER:

        metadata = engine.metadata[
            name
        ]

        print(
            f"[PASS] {name} loaded"
        )

        print(
            "       Path:",
            metadata["path"],
        )

        print(
            "       SHA256:",
            metadata["sha256"],
        )

        print(
            "       Classes:",
            metadata["schema"]["classes"],
        )

        print(
            "       Features:",
            metadata["schema"]["feature_count"],
        )

        print(

            "       Manifest hash verified:",

            metadata["manifest_hash_verified"],

        )

    print()

    print("--- MODEL REGISTRY ---")

    print(

        engine.get_model_report().to_string(
            index=False
        )

    )

    # Synthetic data only.
    # No protected research partitions are loaded.

    history, decision_time = (
        create_test_history()
    )

    bundle = build_all_features(

        history,

        decision_time,

        include_dl_diagnostics=False,

    )

    result = engine.analyze_features(

        bundle,

        diagnostic_only=True,

    )

    repeated_result = engine.analyze_features(

        bundle,

        diagnostic_only=True,

    )

    checks = {}

    checks["All three models loaded"] = (

        len(engine.models) == 3

    )

    for name in MODEL_ORDER:

        metadata = engine.metadata[name]

        prediction = result.predictions[name]

        repeated = repeated_result.predictions[name]

        checks[f"{name} feature schema"] = (

            metadata["schema"]["schema_passed"]

        )

        checks[f"{name} valid prediction"] = (

            prediction.predicted_class

            in VALID_CLASSES

        )

        probability_sum = (

            prediction.probability_buy

            + prediction.probability_sell

            + prediction.probability_no_trade

        )

        checks[f"{name} probability sum"] = (

            np.isclose(

                probability_sum,

                1.0,

                atol=1e-6,

                rtol=0,

            )

        )

        checks[f"{name} deterministic prediction"] = (

            prediction.predicted_class

            == repeated.predicted_class

            and np.allclose(

                [

                    prediction.probability_buy,

                    prediction.probability_sell,

                    prediction.probability_no_trade,

                ],

                [

                    repeated.probability_buy,

                    repeated.probability_sell,

                    repeated.probability_no_trade,

                ],

                atol=1e-12,

                rtol=0,

            )

        )

    checks["Primary prediction preserved"] = (

        result.primary_direction

        == result.predictions[
            PRIMARY_MODEL
        ].predicted_class

    )

    checks["Primary confidence preserved"] = (

        result.primary_confidence

        == result.predictions[
            PRIMARY_MODEL
        ].confidence

    )

    checks["Model agreement calculated"] = (

        result.model_agreement["buy_votes"]

        + result.model_agreement["sell_votes"]

        + result.model_agreement["no_trade_votes"]

        == 3

    )

    checks["Original model file integrity"] = (

        all(engine.verify_integrity().values())

    )

    checks["No additional NO_TRADE filter"] = (

        not result.validation[
            "additional_no_trade_filter"
        ]

    )

    checks["No model direction override"] = (

        not result.validation[
            "direction_override_applied"
        ]

    )

    checks["No final trade decision generated"] = (

        not result.validation[
            "final_trade_decision_generated"
        ]

    )

    # Verify that unverified features cannot
    # enter the production inference path.

    try:

        engine.analyze_features(

            bundle,

            diagnostic_only=False,

        )

        checks[
            "Production inference safety"
        ] = False

    except MLEngineError as exc:

        checks[
            "Production inference safety"
        ] = (

            "parity" in str(exc).lower()

        )

    # Verify rejection of incorrect feature order.

    reversed_features = bundle.frozen25[

        list(reversed(FROZEN25_FEATURES))

    ]

    try:

        predict_single_model(

            "Frozen25",

            engine.models["Frozen25"],

            reversed_features,

            engine.metadata["Frozen25"],

            diagnostic_only=True,

        )

        checks[
            "Invalid feature order rejected"
        ] = False

    except ValueError:

        checks[
            "Invalid feature order rejected"
        ] = True

    except MLEngineError:

        checks[
            "Invalid feature order rejected"
        ] = True

    print()

    print("--- SYNTHETIC PREDICTION TEST ---")

    print_ml_analysis(result)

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

    print("Original ML models loaded: 3")

    print("Original model files modified: NO")

    print("Original strategies modified: NO")

    print("New training performed: NO")

    print("Additional NO_TRADE filters: NO")

    print("Direction override applied: NO")

    print("Protected research partitions loaded: NO")

    print("Numerical feature parity: PENDING")

    print("Production inference authorized: NO")

    print("Automatic trading: NO")

    if not all(checks.values()):

        raise MLEngineError(
            "ML ENGINE SELF-TEST FAILED."
        )

    print()

    print("ML ENGINE SELF-TEST: PASSED")

    print("=" * 75)

    return {

        "engine": engine,

        "analysis": result,

        "checks": checks,

    }


# ============================================================
# 18. DIRECT EXECUTION
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(

        description=(
            "BTCUSD V3 frozen ML engine self-test"
        )

    )

    parser.add_argument(

        "--project-root",

        type=str,

        default=None,

        help="Original Delta_Exchange project directory",

    )

    parser.add_argument(

        "--trust-local-models",

        action="store_true",

        help=(

            "Confirm that the original local "

            "joblib files are trusted"

        ),

    )

    args = parser.parse_args()

    run_self_test(

        project_root=args.project_root,

        trusted_local_models=args.trust_local_models,

    )
