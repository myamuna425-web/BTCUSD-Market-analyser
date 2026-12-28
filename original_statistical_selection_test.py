
# ============================================================
# STEP 9G.6 - COMPLETE HISTORICAL SELECTION PARITY
# ============================================================
# Original source reuse
# Frozen economic estimators only
# No retraining
# No original artifact modification
# No additional NO_TRADE gate
# ============================================================

from pathlib import Path
import ast
import hashlib
import json

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent

V3 = ROOT / "BTCUSD_V3_Integration"

CONFIG = V3 / "06_Configuration"

CHECKS = []

ATOL = 1e-5
RTOL = 1e-7


print("=" * 75)
print("STEP 9G.6 - HISTORICAL SELECTION PARITY")
print("=" * 75)


# ============================================================
# 01. VALIDATION UTILITIES
# ============================================================

def check(name, condition):

    passed = bool(condition)

    CHECKS.append({
        "Check": name,
        "Passed": passed
    })

    print(f"[{'PASS' if passed else 'FAIL'}] {name}")

    if not passed:
        raise AssertionError(name)


def sha256_file(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            h.update(chunk)

    return h.hexdigest()


def verified_path(cell, filename):

    manifest_path = (
        CONFIG
        / f"Cell{cell}_Checkpoint_Manifest.json"
    )

    manifest = json.loads(
        manifest_path.read_text(encoding="utf-8")
    )

    check(
        f"Cell {cell} checkpoint",
        manifest.get(f"Cell{cell}_Passed") is True
    )

    matches = [
        a for a in manifest["Artifacts"]
        if Path(a["Path"]).name == filename
    ]

    check(
        f"Unique artifact: {filename}",
        len(matches) == 1
    )

    artifact = matches[0]

    path = (ROOT / artifact["Path"]).resolve()

    check(
        f"Valid artifact: {filename}",
        path.is_relative_to(ROOT.resolve())
        and path.is_file()
    )

    check(
        f"SHA256: {filename}",
        sha256_file(path).lower()
        == artifact["SHA256"].lower()
    )

    return path


# ============================================================
# 02. LOCATE ORIGINAL SOURCE
# ============================================================

SOURCE_PATH = (
    V3
    / "03_Checkpoints"
    / "Cell17F2_Corrected.py"
)

check(
    "Original Cell 17F.2 source exists",
    SOURCE_PATH.is_file()
)

SOURCE_HASH = sha256_file(SOURCE_PATH)

check("Exact reviewed original source fingerprint", SOURCE_HASH == "ef134e52602ecd330e5163d883c9b6f186c718ebc36ca90133ab6148842d1cf8")

SOURCE = SOURCE_PATH.read_text(
    encoding="utf-8-sig"
)

check(
    "Original source is valid Python",
    isinstance(ast.parse(SOURCE), ast.Module)
)

print("Original source:", SOURCE_PATH)
print("Source SHA256:", SOURCE_HASH)


# ============================================================
# 03. VERIFY ORIGINAL FROZEN ESTIMATORS
# ============================================================

PACKAGES = {}

PROTECTED_HASHES = {
    SOURCE_PATH: SOURCE_HASH
}

for fold in [1, 2, 3]:

    path = verified_path(
        "17F2",
        f"Fold_{fold}_Economic_Estimators.joblib"
    )

    PROTECTED_HASHES[path] = sha256_file(path)

    package = joblib.load(path)

    check(
        f"Fold {fold}: estimator package schema",
        {
            "Net_Model",
            "Fill_Model",
            "Feature_Names",
            "Fit_Indices",
            "Evaluation_Indices"
        }.issubset(package)
    )

    check(
        f"Fold {fold}: original feature width",
        len(package["Feature_Names"]) == 56
    )

    check(
        f"Fold {fold}: no evaluation outcome used",
        package["Evaluation_Outcomes_Used"] is False
    )

    PACKAGES[fold] = package


REFERENCE_PATH = verified_path(
    "17F2",
    "V3_TRAIN_Joint_Selected_Setups.joblib"
)

PROTECTED_HASHES[REFERENCE_PATH] = (
    sha256_file(REFERENCE_PATH)
)

REFERENCE = joblib.load(REFERENCE_PATH)

check(
    "Original reference contains 969 setups",
    len(REFERENCE) == 969
)


# ============================================================
# 04. FROZEN ESTIMATOR LOADER
# ============================================================

LOADED_FOLDS = []


def load_frozen_estimators(
    fold_id,
    feature_names,
    fit_rows,
    evaluation_rows
):

    package = PACKAGES[int(fold_id)]

    check(
        f"Fold {fold_id}: exact feature order",
        list(feature_names)
        == list(package["Feature_Names"])
    )

    check(
        f"Fold {fold_id}: exact fit indices",
        np.array_equal(
            np.asarray(fit_rows, dtype=int),
            np.asarray(
                package["Fit_Indices"],
                dtype=int
            )
        )
    )

    check(
        f"Fold {fold_id}: exact evaluation indices",
        np.array_equal(
            np.asarray(evaluation_rows, dtype=int),
            np.asarray(
                package["Evaluation_Indices"],
                dtype=int
            )
        )
    )

    LOADED_FOLDS.append(int(fold_id))

    return (
        package["Net_Model"],
        package["Fill_Model"]
    )


# ============================================================
# 05. PREPARE READ-ONLY ORIGINAL SOURCE
# ============================================================

# Stop before the original consolidation and saving stages.
# All candidate generation alignment, benchmark construction,
# scoring and selection within the fold loop are retained.

END_MARKER = "FINAL_17F2 = pd.concat("

check(
    "Unique original consolidation marker",
    SOURCE.count(END_MARKER) == 1
)

REPLAY_SOURCE = SOURCE.split(
    END_MARKER,
    1
)[0]


# Replace the complete original estimator fitting block.
# Preserve the original evaluation code following it.

TRAIN_START = "    NET_MODEL = ExtraTreesRegressor("

TRAIN_END = "    E = add_probe_keys_17F2("

check(
    "Unique original estimator training block",
    REPLAY_SOURCE.count(TRAIN_START) == 1
    and REPLAY_SOURCE.count(TRAIN_END) == 1
)

start = REPLAY_SOURCE.index(TRAIN_START)

end = REPLAY_SOURCE.index(TRAIN_END)

check(
    "Valid original training block boundaries",
    end > start
)

FROZEN_BLOCK = """
    NET_MODEL, FILL_MODEL = load_frozen_estimators(
        FOLD_ID,
        list(X_17F2.columns),
        FIT_ROWS,
        EVAL_ROWS
    )

"""

REPLAY_SOURCE = (

    REPLAY_SOURCE[:start]

    + FROZEN_BLOCK

    + REPLAY_SOURCE[end:]
)


# ============================================================
# 06. REMOVE ALL ORIGINAL FILE-WRITING OPERATIONS
# ============================================================

class ReadOnlyTransformer(ast.NodeTransformer):

    def __init__(self):

        self.removed_mkdir = 0
        self.removed_save_calls = 0
        self.replaced_save_functions = 0

    def visit_FunctionDef(self, node):

        if node.name == "save_17F2":

            self.replaced_save_functions += 1

            node.body = [
                ast.Return(
                    value=ast.Constant(value=None)
                )
            ]

            return node

        return self.generic_visit(node)

    def visit_Expr(self, node):

        call = node.value

        if isinstance(call, ast.Call):

            func = call.func

            if (

                isinstance(func, ast.Attribute)

                and func.attr == "mkdir"

                and isinstance(func.value, ast.Name)

                and func.value.id == "RUN_17F2"
            ):

                self.removed_mkdir += 1

                return ast.copy_location(
                    ast.Pass(),
                    node
                )

            if (

                isinstance(func, ast.Name)

                and func.id == "save_17F2"
            ):

                self.removed_save_calls += 1

                return ast.copy_location(
                    ast.Pass(),
                    node
                )

        return self.generic_visit(node)


transformer = ReadOnlyTransformer()

TREE = transformer.visit(
    ast.parse(REPLAY_SOURCE)
)

TREE = ast.fix_missing_locations(TREE)

check(
    "Original output directory creation removed",
    transformer.removed_mkdir == 1
)

check(
    "Original save function disabled",
    transformer.replaced_save_functions == 1
)

check(
    "Original fold save call removed",
    transformer.removed_save_calls == 1
)


# Final static safety checks before execution.

FORBIDDEN_METHODS = {

    "fit",
    "partial_fit",
    "fit_transform",
    "dump",
    "to_csv",
    "to_pickle",
    "to_parquet",
    "write_text",
    "write_bytes",
    "mkdir",
    "unlink",
    "rename",
    "replace",
    "rmdir",
    "remove",
    "save",
    "save_weights"
}

FORBIDDEN_FUNCTIONS = {

    "ExtraTreesRegressor",
    "exec",
    "eval",
    "save_17F2"
}

for node in ast.walk(TREE):

    if not isinstance(node, ast.Call):
        continue

    func = node.func

    if isinstance(func, ast.Attribute):

        check_required = (
            func.attr in FORBIDDEN_METHODS
        )

        if check_required and func.attr == "rename":
            # Only the four reviewed DataFrame column renames.
            check_required = not (not node.args and len(node.keywords) == 1 and node.keywords[0].arg == "columns" and isinstance(node.keywords[0].value, ast.Dict))

        if check_required:

            raise RuntimeError(
                "Unexpected operation remains: "
                + func.attr
            )

    elif isinstance(func, ast.Name):

        if func.id in FORBIDDEN_FUNCTIONS:

            raise RuntimeError(
                "Unexpected function remains: "
                + func.id
            )

        if func.id == "open":

            mode = None

            if len(node.args) >= 2:

                arg = node.args[1]

                if isinstance(arg, ast.Constant):
                    mode = arg.value

            if mode not in {"r", "rb"}:

                raise RuntimeError(
                    "Unexpected file-open mode"
                )


check(
    "No recognized training or writing calls remain",
    True
)

CODE = compile(
    TREE,
    str(SOURCE_PATH),
    "exec"
)


# ============================================================
# 07. EXECUTE ORIGINAL HISTORICAL SELECTION
# ============================================================

# The original script is trusted local research source.
# This is source reuse, not a security sandbox.

NAMESPACE = {

    "__name__": "__main__",

    "__file__": str(SOURCE_PATH),

    "load_frozen_estimators":
        load_frozen_estimators
}

print("\n--- STARTING READ-ONLY RECONSTRUCTION ---")

exec(CODE, NAMESPACE)

check(
    "All three frozen estimator packages used",
    sorted(LOADED_FOLDS) == [1, 2, 3]
)

RECONSTRUCTED = pd.concat(

    NAMESPACE["SELECTED_17F2"],

    ignore_index=True
)

print(
    "\nComplete original candidate population:",
    len(NAMESPACE["C_17F2"])
)

print(
    "Reconstructed selected setups:",
    len(RECONSTRUCTED)
)


# ============================================================
# 08. COMPARE ORIGINAL CANDIDATE SELECTION
# ============================================================

KEYS = ["Fold", "Arm", "Signal_ID"]

check(
    "Unique reconstructed setup identities",
    not RECONSTRUCTED.duplicated(KEYS).any()
)

check(
    "Unique original setup identities",
    not REFERENCE.duplicated(KEYS).any()
)

check(
    "Identical total setup count",
    len(RECONSTRUCTED) == len(REFERENCE)
)

COMPARISON = REFERENCE.merge(

    RECONSTRUCTED,

    on=KEYS,

    how="outer",

    suffixes=("_Original", "_Reconstructed"),

    indicator=True,

    validate="one_to_one"
)

check(
    "Identical historical opportunity identities",
    COMPARISON["_merge"].eq("both").all()
)

COMPARISON["Candidate_Match"] = (

    COMPARISON["Candidate_ID_Original"]

    .eq(
        COMPARISON["Candidate_ID_Reconstructed"]
    )
)

SUMMARY = (

    COMPARISON.groupby(
        ["Fold", "Arm"]
    )["Candidate_Match"]

    .agg(["size", "sum"])

    .reset_index()

    .rename(columns={
        "size": "Original_Setups",
        "sum": "Matching_Setups"
    })
)

SUMMARY["Match_Pct"] = (

    100

    * SUMMARY["Matching_Setups"]

    / SUMMARY["Original_Setups"]
)

print("\n--- CANDIDATE SELECTION COMPARISON ---")

print(
    SUMMARY.to_string(index=False)
)

MISMATCHES = COMPARISON.loc[
    ~COMPARISON["Candidate_Match"]
]

if not MISMATCHES.empty:

    print("\n--- FIRST 20 SELECTION MISMATCHES ---")

    print(

        MISMATCHES[

            KEYS + [

                "Candidate_ID_Original",

                "Candidate_ID_Reconstructed"
            ]

        ].head(20).to_string(index=False)
    )

check(
    "All original candidate IDs reproduced",
    COMPARISON["Candidate_Match"].all()
)


# ============================================================
# 09. NUMERICAL AND BENCHMARK PARITY
# ============================================================

NUMERIC_COLUMNS = [

    "Candidate_Entry",
    "Candidate_Risk_Points",
    "Candidate_Reward_Points",
    "Cover_Activation_Points",
    "Cover_Lock_Points",
    "Predicted_Net_Points",
    "Predicted_Execution_Probability",
    "Original_Predicted_Execution",
    "Baseline_SL_Before_300",
    "Target_Before_SL_Probability",
    "Fit_Cover_Mean_ATR",
    "Cover_Probe_Distance",
    "Execution_Preservation_Adjustment",
    "Statistical_Score",
    "GRU_Adjustment_Points",
    "GRU_Assisted_Score"
]

NUMERIC_RESULTS = []

for column in NUMERIC_COLUMNS:

    original = COMPARISON[
        f"{column}_Original"
    ].to_numpy(float)

    reconstructed = COMPARISON[
        f"{column}_Reconstructed"
    ].to_numpy(float)

    check(
        f"{column}: finite values",
        np.isfinite(original).all()
        and np.isfinite(reconstructed).all()
    )

    max_error = float(

        np.max(
            np.abs(original - reconstructed)
        )
    )

    check(
        f"{column}: numerical parity",
        np.allclose(
            original,
            reconstructed,
            atol=ATOL,
            rtol=RTOL
        )
    )

    NUMERIC_RESULTS.append({

        "Component": column,

        "Maximum_Error": max_error
    })

for column in [

    "Original_Direction",

    "Strategy",

    "Cover_Enabled",

    "Action_ID",

    "Is_Exact_Original_Control"
]:

    check(

        f"{column}: exact parity",

        COMPARISON[
            f"{column}_Original"
        ].eq(

            COMPARISON[
                f"{column}_Reconstructed"
            ]

        ).all()
    )


# ============================================================
# 10. ORIGINAL POLICY PRESERVATION
# ============================================================

POPULATIONS = {

    arm: set(group["Signal_ID"])

    for arm, group
    in RECONSTRUCTED.groupby("Arm")
}

check(
    "All original opportunities preserved",
    POPULATIONS["ORIGINAL_CONTROL"]
    == POPULATIONS["STATISTICAL_SETUP"]
    == POPULATIONS["GRU_ASSISTED_SETUP"]
)

check(
    "323 opportunities per research arm",
    all(
        len(population) == 323
        for population in POPULATIONS.values()
    )
)

check(
    "Original risk cap preserved",
    (
        RECONSTRUCTED["Candidate_Risk_Points"]

        <= RECONSTRUCTED["Original_Risk"] + 1e-6
    ).all()
)

check(
    "No additional NO_TRADE gate",
    not RECONSTRUCTED[
        "Additional_NO_TRADE_Gate"
    ].any()
)

check(
    "No DL direction override",
    not RECONSTRUCTED[
        "DL_Direction_Override"
    ].any()
)

check(
    "No evaluation outcomes used for selection",
    not RECONSTRUCTED[
        "Evaluation_Outcome_Used"
    ].any()
)

check(
    "No production trade authorized",
    not RECONSTRUCTED[
        "Trade_Authorized"
    ].any()
)


# ============================================================
# 11. VERIFY PROTECTED FILES REMAIN UNCHANGED
# ============================================================

for path, original_hash in PROTECTED_HASHES.items():

    check(

        f"Unchanged: {path.name}",

        sha256_file(path) == original_hash
    )


# ============================================================
# 12. FINAL REPORT
# ============================================================

print("\n--- NUMERICAL PARITY SUMMARY ---")

print(

    pd.DataFrame(NUMERIC_RESULTS)

    .to_string(index=False)
)

print("\n" + "=" * 75)
print("HISTORICAL SELECTION PARITY - FINAL RESULT")
print("=" * 75)

print(

    "Validation checks:",

    f"{sum(x['Passed'] for x in CHECKS)}"

    f"/{len(CHECKS)}"
)

print("Frozen economic estimators used: 6")

print(

    "Original candidate population:",

    len(NAMESPACE["C_17F2"])
)

print("Original selected setups:", len(REFERENCE))

print(
    "Reconstructed selected setups:",
    len(RECONSTRUCTED)
)

print(

    "Matching candidate IDs:",

    int(COMPARISON["Candidate_Match"].sum()),

    "/", len(COMPARISON)
)

print("Selection parity: PASSED")
print("Historical benchmark parity: PASSED")
print("Original opportunity population preserved: YES")
print("Additional NO_TRADE gate: NO")
print("Direction override: NO")
print("Original models modified: NO")
print("Retraining performed: NO")
print("Protected artifacts modified: NO")

print("Fresh market candidate generation verified: NO")
print("Combined profitability verified: NO")
print("Production ready: NO")

print("=" * 75)
print("STEP 9G.6 - COMPLETED")
print("=" * 75)

