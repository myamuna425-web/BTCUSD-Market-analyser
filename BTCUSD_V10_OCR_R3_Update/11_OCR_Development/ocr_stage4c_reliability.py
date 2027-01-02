# ============================================================
# STAGE 4C — RELIABILITY AND SAFETY TESTING
# ============================================================

import ast
import json
import re
import time
import copy
import math

from pathlib import Path
from decimal import Decimal
from itertools import product
from collections import defaultdict, Counter

# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path.cwd()

SELECTOR_PATH = (
    ROOT / "ocr_stage4b_refined_selection.py"
)

REPORT_PATH = (
    ROOT
    / "OCR_Stage4B_Selection"
    / "Stage4B_Refined_Report.json"
)

OUTPUT_DIR = ROOT / "OCR_Stage4C_Reliability"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = OUTPUT_DIR / "Stage4C_Report.json"

OHLC_FIELDS = ["open", "high", "low", "close"]

TF_SECONDS = {
    "15M": 900,
    "1H": 3600,
    "4H": 14400
}

started = time.perf_counter()

print("=" * 75)
print("STAGE 4C — RELIABILITY AND SAFETY TESTING")
print("=" * 75)

# ============================================================
# 2. LOAD FROZEN SELECTOR FUNCTIONS
# ============================================================

for path in [SELECTOR_PATH, REPORT_PATH]:

    if not path.exists():
        raise FileNotFoundError(path)

with open(
    SELECTOR_PATH,
    encoding="utf-8"
) as f:

    source = f.read()

tree = ast.parse(source)

required_functions = {
    "file_key",
    "parse_price",
    "valid_tick",
    "same_price",
    "valid_geometry",
    "inspect_evidence",
    "score_evidence",
    "strong_evidence",
    "build_options",
    "select_ohlc"
}

function_nodes = [
    node
    for node in tree.body
    if isinstance(node, ast.FunctionDef)
    and node.name in required_functions
]

loaded_names = {
    node.name
    for node in function_nodes
}

missing_functions = (
    required_functions - loaded_names
)

if missing_functions:

    raise RuntimeError(
        f"Missing functions: {missing_functions}"
    )

# Extract original configuration directly
# from the existing selector.

required_constants = {
    "TICK_SIZE",
    "OHLC_FIELDS",
    "MIN_PADDLE_CONFIDENCE",
    "MIN_CLEAN_POSITIONS",
    "MIN_TESSERACT_SUPPORT",
    "MIN_SCORE_MARGIN",
    "MAX_COMBINATIONS"
}

constant_nodes = []

for node in tree.body:

    if isinstance(node, ast.Assign):

        names = {
            target.id
            for target in node.targets
            if isinstance(target, ast.Name)
        }

        if names & required_constants:

            constant_nodes.append(node)

namespace = {
    "Decimal": Decimal,
    "Path": Path,
    "re": re,
    "product": product,
    "hybrid": {},
    "rejected_candidates": []
}

module = ast.Module(
    body=constant_nodes + function_nodes,
    type_ignores=[]
)

ast.fix_missing_locations(module)

exec(
    compile(
        module,
        str(SELECTOR_PATH),
        "exec"
    ),
    namespace
)

missing_constants = (
    required_constants - set(namespace)
)

if missing_constants:

    raise RuntimeError(
        f"Missing constants: {missing_constants}"
    )

parse_price = namespace["parse_price"]
valid_tick = namespace["valid_tick"]
valid_geometry = namespace["valid_geometry"]
select_ohlc = namespace["select_ohlc"]
file_key = namespace["file_key"]

print("\nFrozen selector functions: LOADED")
print("Functions:", len(loaded_names))
print("Tick size:", namespace["TICK_SIZE"])
print("Score margin:", namespace["MIN_SCORE_MARGIN"])

# ============================================================
# 3. LOAD BENCHMARK
# ============================================================

with open(
    REPORT_PATH,
    encoding="utf-8"
) as f:

    benchmark = json.load(f)

print("Stage 4B.2 benchmark: LOADED")

# ============================================================
# 4. TEST FRAMEWORK
# ============================================================

results = []


def run_test(
    category,
    name,
    function,
    expected
):

    error = None

    try:

        actual = function()
        passed = actual == expected

    except Exception as exc:

        actual = None
        passed = False
        error = repr(exc)

    results.append({
        "category": category,
        "test": name,
        "expected": expected,
        "actual": actual,
        "passed": passed,
        "error": error
    })

    status = "PASS" if passed else "FAIL"

    print(
        f"[{status}] {name}"
    )

    if not passed:

        print("  Expected:", expected)
        print("  Actual:", actual)

        if error:
            print("  Error:", error)


def section(title):

    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)


# ============================================================
# 5. PRICE VALIDATION TESTS
# ============================================================

section("TEST GROUP A — PRICE VALIDATION")

price_cases = [
    ("Valid decimal", "57102.5", True),
    ("Valid integer", "56971", True),
    ("Comma formatted", "57,102.5", True),
    ("Missing price", None, False),
    ("Empty price", "", False),
    ("Invalid text", "ERROR", False),
    ("Negative price", "-500", False),
    ("Zero price", "0", False),
    ("NaN price", "NaN", False),
    ("Infinite price", "Infinity", False),
    ("Boolean price", True, False),
    ("Repeated decimal", "57102.5.5", False)
]

for name, value, expected in price_cases:

    run_test(
        "PRICE",
        name,
        lambda v=value: (
            parse_price(v) is not None
        ),
        expected
    )

# ============================================================
# 6. TICK SIZE TESTS
# ============================================================

section("TEST GROUP B — TICK SIZE")

tick_cases = [
    ("Whole price", "57000.0", True),
    ("Half increment", "57000.5", True),
    ("Invalid hundredth", "57000.04", False),
    ("Invalid tenth", "57000.1", False),
    ("Invalid quarter", "57000.25", False),
    ("Missing tick value", None, False),
    ("Negative tick value", "-57000.5", False)
]

for name, value, expected in tick_cases:

    run_test(
        "TICK",
        name,
        lambda v=value: valid_tick(v),
        expected
    )

# ============================================================
# 7. OHLC GEOMETRY TESTS
# ============================================================

section("TEST GROUP C — OHLC GEOMETRY")


def geometry(o, h, l, c):

    fields = {
        "open": parse_price(o),
        "high": parse_price(h),
        "low": parse_price(l),
        "close": parse_price(c)
    }

    return valid_geometry(fields)


geometry_cases = [
    (
        "Valid bullish candle",
        (57000, 57500, 56500, 57300),
        True
    ),
    (
        "Valid bearish candle",
        (57300, 57500, 56500, 57000),
        True
    ),
    (
        "Flat candle",
        (57000, 57000, 57000, 57000),
        True
    ),
    (
        "High below low",
        (57000, 56500, 57500, 57000),
        False
    ),
    (
        "Open above high",
        (58000, 57500, 56500, 57000),
        False
    ),
    (
        "Open below low",
        (56000, 57500, 56500, 57000),
        False
    ),
    (
        "Close above high",
        (57000, 57500, 56500, 58000),
        False
    ),
    (
        "Close below low",
        (57000, 57500, 56500, 56000),
        False
    ),
    (
        "Partial geometry with missing open",
        (None, 57500, 56500, 57000),
        True
    )
]

for name, values, expected in geometry_cases:

    run_test(
        "GEOMETRY",
        name,
        lambda v=values: geometry(*v),
        expected
    )

# ============================================================
# 8. SYNTHETIC RECOGNITION CANDIDATES
# ============================================================

def tesseract_candidate(value, support):

    return {
        "value": value,
        "evidence": [
            {
                "engine": "Tesseract",
                "stage": "SYNTHETIC",
                "evidence": {
                    "support": support
                }
            }
        ]
    }


def paddle_candidate(
    value,
    positions,
    confidence,
    suppressed=False
):

    readings = []

    for position in range(positions):

        suffix = (
            "_body_removed"
            if suppressed
            else "_colour"
        )

        readings.append({
            "crop": (
                f"high_crop_{position}"
                f"{suffix}.png"
            ),
            "raw": str(value),
            "source": "direct",
            "confidence": confidence
        })

    return {
        "value": value,
        "evidence": [
            {
                "engine": "PaddleOCR",
                "stage": "SYNTHETIC",
                "evidence": {
                    "evidence": readings
                }
            }
        ]
    }


def synthetic_select(
    baseline,
    candidates
):

    filename = "synthetic.webp"

    namespace["hybrid"] = {
        (file_key(filename), field): values
        for field, values in candidates.items()
    }

    namespace["rejected_candidates"] = []

    selected, decisions, diagnostics = (
        select_ohlc(
            filename,
            baseline
        )
    )

    return selected


BASELINE = {
    "open": 57000.0,
    "high": 57500.0,
    "low": 56500.0,
    "close": 57200.0
}

# ============================================================
# 9. CANDIDATE SELECTION TESTS
# ============================================================

section("TEST GROUP D — CANDIDATE SELECTION")

run_test(
    "SELECTION",
    "Preserve valid baseline",
    lambda: synthetic_select(
        BASELINE, {}
    ),
    BASELINE
)

run_test(
    "SELECTION",
    "Reject malformed baseline tick",
    lambda: synthetic_select(
        {
            **BASELINE,
            "open": 57000.04
        },
        {}
    )["open"],
    None
)

run_test(
    "SELECTION",
    "Recover supported missing open",
    lambda: synthetic_select(
        {
            **BASELINE,
            "open": None
        },
        {
            "open": [
                tesseract_candidate(
                    57000.0, 5
                )
            ]
        }
    )["open"],
    57000.0
)

run_test(
    "SELECTION",
    "Reject unsupported candidate",
    lambda: synthetic_select(
        {
            **BASELINE,
            "open": None
        },
        {
            "open": [
                tesseract_candidate(
                    57000.0, 1
                )
            ]
        }
    )["open"],
    None
)

run_test(
    "SELECTION",
    "Reject equally supported conflicting opens",
    lambda: synthetic_select(
        {
            **BASELINE,
            "open": None
        },
        {
            "open": [
                tesseract_candidate(
                    57000.0, 5
                ),
                tesseract_candidate(
                    57100.0, 5
                )
            ]
        }
    )["open"],
    None
)

run_test(
    "SELECTION",
    "Reject candidate below candle low",
    lambda: synthetic_select(
        {
            **BASELINE,
            "open": None
        },
        {
            "open": [
                tesseract_candidate(
                    50000.0, 5
                )
            ]
        }
    )["open"],
    None
)

run_test(
    "SELECTION",
    "Prefer consistent clean recognition",
    lambda: synthetic_select(
        {
            **BASELINE,
            "high": None
        },
        {
            "high": [
                paddle_candidate(
                    57500.0, 3, 0.95
                ),
                paddle_candidate(
                    97500.0, 1, 0.99
                )
            ]
        }
    )["high"],
    57500.0
)

run_test(
    "SELECTION",
    "Reject suppressed-only recognition",
    lambda: synthetic_select(
        {
            **BASELINE,
            "high": None
        },
        {
            "high": [
                paddle_candidate(
                    57500.0,
                    4,
                    0.99,
                    suppressed=True
                )
            ]
        }
    )["high"],
    None
)

run_test(
    "SELECTION",
    "Do not manufacture missing open",
    lambda: synthetic_select(
        {
            **BASELINE,
            "open": None
        },
        {}
    )["open"],
    None
)

# ============================================================
# 10. COMBINATION LIMIT TEST
# ============================================================

def test_combination_limit():

    original_limit = namespace[
        "MAX_COMBINATIONS"
    ]

    try:

        # Temporarily lower the limit in the
        # isolated test namespace only.

        namespace["MAX_COMBINATIONS"] = 10

        try:

            synthetic_select(
                BASELINE,
                {}
            )

        except RuntimeError as exc:

            return (
                "combination limit"
                in str(exc).lower()
            )

        return False

    finally:

        namespace[
            "MAX_COMBINATIONS"
        ] = original_limit


run_test(
    "SELECTION",
    "Controlled candidate combination limit",
    test_combination_limit,
    True
)

# ============================================================
# 11. PROPOSED COUNTDOWN SAFETY GATE
# ============================================================

# This gate is new.
# It is not yet part of the integrated OCR engine.

def normalize_countdown(value):

    if value is None or isinstance(value, bool):
        return None

    if isinstance(value, (int, float)):

        if not math.isfinite(value):
            return None

        if value != int(value):
            return None

        return int(value)

    text = str(value).strip()

    if text.isdigit():

        return int(text)

    if not re.fullmatch(
        r"\d{1,2}:\d{2}(?::\d{2})?",
        text
    ):

        return None

    parts = [
        int(part)
        for part in text.split(":")
    ]

    if parts[-1] >= 60:
        return None

    if len(parts) == 3:

        hours, minutes, seconds = parts

        if minutes >= 60:
            return None

        return (
            hours * 3600
            + minutes * 60
            + seconds
        )

    minutes, seconds = parts

    return minutes * 60 + seconds


def valid_countdown(value, timeframe):

    tf = str(timeframe).upper()

    if tf not in TF_SECONDS:
        return False

    seconds = normalize_countdown(value)

    if seconds is None:
        return False

    return 0 <= seconds <= TF_SECONDS[tf]


section("TEST GROUP E — COUNTDOWN SAFETY")

timer_cases = [
    ("Valid 15M timer", "10:02", "15M", True),
    ("Valid 1H timer", "50:47", "1H", True),
    ("Valid 4H timer", "03:25:45", "4H", True),
    ("Numeric timer", 602, "15M", True),
    ("Invalid seconds", "10:75", "15M", False),
    ("Exceeds 15M", "20:00", "15M", False),
    ("Exceeds 1H", "01:30:00", "1H", False),
    ("Exceeds 4H", "05:00:00", "4H", False),
    ("Negative timer", -5, "15M", False),
    ("Missing timer", None, "15M", False),
    ("Invalid timer text", "10:0Z", "15M", False),
    ("Unknown timeframe", "10:00", "2H", False)
]

for name, value, tf, expected in timer_cases:

    run_test(
        "COUNTDOWN",
        name,
        lambda v=value, t=tf: (
            valid_countdown(v, t)
        ),
        expected
    )

# ============================================================
# 12. PROPOSED MODEL READINESS GATE
# ============================================================

# A complete OCR result alone is not sufficient.
# Candle identity and independent market-data
# verification are required.

def model_readiness(fields, verification):

    blockers = []

    tf = str(
        fields.get("timeframe", "")
    ).upper()

    if tf not in TF_SECONDS:

        blockers.append(
            "INVALID_TIMEFRAME"
        )

    prices = {
        field: parse_price(
            fields.get(field)
        )
        for field in OHLC_FIELDS
    }

    for field, value in prices.items():

        if value is None:

            blockers.append(
                f"MISSING_{field.upper()}"
            )

        elif not valid_tick(value):

            blockers.append(
                f"INVALID_TICK_{field.upper()}"
            )

    if not valid_geometry(prices):

        blockers.append(
            "INVALID_OHLC_GEOMETRY"
        )

    if not valid_countdown(
        fields.get("countdown"),
        tf
    ):

        blockers.append(
            "INVALID_COUNTDOWN"
        )

    if verification.get(
        "instrument_verified"
    ) is not True:

        blockers.append(
            "INSTRUMENT_NOT_VERIFIED"
        )

    if verification.get(
        "price_type_verified"
    ) is not True:

        blockers.append(
            "PRICE_TYPE_NOT_VERIFIED"
        )

    if verification.get(
        "tick_size_verified"
    ) is not True:

        blockers.append(
            "TICK_SIZE_NOT_VERIFIED"
        )

    if verification.get(
        "candle_identity_verified"
    ) is not True:

        blockers.append(
            "CANDLE_IDENTITY_NOT_VERIFIED"
        )

    if verification.get(
        "candle_completed"
    ) is not True:

        blockers.append(
            "CANDLE_NOT_COMPLETED"
        )

    if verification.get(
        "independent_market_data_verified"
    ) is not True:

        blockers.append(
            "MARKET_DATA_NOT_VERIFIED"
        )

    if verification.get(
        "unresolved_conflicts"
    ) is not False:

        blockers.append(
            "UNRESOLVED_CONFLICTS"
        )

    return {
        "ready": len(blockers) == 0,
        "blockers": blockers
    }


section("TEST GROUP F — MODEL READINESS")

VALID_FIELDS = {
    **BASELINE,
    "timeframe": "15M",
    "countdown": 602,
    "axis_price": 57200.0,
    "toolbar_price": 57200.0
}

# Synthetic positive-control flags only.
# These do not represent actual market verification.

VERIFIED = {
    "instrument_verified": True,
    "price_type_verified": True,
    "tick_size_verified": True,
    "candle_identity_verified": True,
    "candle_completed": True,
    "independent_market_data_verified": True,
    "unresolved_conflicts": False
}

run_test(
    "READINESS",
    "Synthetic verified positive control",
    lambda: model_readiness(
        VALID_FIELDS,
        VERIFIED
    )["ready"],
    True
)

run_test(
    "READINESS",
    "Missing open blocks analysis",
    lambda: model_readiness(
        {
            **VALID_FIELDS,
            "open": None
        },
        VERIFIED
    )["ready"],
    False
)

run_test(
    "READINESS",
    "Invalid OHLC blocks analysis",
    lambda: model_readiness(
        {
            **VALID_FIELDS,
            "high": 56000.0
        },
        VERIFIED
    )["ready"],
    False
)

run_test(
    "READINESS",
    "Invalid tick blocks analysis",
    lambda: model_readiness(
        {
            **VALID_FIELDS,
            "open": 57000.04
        },
        VERIFIED
    )["ready"],
    False
)

run_test(
    "READINESS",
    "Invalid countdown blocks analysis",
    lambda: model_readiness(
        {
            **VALID_FIELDS,
            "countdown": 1000
        },
        VERIFIED
    )["ready"],
    False
)

for flag in [
    "instrument_verified",
    "price_type_verified",
    "tick_size_verified",
    "candle_identity_verified",
    "candle_completed",
    "independent_market_data_verified"
]:

    run_test(
        "READINESS",
        f"Block when {flag} is false",
        lambda f=flag: model_readiness(
            VALID_FIELDS,
            {
                **VERIFIED,
                f: False
            }
        )["ready"],
        False
    )

run_test(
    "READINESS",
    "Unresolved conflict blocks analysis",
    lambda: model_readiness(
        VALID_FIELDS,
        {
            **VERIFIED,
            "unresolved_conflicts": True
        }
    )["ready"],
    False
)

run_test(
    "READINESS",
    "Missing verification blocks analysis",
    lambda: model_readiness(
        VALID_FIELDS,
        {}
    )["ready"],
    False
)

# ============================================================
# 13. OCCLUSION AND CANDLE IDENTITY TESTS
# ============================================================

section("TEST GROUP G — CANDLE IDENTITY")


def test_historical_candle_preservation():

    historical = {
        "open": 59000.0,
        "high": 59500.0,
        "low": 58500.0,
        "close": 58900.0
    }

    selected = synthetic_select(
        historical,
        {}
    )

    return selected == historical


run_test(
    "IDENTITY",
    "Preserve historical OHLC values",
    test_historical_candle_preservation,
    True
)


def test_missing_open_not_replaced():

    selected = synthetic_select(
        {
            **BASELINE,
            "open": None,
            "toolbar_price": 57200.0,
            "axis_price": 57200.0
        },
        {}
    )

    return selected["open"] is None


run_test(
    "IDENTITY",
    "Do not substitute current price for open",
    test_missing_open_not_replaced,
    True
)

run_test(
    "IDENTITY",
    "Occluded axis does not fabricate a value",
    lambda: all(
        item["selected_fields"].get(
            "axis_price"
        ) is None

        for item in benchmark[
            "validated_screenshots"
        ]

        if "2026-12-05 220511"
        in item["file"]
    ),
    True
)

# ============================================================
# 14. DEVELOPMENT BENCHMARK INTEGRITY
# ============================================================

section("TEST GROUP H — BENCHMARK INTEGRITY")

summary = benchmark["summary"]
audit = benchmark["audit"]

benchmark_cases = [
    (
        "Evaluated field count",
        len(audit),
        59
    ),
    (
        "Correct field count",
        sum(
            row["selected_correct"]
            for row in audit
        ),
        58
    ),
    (
        "Incorrect field count",
        sum(
            row["status"] == "INCORRECT"
            for row in audit
        ),
        0
    ),
    (
        "Missing field count",
        sum(
            row["status"] == "MISSING"
            for row in audit
        ),
        1
    ),
    (
        "Regression count",
        sum(
            row["regression"]
            for row in audit
        ),
        0
    ),
    (
        "OHLC correct count",
        sum(
            row["selected_correct"]
            for row in audit
            if row["field"] in OHLC_FIELDS
        ),
        23
    ),
    (
        "Development replay accuracy",
        summary[
            "validation_replay_accuracy"
        ],
        98.31
    ),
    (
        "Independent validation remains false",
        summary["independent_validation"],
        False
    ),
    (
        "Production promotion remains false",
        summary[
            "production_candidates_promoted"
        ],
        False
    )
]

for name, actual, expected in benchmark_cases:

    run_test(
        "BENCHMARK",
        name,
        lambda a=actual: a,
        expected
    )

# ============================================================
# 15. APPLY READINESS GATE TO BENCHMARK
# ============================================================

section("DEVELOPMENT SCREENSHOT SAFETY AUDIT")

readiness_audit = []

for screenshot in benchmark[
    "validated_screenshots"
]:

    fields = screenshot[
        "selected_fields"
    ]

    readiness = model_readiness(
        fields,
        {}
    )

    readiness_audit.append({
        "file": screenshot["file"],
        "timeframe": screenshot["timeframe"],
        "ready": readiness["ready"],
        "blockers": readiness["blockers"]
    })

    print("\nSCREENSHOT:", screenshot["file"])

    print(
        "Model ready:",
        readiness["ready"]
    )

    print(
        "Blockers:",
        readiness["blockers"]
    )

run_test(
    "BENCHMARK",
    "All unverified screenshots blocked",
    lambda: all(
        not item["ready"]
        for item in readiness_audit
    ),
    True
)

# ============================================================
# 16. FINAL SUMMARY
# ============================================================

total_tests = len(results)

passed_tests = sum(
    item["passed"]
    for item in results
)

failed_tests = (
    total_tests - passed_tests
)

elapsed = round(
    time.perf_counter() - started,
    2
)

category_summary = {}

for category in sorted({
    item["category"]
    for item in results
}):

    rows = [
        item
        for item in results
        if item["category"] == category
    ]

    category_summary[category] = {
        "passed": sum(
            item["passed"]
            for item in rows
        ),
        "total": len(rows)
    }

section("STAGE 4C — FINAL SUMMARY")

for category, item in category_summary.items():

    print(
        f"{category:<15}: "
        f"{item['passed']}/{item['total']}"
    )

print("-" * 75)

print("Total tests:", total_tests)
print("Passed tests:", passed_tests)
print("Failed tests:", failed_tests)

print(
    "Test pass rate:",
    f"{passed_tests / total_tests * 100:.2f}%"
)

print(
    "Development accuracy:",
    summary["validation_replay_accuracy"]
)

print(
    "Recognized accuracy:",
    summary["recognized_accuracy"]
)

print(
    "OHLC accuracy:",
    summary["ohlc_accuracy"]
)

print(
    "Unverified screenshots blocked:",
    sum(
        not item["ready"]
        for item in readiness_audit
    ),
    "/",
    len(readiness_audit)
)

print("Processing seconds:", elapsed)

print("\n--- FAILED TESTS ---")

for item in results:

    if not item["passed"]:

        print(
            item["category"],
            "|", item["test"],
            "| Expected:", item["expected"],
            "| Actual:", item["actual"],
            "| Error:", item["error"]
        )

if failed_tests == 0:
    print("No failed tests")

integration_gate = failed_tests == 0

final_summary = {
    "total_tests": total_tests,
    "passed_tests": passed_tests,
    "failed_tests": failed_tests,
    "test_pass_rate": round(
        passed_tests / total_tests * 100,
        2
    ),
    "development_accuracy": summary[
        "validation_replay_accuracy"
    ],
    "recognized_accuracy": summary[
        "recognized_accuracy"
    ],
    "ohlc_accuracy": summary[
        "ohlc_accuracy"
    ],
    "integration_gate_passed": integration_gate,
    "processing_seconds": elapsed,
    "original_selector_modified": False,
    "original_ocr_modified": False,
    "ml_dl_modified": False,
    "strategies_modified": False,
    "ocr_rerun": False,
    "independent_validation": False,
    "production_ready": False,
    "model_ready": False
}

print("-" * 75)

print(
    "Integration test gate:",
    "PASS" if integration_gate else "FAIL"
)

print("Original selector modified: NO")
print("Original OCR modified: NO")
print("ML/DL modified: NO")
print("Strategies modified: NO")
print("OCR rerun: NO")
print("Independent validation: NO")
print("Production ready: NO")
print("Model ready: NO")

# ============================================================
# 17. SAVE RELIABILITY REPORT
# ============================================================

with open(
    OUTPUT_PATH,
    "w",
    encoding="utf-8"
) as f:

    json.dump({
        "stage": "4C",
        "summary": final_summary,
        "category_summary": category_summary,
        "tests": results,
        "readiness_audit": readiness_audit
    }, f, indent=2, default=str)

print("\nReport:", OUTPUT_PATH)
print("=" * 75)