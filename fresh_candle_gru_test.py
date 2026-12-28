from pathlib import Path

import numpy as np
import pandas as pd

from original_v3_features_corrected import (
    build_features
)

from fresh_candidate_engine import (
    generate_candidates
)

from fresh_economic_scoring import (
    verified_load
)

from fresh_joint_gru_ranking import FreshJointGRURanking
from fresh_entry_gru import file_hash


ROOT = Path(__file__).resolve().parent

FOLD = 3
SAMPLE_SIZE = 138

ATOL = 1e-5
RTOL = 1e-7


# ============================================================
# 01. VALIDATION HELPERS
# ============================================================

def check_numeric(actual, expected, name):

    np.testing.assert_allclose(
        actual,
        expected,
        atol=ATOL,
        rtol=RTOL,
        err_msg=name
    )


def check_exact(actual, expected, name):

    np.testing.assert_array_equal(
        actual,
        expected,
        err_msg=name
    )


# ============================================================
# 02. RAW CANDLE SCORING ENGINE
# ============================================================

class FreshCandleScoring:

    def __init__(self, root):

        self.root = Path(root).resolve()

        self.ranking = FreshJointGRURanking(
            self.root
        )

        self.production_ready = False


    def analyze(self, history, original_setup):

        row = dict(original_setup)

        decision = pd.Timestamp(
            row["Decision_Time"]
        )

        assert decision.tzinfo is not None

        decision = decision.tz_convert("UTC")

        # ----------------------------------------------------
        # A. Completed historical candles only
        # ----------------------------------------------------

        history = history.copy()

        history["Open_Time"] = pd.to_datetime(
            history["Open_Time"],
            utc=True
        )

        history["Close_Time"] = pd.to_datetime(
            history["Close_Time"],
            utc=True
        )

        history = (
            history.loc[
                history["Close_Time"] <= decision
            ]
            .sort_values("Open_Time")
            .reset_index(drop=True)
        )

        assert len(history) >= 64

        assert (
            history["Close_Time"].iloc[-1]
            == decision
        )

        assert not (
            history["Close_Time"] > decision
        ).any()

        # ----------------------------------------------------
        # B. Independently rebuild market features
        # ----------------------------------------------------

        features = build_features(
            history,
            decision
        )

        sequence = np.asarray(
            features["sequence"],
            dtype=np.float32
        )

        assert sequence.shape == (64, 38)
        assert np.isfinite(sequence).all()

        reference_price = float(
            features["reference_price"]
        )

        reference_atr = float(
            features["reference_atr15"]
        )

        assert reference_price > 0
        assert reference_atr > 0

        # ----------------------------------------------------
        # C. Preserve original strategy opportunity
        # ----------------------------------------------------

        check_numeric(
            reference_price,
            float(row["Market_Close"]),
            "Original market close"
        )

        row["Reference_Price"] = reference_price

        row["Reference_ATR15"] = reference_atr

        row["Market_Close"] = reference_price

        row["Decision_Time"] = decision

        # ----------------------------------------------------
        # D. Generate new candidates from raw candles
        # ----------------------------------------------------

        window = history.tail(64).copy()

        candidates, context, sampling = (
            generate_candidates(
                row,
                window
            )
        )

        assert len(candidates) > 1

        assert candidates["Candidate_ID"].is_unique

        assert (
            candidates[
                "Is_Exact_Original_Control"
            ].sum() == 1
        )

        assert (
            candidates["Original_Direction"]
            == row["Original_Direction"]
        ).all()

        assert (
            candidates["Strategy"]
            == row["Strategy"]
        ).all()

        assert (
            candidates["Candidate_Risk_Points"]
            <= float(row["Original_Risk"]) + 1e-6
        ).all()

        # ----------------------------------------------------
        # E. Economic prediction and statistical ranking
        # ----------------------------------------------------

        market_vectors = np.repeat(
            sequence[-1:, :],
            len(candidates),
            axis=0
        )

        assert market_vectors.shape == (
            len(candidates),
            38
        )

        ranked = self.ranking.rank(
            candidates.assign(Situation_Row=0, Reference_Price=reference_price, Reference_ATR15=reference_atr, Decision_Time=decision),
            sequence[None, ...],
            pd.DataFrame({"Situation_Row": [0], "Reference_Price": [reference_price], "Reference_ATR15": [reference_atr], "Decision_Time": [decision]}),
            features["feature_names"]
        )

        assert len(ranked) == len(candidates)

        selected = self.ranking.select(
            ranked
        )

        assert len(selected) == 1

        assert (
            selected["Signal_ID"].iloc[0]
            == row["Signal_ID"]
        )

        return {
            "Decision_Time": decision,
            "Signal_ID": row["Signal_ID"],
            "Feature_Names": features["feature_names"],
            "Sequence": sequence,
            "Reference_Price": reference_price,
            "Reference_ATR15": reference_atr,
            "History_Rows": len(history),
            "Candidates": candidates,
            "Ranked": ranked,
            "Selected": selected,
            "Market_Context": context,
            "Sampling": sampling,
            "Diagnostic_Only": True,
            "Production_Ready": False,
            "Trade_Authorized": False
        }


# ============================================================
# 03. HISTORICAL INTEGRATION TEST
# ============================================================

def historical_test(root):

    print("=" * 70)
    print("STEP 9G.7E.6 - END-TO-END FRESH CANDLE GRU")
    print("=" * 70)

    root = Path(root).resolve()

    engine = FreshCandleScoring(root)
    paths = [p for m in (engine.ranking.entry, engine.ranking.stop, engine.ranking.cover) for p in (m.model_path, m.scaler_path)]
    hashes = {p: file_hash(p) for p in paths}

    # --------------------------------------------------------
    # Load original verified artifacts
    # --------------------------------------------------------

    market = verified_load(
        root,
        "08",
        "V3_TRAIN_Market_Candles.joblib"
    )

    original = verified_load(
        root,
        "04",
        "V3_TRAIN_Original_Arm_Inputs.joblib"
    )

    ready = verified_load(
        root,
        "17B1",
        "V3_TRAIN_Entry_Learning_Inputs.joblib"
    )

    library = verified_load(
        root,
        "16B",
        "V3_TRAIN_Dynamic_Candidate_Library.joblib"
    )

    saved = verified_load(
        root,
        "17F2",
        "V3_TRAIN_Joint_Selected_Setups.joblib"
    )

    assert len(original) == 637
    assert len(library) == 478375

    sequences = np.asarray(
        ready["X_Sequences"],
        dtype=np.float32
    )

    assert sequences.shape == (5269, 64, 38)

    situations = ready["Situation_Index"].copy()

    situations["Decision_Time"] = pd.to_datetime(
        situations["Decision_Time"],
        utc=True
    )

    market = market.copy()

    market["Open_Time"] = pd.to_datetime(
        market["Open_Time"],
        utc=True
    )

    market["Close_Time"] = pd.to_datetime(
        market["Close_Time"],
        utc=True
    )

    market = (
        market.sort_values("Open_Time")
        .reset_index(drop=True)
    )

    assert not market["Open_Time"].duplicated().any()

    # --------------------------------------------------------
    # Fold 3 reference population
    # --------------------------------------------------------

    reference = saved.loc[
        saved["Fold"].eq(FOLD)
        & saved["Arm"].eq("GRU_ASSISTED_SETUP")
    ].copy()

    reference["Decision_Time"] = pd.to_datetime(
        reference["Decision_Time"],
        utc=True
    )

    reference = (
        reference.sort_values(
            ["Decision_Time", "Signal_ID"]
        )
        .reset_index(drop=True)
    )

    assert len(reference) == 138
    assert reference["Signal_ID"].is_unique

    assert reference["Situation_Row"].isin(
        engine.ranking.stat.economic.eval_rows
    ).all()

    assert not reference["Situation_Row"].isin(
        engine.ranking.stat.economic.fit_rows
    ).any()

    assert 1 <= SAMPLE_SIZE <= len(reference)

    positions = np.linspace(
        0,
        len(reference) - 1,
        SAMPLE_SIZE,
        dtype=int
    )

    assert len(np.unique(positions)) == SAMPLE_SIZE

    sample = reference.iloc[positions].copy()

    original_map = original.set_index(
        "Signal_ID",
        drop=False
    )

    situation_map = situations.set_index(
        "Situation_Row",
        drop=False
    )

    candidate_groups = library.groupby(
        "Signal_ID",
        sort=False
    )

    assert original_map.index.is_unique
    assert situation_map.index.is_unique

    print("\nFold:", FOLD)
    print("Available opportunities:", len(reference))
    print("Sampled opportunities:", len(sample))
    print("Raw candle rows:", len(market))

    results = []

    feature_errors = np.zeros(38)

    total_candidates = 0

    # --------------------------------------------------------
    # 04. Independent reconstruction per opportunity
    # --------------------------------------------------------

    for number, (_, expected) in enumerate(
        sample.iterrows(),
        start=1
    ):

        signal_id = expected["Signal_ID"]

        situation_row = int(
            expected["Situation_Row"]
        )

        original_row = original_map.loc[
            signal_id
        ].to_dict()

        situation = situation_map.loc[
            situation_row
        ]

        decision = pd.Timestamp(
            original_row["Decision_Time"]
        ).tz_convert("UTC")

        assert decision == expected["Decision_Time"]
        assert decision == situation["Decision_Time"]

        # No saved feature vectors or saved candidates
        # are supplied to the scoring engine.

        result = engine.analyze(
            market,
            original_row
        )

        # ----------------------------------------------------
        # A. Market feature parity
        # ----------------------------------------------------

        assert result["Feature_Names"] == list(
            ready["Feature_Names"]
        )

        expected_sequence = sequences[
            situation_row
        ]

        check_numeric(
            result["Sequence"],
            expected_sequence,
            "Market sequence"
        )

        feature_errors = np.maximum(
            feature_errors,
            np.max(
                np.abs(
                    result["Sequence"]
                    - expected_sequence
                ),
                axis=0
            )
        )

        check_numeric(
            result["Reference_Price"],
            situation["Reference_Price"],
            "Reference price"
        )

        check_numeric(
            result["Reference_ATR15"],
            situation["Reference_ATR15"],
            "Reference ATR"
        )

        # ----------------------------------------------------
        # B. Complete candidate generation parity
        # ----------------------------------------------------

        actual_candidates = (
            result["Candidates"]
            .set_index("Candidate_ID")
            .sort_index()
        )

        expected_candidates = (
            candidate_groups.get_group(signal_id)
            .set_index("Candidate_ID")
            .sort_index()
        )

        pd.testing.assert_index_equal(
            actual_candidates.index,
            expected_candidates.index
        )

        candidate_numeric = [
            "Candidate_Entry",
            "Candidate_Stop",
            "Candidate_Target",
            "Candidate_Risk_Points",
            "Candidate_Reward_Points",
            "Candidate_Gross_RR",
            "Cover_Activation_Points",
            "Cover_Lock_Points",
            "Cover_Execution_Cost_Rate"
        ]

        for col in candidate_numeric:

            np.testing.assert_allclose(
                actual_candidates[col],
                expected_candidates[col],
                atol=1e-8,
                rtol=0,
                err_msg=col
            )

        candidate_exact = [
            "Entry_Method",
            "Stop_Method",
            "Target_Method",
            "Cover_Method",
            "Cover_Enabled",
            "Cover_Cost_Adjusted_BE",
            "Is_Exact_Original_Control",
            "Original_Direction",
            "Strategy",
            "Replay_Validity_Bars"
        ]

        for col in candidate_exact:

            check_exact(
                actual_candidates[col],
                expected_candidates[col],
                col
            )

        # ----------------------------------------------------
        # C. Selected setup parity
        # ----------------------------------------------------

        actual = result["Selected"].iloc[0]

        assert (
            actual["Candidate_ID"]
            == expected["Candidate_ID"]
        ), "Selected candidate mismatch"

        selected_numeric = [
            "Predicted_Net_Points",
            "Predicted_Execution_Probability",
            "Original_Predicted_Execution",
            "Target_Before_SL_Probability",
            "Fit_Cover_Mean_ATR",
            "Cover_Probe_Distance",
            "Execution_Preservation_Adjustment",
            "Statistical_Score",
            "GRU_Adjustment_Points",
            "GRU_Assisted_Score",
            "Baseline_Missed",
            "Baseline_MFE_ATR",
            "Baseline_MAE_ATR",
            "Baseline_SL_Before_300",
            "GRU_Missed",
            "GRU_MFE_ATR",
            "GRU_MAE_ATR",
            "GRU_sl_before_move",
            "GRU_Cover_Activated",
            "Baseline_Cover_Activated",
            "Candidate_Entry",
            "Candidate_Stop",
            "Candidate_Target",
            "Candidate_Risk_Points",
            "Candidate_Reward_Points",
            "Cover_Activation_Points",
            "Cover_Lock_Points"
        ]

        for col in selected_numeric:

            np.testing.assert_allclose(float(actual[col]), float(expected[col]), atol=1e-4 if col.startswith(("GRU_", "Baseline_")) else ATOL, rtol=1e-5 if col.startswith(("GRU_", "Baseline_")) else RTOL, err_msg=col)

        selected_exact = [
            "Original_Direction",
            "Strategy",
            "Action_ID",
            "Cover_Enabled",
            "Is_Exact_Original_Control"
        ]

        for col in selected_exact:

            assert actual[col] == expected[col], col

        # ----------------------------------------------------
        # D. Safety and opportunity preservation
        # ----------------------------------------------------

        assert (
            actual["Candidate_Risk_Points"]
            <= original_row["Original_Risk"] + 1e-6
        )

        assert not result["Trade_Authorized"]
        assert not result["Production_Ready"]

        ranked = result["Ranked"]

        assert not ranked[
            "Additional_NO_TRADE_Gate"
        ].any()

        assert not ranked[
            "DL_Direction_Override"
        ].any()

        assert not ranked[
            "Trade_Authorized"
        ].any()

        candidate_count = len(actual_candidates)

        total_candidates += candidate_count

        results.append({
            "Signal_ID": signal_id,
            "Strategy": actual["Strategy"],
            "Direction": actual["Original_Direction"],
            "Candidates": candidate_count,
            "Entry": actual["Candidate_Entry"],
            "Stop": actual["Candidate_Stop"],
            "Target": actual["Candidate_Target"],
            "Cover_Activation":
                actual["Cover_Activation_Points"],
            "Cover_Lock":
                actual["Cover_Lock_Points"],
            "Predicted_Net":
                actual["Predicted_Net_Points"],
            "Predicted_Fill":
                actual["Predicted_Execution_Probability"],
            "Statistical_Score":
                actual["Statistical_Score"],
            "Passed": True
        })

        if number % 10 == 0 or number == SAMPLE_SIZE:
            print(f"Progress: {number}/{SAMPLE_SIZE} | candidates: {total_candidates}", flush=True)

    # ========================================================
    # 05. FINAL AUDIT
    # ========================================================

    audit = pd.DataFrame(results)

    assert len(audit) == SAMPLE_SIZE
    assert audit["Passed"].all()
    assert audit["Signal_ID"].is_unique

    assert (feature_errors <= 1e-6).all()

    assert total_candidates == 105162
    assert all(file_hash(p) == h for p, h in hashes.items())
    print("\n" + "=" * 70)
    print("END-TO-END FRESH CANDLE GRU: PASSED")
    print("=" * 70)
    print(f"Historical opportunities: {len(audit)}/138")
    print("Market feature parity: 38/38")
    print("Maximum feature error:", feature_errors.max())
    print(f"Candidate generation parity: {total_candidates}/105162")
    print(f"Joint GRU selected setup parity: {len(audit)}/138")
    print("Selected numerical fields: 27/27")
    print("Frozen GRU model/scaler hashes: 6/6 unchanged")
    print("Original direction, strategy and risk cap preserved: YES")
    print("Completed candles only: YES")
    print("Saved feature vectors used for scoring: NO")
    print("Saved candidates used for scoring: NO")
    print("Additional NO_TRADE filters: NO")
    print("Direction override: NO")
    print("New training: NO")
    print("Fresh live market scoring verified: NO")
    print("Profitability verified: NO")
    print("Production ready: NO")
    print("=" * 70)
    return audit


if __name__ == "__main__":

    historical_test(ROOT)