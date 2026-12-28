from cloud_registration import manifest_relative
from pathlib import Path
import hashlib
import json
import joblib
import numpy as np
import pandas as pd


FOLD = 3

BASE_FEATURES = [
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

STRATEGIES = [
    "CONTINUATION",
    "IMPULSE_PULLBACK",
    "ORIGINAL_WICK",
    "PULLBACK",
    "REVERSAL"
]


def verified_load(root, cell, filename):

    root = Path(root).resolve()

    config = (
        root / "BTCUSD_V3_Integration"
        / "06_Configuration"
    )

    manifest = json.loads(
        (config / f"Cell{cell}_Checkpoint_Manifest.json")
        .read_text(encoding="utf-8-sig")
    )

    assert manifest[f"Cell{cell}_Passed"]

    records = [
        r for r in manifest["Artifacts"]
        if manifest_relative(r["Path"]).name == filename
    ]

    assert len(records) == 1, filename

    record = records[0]
    path = (root / manifest_relative(record["Path"])).resolve()

    assert path.is_relative_to(root)

    with path.open("rb") as f:
        digest = hashlib.file_digest(
            f, "sha256"
        ).hexdigest()

    assert digest == record["SHA256"]

    return joblib.load(path)


class FreshEconomicScoring:

    def __init__(self, root):

        self.root = Path(root).resolve()

        self.package = verified_load(
            self.root,
            "17F2",
            "Fold_3_Economic_Estimators.joblib"
        )

        self.feature_names = list(
            self.package["Feature_Names"]
        )

        assert len(self.feature_names) == 56

        assert not self.package[
            "Evaluation_Outcomes_Used"
        ]

        self.net_model = self.package["Net_Model"]
        self.fill_model = self.package["Fill_Model"]

        self.fit_rows = np.asarray(
            self.package["Fit_Indices"],
            dtype=int
        )

        self.eval_rows = np.asarray(
            self.package["Evaluation_Indices"],
            dtype=int
        )

        assert not np.intersect1d(
            self.fit_rows,
            self.eval_rows
        ).size

        ready = verified_load(
            self.root,
            "17B1",
            "V3_TRAIN_Entry_Learning_Inputs.joblib"
        )

        self.market_names = list(
            ready["Feature_Names"]
        )

        assert len(self.market_names) == 38

        situations = ready["Situation_Index"]

        self.fit_maturity = pd.to_datetime(
            situations.iloc[self.fit_rows][
                "Label_Maturity_Time"
            ],
            utc=True
        ).max()

        expected_names = (
            BASE_FEATURES
            + [
                f"Market_{name}"
                for name in self.market_names
            ]
            + [
                f"Strategy_{name}"
                for name in STRATEGIES
            ]
        )

        assert expected_names == self.feature_names

        assert self.net_model.n_features_in_ == 56
        assert self.fill_model.n_features_in_ == 56

        self.historical_parity_verified = False
        self.production_ready = False


    def build_features(
        self,
        candidates,
        market_vectors
    ):

        c = candidates.copy().reset_index(drop=True)

        market = np.asarray(
            market_vectors,
            dtype=np.float32
        )

        if market.shape == (38,):
            market = np.repeat(
                market.reshape(1, 38),
                len(c),
                axis=0
            )

        assert market.shape == (len(c), 38)
        assert np.isfinite(market).all()

        assert c["Original_Direction"].isin(
            ["BUY", "SELL"]
        ).all()

        assert c["Strategy"].isin(
            STRATEGIES
        ).all()

        sign = c["Original_Direction"].map({
            "BUY": 1,
            "SELL": -1
        })

        atr = c["Reference_ATR15"].astype(float)
        price = c["Reference_Price"].astype(float)

        risk = c["Candidate_Risk_Points"].astype(float)
        reward = c["Candidate_Reward_Points"].astype(float)

        original_risk = c["Original_Risk"].astype(float)

        assert atr.gt(0).all()
        assert price.gt(0).all()
        assert risk.gt(0).all()
        assert reward.gt(0).all()
        assert original_risk.gt(0).all()

        assert (
            risk <= original_risk + 1e-6
        ).all()

        base = pd.DataFrame({

            "Direction_Sign": sign,

            "Entry_Offset_Raw_ATR":
                sign * (
                    price - c["Candidate_Entry"]
                ) / atr,

            "Stop_Raw_ATR":
                risk / atr,

            "Target_Raw_ATR":
                reward / atr,

            "Candidate_Risk_R":
                risk / original_risk,

            "Candidate_Gross_RR":
                reward / risk,

            "Cover_Activation_ATR":
                c["Cover_Activation_Points"] / atr,

            "Cover_Lock_ATR":
                c["Cover_Lock_Points"] / atr,

            "Cost_To_ATR":
                price * 0.00138 / atr,

            "ATR_Percent":
                atr / price,

            "Validity":
                c["Original_Validity_Bars"],

            "Cover_Flag":
                c["Cover_Enabled"].astype(int),

            "Original_Control_Flag":
                c["Is_Exact_Original_Control"]
                .astype(int)
        })

        market_frame = pd.DataFrame(
            market,
            columns=[
                f"Market_{name}"
                for name in self.market_names
            ]
        )

        strategy_frame = pd.DataFrame({

            f"Strategy_{strategy}":
                c["Strategy"].eq(strategy)
                .astype(np.float32)

            for strategy in STRATEGIES
        })

        X = pd.concat(
            [base, market_frame, strategy_frame],
            axis=1
        ).astype(np.float32)

        assert list(X.columns) == self.feature_names
        assert X.shape == (len(c), 56)
        assert np.isfinite(X.to_numpy()).all()

        return X


    def score(
        self,
        candidates,
        market_vectors
    ):

        c = candidates.copy().reset_index(drop=True)

        assert len(c) > 0
        assert c["Candidate_ID"].is_unique

        decisions = pd.to_datetime(
            c["Decision_Time"],
            utc=True
        )

        assert decisions.notna().all()

        assert (
            decisions > self.fit_maturity
        ).all(), "Estimator is not causally eligible"

        X = self.build_features(
            c,
            market_vectors
        )

        c["Predicted_Net_Points"] = (
            self.net_model.predict(X)
        )

        c["Predicted_Execution_Probability"] = (
            np.clip(
                self.fill_model.predict(X),
                0,
                1
            )
        )

        assert np.isfinite(
            c["Predicted_Net_Points"]
        ).all()

        assert np.isfinite(
            c["Predicted_Execution_Probability"]
        ).all()

        c["Economic_Estimator_Fold"] = FOLD
        c["Diagnostic_Only"] = True
        c["Production_Ready"] = False

        assert len(c) == len(candidates)

        return c


def historical_test(root):

    root = Path(root).resolve()

    print("=" * 70)
    print("STEP 9G.7D.3 - ECONOMIC SCORING PARITY")
    print("=" * 70)

    engine = FreshEconomicScoring(root)

    ready = verified_load(
        root,
        "17B1",
        "V3_TRAIN_Entry_Learning_Inputs.joblib"
    )

    selected = verified_load(
        root,
        "17F2",
        "V3_TRAIN_Joint_Selected_Setups.joblib"
    )

    reference = selected.loc[
        selected["Fold"].eq(FOLD)
    ].copy().reset_index(drop=True)

    assert len(reference) == 414

    assert reference["Situation_Row"].isin(
        engine.eval_rows
    ).all()

    sequences = np.asarray(
        ready["X_Sequences"],
        dtype=np.float32
    )

    assert sequences.shape == (5269, 64, 38)

    vectors = sequences[
        reference["Situation_Row"].to_numpy(int),
        -1,
        :
    ]

    # Candidate IDs may repeat across different arms.
    # Score each unique candidate once.

    unique_mask = ~reference[
        "Candidate_ID"
    ].duplicated()

    unique_candidates = reference.loc[
        unique_mask
    ].copy()

    predictions = engine.score(
        unique_candidates,
        vectors[unique_mask.to_numpy()]
    )

    predicted = predictions.set_index(
        "Candidate_ID"
    )

    audit = reference[[
        "Arm",
        "Signal_ID",
        "Candidate_ID"
    ]].copy()

    for col in [
        "Predicted_Net_Points",
        "Predicted_Execution_Probability"
    ]:

        expected = reference[col].to_numpy(float)

        actual = predicted.loc[
            reference["Candidate_ID"],
            col
        ].to_numpy(float)

        error = np.abs(actual - expected)

        matched = np.isclose(
            actual,
            expected,
            atol=1e-5,
            rtol=1e-7
        )

        audit[f"{col}_Matched"] = matched

        print("\n", col)
        print("Matched:", matched.sum(), "/", len(matched))
        print("Maximum absolute error:", error.max())

        assert matched.all(), (
            f"Numerical parity failed: {col}"
        )

    engine.historical_parity_verified = True

    print("\n--- ARM-WISE PARITY ---")

    print(
        audit.groupby("Arm").agg(
            Setups=("Signal_ID", "size"),
            Net_Matched=(
                "Predicted_Net_Points_Matched",
                "sum"
            ),
            Fill_Matched=(
                "Predicted_Execution_Probability_Matched",
                "sum"
            )
        ).to_string()
    )

    print("\n" + "=" * 70)
    print("ECONOMIC SCORING PARITY: PASSED")
    print("Frozen estimators: 2/2")
    print("Economic features: 56/56")
    print("Historical selected setups: 414/414")
    print("New training: NO")
    print("Protected artifacts modified: NO")
    print("Candidates rejected: NO")
    print("Additional NO_TRADE filters: NO")
    print("Direction override: NO")
    print("Full statistical ranking verified: NO")
    print("Fresh market scoring verified: NO")
    print("Production ready: NO")
    print("=" * 70)


if __name__ == "__main__":

    historical_test(
        Path(__file__).resolve().parent
    )