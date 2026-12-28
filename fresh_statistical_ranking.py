from pathlib import Path

import numpy as np
import pandas as pd

from fresh_economic_scoring import (
    FreshEconomicScoring,
    verified_load
)


FOLD = 3

GROUP_KEYS = [
    "Direction_Sign",
    "Entry_Offset_ATR",
    "Validity_Bars"
]

ENTRY_OFFSETS = np.array(
    [0, 0.25, 0.5, 0.75, 1, 1.5, 2],
    dtype=float
)

VALIDITY_OPTIONS = np.array(
    [1, 2, 4],
    dtype=float
)


def nearest(values, grid):

    values = np.asarray(values, dtype=float)

    return grid[
        np.abs(
            values[:, None] - grid[None, :]
        ).argmin(axis=1)
    ]


class FreshStatisticalRanking:

    def __init__(self, root):

        self.root = Path(root).resolve()

        self.economic = FreshEconomicScoring(
            self.root
        )

        target_ready = verified_load(
            self.root,
            "17D1",
            "V3_TRAIN_Target_Learning_Inputs.joblib"
        )

        target_base = verified_load(
            self.root,
            "17D1",
            "Fit_Only_Target_Benchmark_Tables.joblib"
        )

        cover_ready = verified_load(
            self.root,
            "17E1",
            "V3_TRAIN_Cover_Learning_Inputs.joblib"
        )

        cover_labels = verified_load(
            self.root,
            "17E1",
            "V3_TRAIN_Cover_Behaviour_Labels.joblib"
        )

        self.stop_offsets = np.asarray(
            target_ready["Stop_Offsets_ATR"],
            dtype=float
        )

        self.target_offsets = np.asarray(
            target_ready["Target_Offsets_ATR"],
            dtype=float
        )

        self.target_groups = (
            target_ready["Entry_Group_Registry"]
            .copy()
        )

        self.cover_groups = (
            cover_ready["Entry_Group_Registry"]
            .copy()
        )

        self.actions = (
            cover_ready["Action_Registry"]
            .sort_values("Action_ID")
            .reset_index(drop=True)
        )

        self.target_table = np.asarray(
            target_base["Fold_Tables"][FOLD][
                "TARGET_BEFORE_SL"
            ],
            dtype=float
        )

        assert self.target_table.shape == (
            42,
            len(self.target_offsets),
            len(self.stop_offsets)
        )

        assert np.isfinite(
            self.target_table
        ).all()

        assert (
            (self.target_table >= 0)
            & (self.target_table <= 1)
        ).all()

        assert np.array_equal(
            self.actions["Action_ID"].to_numpy(),
            np.arange(len(self.actions))
        )

        assert len(self.actions) == 21

        for registry in [
            self.target_groups,
            self.cover_groups
        ]:

            assert len(registry) == 42

            assert not registry.duplicated(
                GROUP_KEYS
            ).any()

            assert set(
                registry["Group_ID"]
            ) == set(range(42))

        fold_contract = next(
            f for f in cover_ready["Folds"]
            if int(f["Fold"]) == FOLD
        )

        assert np.array_equal(
            self.economic.fit_rows,
            fold_contract["Fit_Indices"]
        )

        assert np.array_equal(
            self.economic.eval_rows,
            fold_contract["Evaluation_Indices"]
        )

        assert not np.intersect1d(
            self.economic.fit_rows,
            fold_contract["Early_Stop_Indices"]
        ).size

        obs = cover_labels[
            "Observed_Entry_Registry"
        ]

        delta = np.asarray(
            cover_labels["Labels"][
                "Net_Improvement_ATR"
            ],
            dtype=np.float32
        )

        assert delta.shape == (
            len(obs),
            len(self.actions)
        )

        fit_mask = obs["Situation_Row"].isin(
            self.economic.fit_rows
        ).to_numpy()

        assert not obs.loc[
            fit_mask, "Situation_Row"
        ].isin(
            self.economic.eval_rows
        ).any()

        self.cover_means = np.zeros(
            (42, len(self.actions)),
            dtype=np.float32
        )

        for g in range(42):

            mask = (
                fit_mask
                & obs["Group_ID"].eq(g).to_numpy()
            )

            assert mask.any()

            self.cover_means[g] = (
                delta[mask].mean(axis=0)
            )

        assert np.isfinite(
            self.cover_means
        ).all()

        self.historical_parity_verified = False
        self.production_ready = False


    # ========================================================
    # 01. ORIGINAL PROBE MAPPING
    # ========================================================

    def add_probe_keys(self, frame):

        E = frame.copy()

        E["Entry_Offset_ATR"] = nearest(
            E["Entry_Offset_Raw_ATR"],
            ENTRY_OFFSETS
        )

        E["Stop_Distance_ATR"] = nearest(
            E["Stop_Raw_ATR"],
            self.stop_offsets
        )

        E["Target_Probe_ATR"] = nearest(
            E["Target_Raw_ATR"],
            self.target_offsets
        )

        E["Validity_Bars"] = nearest(
            E["Validity"],
            VALIDITY_OPTIONS
        ).astype(int)

        E["Entry_Probe_Supported"] = (
            E["Entry_Offset_Raw_ATR"].between(0, 2)
            & E["Validity"].isin([1, 2, 4])
        )

        E["Stop_Probe_Supported"] = (
            E["Stop_Raw_ATR"].between(
                self.stop_offsets.min(),
                self.stop_offsets.max()
            )
        )

        E["Target_Probe_Supported"] = (
            E["Target_Raw_ATR"].between(
                self.target_offsets.min(),
                self.target_offsets.max()
            )
        )

        return E


    # ========================================================
    # 02. TARGET BENCHMARK
    # ========================================================

    def add_target_support(self, E):

        groups = self.target_groups.rename(
            columns={
                "Group_ID": "Target_Group_ID"
            }
        )

        E = E.merge(
            groups,
            on=GROUP_KEYS,
            how="left",
            validate="many_to_one"
        )

        assert E["Target_Group_ID"].notna().all()

        target_pos = np.searchsorted(
            self.target_offsets,
            E["Target_Probe_ATR"].to_numpy()
        )

        stop_pos = np.searchsorted(
            self.stop_offsets,
            E["Stop_Distance_ATR"].to_numpy()
        )

        E["Target_Before_SL_Probability"] = (
            self.target_table[
                E["Target_Group_ID"].to_numpy(int),
                target_pos,
                stop_pos
            ]
        )

        return E


    # ========================================================
    # 03. ORIGINAL DYNAMIC COVER MAPPING
    # ========================================================

    def add_cover_support(self, E):

        groups = self.cover_groups.rename(
            columns={
                "Group_ID": "Cover_Group_ID"
            }
        )

        E = E.merge(
            groups,
            on=GROUP_KEYS,
            how="left",
            validate="many_to_one"
        )

        assert E["Cover_Group_ID"].notna().all()

        n = len(E)

        best_distance = np.full(n, np.inf)

        best_action = np.full(
            n, -1, dtype=int
        )

        lock_fraction = np.divide(
            E["Cover_Lock_Points"].to_numpy(float),
            E["Cover_Activation_Points"].to_numpy(float),
            out=np.zeros(n),
            where=(
                E["Cover_Activation_Points"]
                .to_numpy(float) > 0
            )
        )

        for action in self.actions.itertuples(
            index=False
        ):

            mode = str(action.Activation_Mode)

            if mode == "NONE":

                activation = np.zeros(n)

            elif mode == "ATR":

                activation = np.full(
                    n,
                    float(action.Activation_Value)
                )

            elif mode == "REWARD":

                activation = (
                    E["Target_Raw_ATR"].to_numpy()
                    * float(action.Activation_Value)
                )

            elif mode == "POINTS":

                activation = (
                    float(action.Activation_Value)
                    / E["Reference_ATR15"].to_numpy()
                )

            else:

                raise ValueError(
                    f"Unknown cover mode: {mode}"
                )

            same_cover_type = (
                E["Cover_Enabled"].to_numpy(bool)
                == (mode != "NONE")
            )

            distance = (

                np.abs(
                    np.log(
                        E["Stop_Raw_ATR"].to_numpy()
                        / float(action.Stop_ATR)
                    )
                )

                + np.abs(
                    np.log(
                        E["Target_Raw_ATR"].to_numpy()
                        / float(action.Target_ATR)
                    )
                )

                + np.abs(
                    E["Cover_Activation_ATR"].to_numpy()
                    - activation
                )

                + np.abs(
                    lock_fraction
                    - float(action.Lock_Fraction)
                )
            )

            distance = np.where(
                same_cover_type,
                distance,
                np.inf
            )

            update = distance < best_distance

            best_distance[update] = (
                distance[update]
            )

            best_action[update] = int(
                action.Action_ID
            )

        assert (best_action >= 0).all()
        assert np.isfinite(best_distance).all()

        E["Action_ID"] = best_action

        E["Cover_Probe_Distance"] = (
            best_distance
        )

        E["Fit_Cover_Mean_ATR"] = (
            self.cover_means[
                E["Cover_Group_ID"].to_numpy(int),
                best_action
            ]
        )

        return E


    # ========================================================
    # 04. COMPLETE STATISTICAL SCORE
    # ========================================================

    def rank(self, candidates, market_vectors):

        candidates = (
            candidates.copy()
            .reset_index(drop=True)
        )

        assert len(candidates) > 0
        assert candidates["Candidate_ID"].is_unique

        E = self.economic.score(
            candidates,
            market_vectors
        )

        # Preserve full-precision geometry for probe mapping.
        # Float32 conversion is only for estimator inputs.

        sign = E["Original_Direction"].map({
            "BUY": 1,
            "SELL": -1
        })

        atr = E["Reference_ATR15"].astype(float)

        E["Direction_Sign"] = sign

        E["Entry_Offset_Raw_ATR"] = (
            sign * (
                E["Reference_Price"]
                - E["Candidate_Entry"]
            ) / atr
        )

        E["Stop_Raw_ATR"] = (
            E["Candidate_Risk_Points"] / atr
        )

        E["Target_Raw_ATR"] = (
            E["Candidate_Reward_Points"] / atr
        )

        E["Cover_Activation_ATR"] = (
            E["Cover_Activation_Points"] / atr
        )

        E["Validity"] = E[
            "Original_Validity_Bars"
        ]

        E = self.add_probe_keys(E)
        E = self.add_target_support(E)
        E = self.add_cover_support(E)

        controls = E.loc[
            E["Is_Exact_Original_Control"],
            [
                "Signal_ID",
                "Predicted_Execution_Probability"
            ]
        ].rename(
            columns={
                "Predicted_Execution_Probability":
                    "Original_Predicted_Execution"
            }
        )

        assert controls["Signal_ID"].is_unique

        assert set(controls["Signal_ID"]) == set(
            E["Signal_ID"]
        )

        E = E.merge(
            controls,
            on="Signal_ID",
            how="left",
            validate="many_to_one"
        )

        atr = E["Reference_ATR15"].to_numpy(float)

        risk = E["Candidate_Risk_Points"].to_numpy(float)

        reward = E["Candidate_Reward_Points"].to_numpy(float)

        fill = E[
            "Predicted_Execution_Probability"
        ].to_numpy(float)

        execution_loss = np.maximum(
            E["Original_Predicted_Execution"]
            .to_numpy(float) - fill,
            0
        )

        target_support = (
            E["Target_Before_SL_Probability"]
            .to_numpy(float)
            * reward
        )

        target_support *= (
            E["Entry_Probe_Supported"]
            & E["Stop_Probe_Supported"]
            & E["Target_Probe_Supported"]
        ).to_numpy(float)

        cover_support = (
            E["Fit_Cover_Mean_ATR"].to_numpy(float)
            * atr
            * np.exp(
                -E["Cover_Probe_Distance"].to_numpy()
            )
        )

        E["Execution_Preservation_Adjustment"] = (
            0.50 * risk * execution_loss
        )

        E["Statistical_Score"] = (
            E["Predicted_Net_Points"]
            - E["Execution_Preservation_Adjustment"]
            + 0.05 * fill * target_support
            + 0.10 * fill * cover_support
        )

        assert np.isfinite(
            E["Statistical_Score"]
        ).all()

        assert len(E) == len(candidates)

        E["Diagnostic_Only"] = True
        E["Production_Ready"] = False
        E["Trade_Authorized"] = False

        return E


    # ========================================================
    # 05. ORIGINAL CANDIDATE SELECTION
    # ========================================================

    def select(self, ranked):

        selected = (
            ranked.sort_values(
                [
                    "Signal_ID",
                    "Statistical_Score",
                    "Predicted_Execution_Probability",
                    "Is_Exact_Original_Control",
                    "Candidate_ID"
                ],
                ascending=[
                    True,
                    False,
                    False,
                    False,
                    True
                ]
            )
            .drop_duplicates(
                "Signal_ID",
                keep="first"
            )
            .copy()
        )

        selected["Arm"] = "STATISTICAL_SETUP"

        assert set(selected["Signal_ID"]) == set(
            ranked["Signal_ID"]
        )

        assert (
            selected["Candidate_Risk_Points"]
            <= selected["Original_Risk"] + 1e-6
        ).all()

        return selected


# ============================================================
# 06. COMPLETE HISTORICAL CANDIDATE PARITY TEST
# ============================================================

def historical_test(root):

    root = Path(root).resolve()

    print("=" * 70)
    print("STEP 9G.7D.4 - JOINT STATISTICAL RANKING")
    print("=" * 70)

    engine = FreshStatisticalRanking(root)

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

    reference = saved.loc[
        saved["Fold"].eq(FOLD)
        & saved["Arm"].eq("STATISTICAL_SETUP")
    ].copy()

    assert len(reference) == 138

    assert reference["Signal_ID"].is_unique

    assert isinstance(library, pd.DataFrame)
    assert len(library) == 478375

    situations = ready[
        "Situation_Index"
    ].copy()

    situations["Decision_Time"] = pd.to_datetime(
        situations["Decision_Time"],
        utc=True
    )

    sequences = np.asarray(
        ready["X_Sequences"],
        dtype=np.float32
    )

    assert sequences.shape == (5269, 64, 38)

    candidates = library.loc[
        library["Signal_ID"].isin(
            reference["Signal_ID"]
        )
    ].copy()

    candidates["Decision_Time"] = pd.to_datetime(
        candidates["Decision_Time"],
        utc=True
    )

    # Recover the original situation alignment.

    alignment_columns = [
        "Situation_Row",
        "Reference_Price",
        "Reference_ATR15"
    ]

    candidates = candidates.drop(
        columns=alignment_columns,
        errors="ignore"
    )

    candidates = candidates.merge(
        situations[
            ["Decision_Time"] + alignment_columns
        ],
        on="Decision_Time",
        how="left",
        validate="many_to_one"
    )

    assert candidates[
        alignment_columns
    ].notna().all().all()

    assert candidates["Situation_Row"].isin(
        engine.economic.eval_rows
    ).all()

    assert len(candidates) == 105162

    assert candidates["Signal_ID"].nunique() == 138

    print("\nEvaluation candidates:", len(candidates))
    print("Original opportunities:", 138)

    vectors = sequences[
        candidates["Situation_Row"].to_numpy(int),
        -1,
        :
    ]

    ranked = engine.rank(
        candidates,
        vectors
    )

    selected = engine.select(ranked)

    assert len(ranked) == len(candidates)
    assert len(selected) == 138

    actual = selected.set_index(
        "Signal_ID"
    ).sort_index()

    expected = reference.set_index(
        "Signal_ID"
    ).sort_index()

    assert actual.index.equals(expected.index)

    print("\n--- SELECTION PARITY ---")

    same_id = actual["Candidate_ID"].eq(
        expected["Candidate_ID"]
    )

    print(
        "Candidate ID parity:",
        int(same_id.sum()),
        "/",
        len(same_id)
    )

    assert same_id.all(), (
        "Original candidate selection mismatch"
    )

    numeric_columns = [
        "Predicted_Net_Points",
        "Predicted_Execution_Probability",
        "Original_Predicted_Execution",
        "Target_Before_SL_Probability",
        "Fit_Cover_Mean_ATR",
        "Cover_Probe_Distance",
        "Execution_Preservation_Adjustment",
        "Statistical_Score",
        "Candidate_Entry",
        "Candidate_Stop",
        "Candidate_Target",
        "Candidate_Risk_Points",
        "Candidate_Reward_Points",
        "Cover_Activation_Points",
        "Cover_Lock_Points"
    ]

    print("\n--- NUMERICAL PARITY ---")

    for col in numeric_columns:

        a = actual[col].to_numpy(float)
        b = expected[col].to_numpy(float)

        matched = np.isclose(
            a, b,
            atol=1e-5,
            rtol=1e-7
        )

        error = np.abs(a - b).max()

        print(
            f"{col:40s}",
            f"{matched.sum()}/{len(matched)}",
            "| Max error:",
            error
        )

        assert matched.all(), col

    for col in [
        "Original_Direction",
        "Strategy",
        "Action_ID",
        "Cover_Enabled",
        "Is_Exact_Original_Control"
    ]:

        assert actual[col].eq(
            expected[col]
        ).all(), col

    engine.historical_parity_verified = True

    print("\n" + "=" * 70)
    print("JOINT STATISTICAL RANKING: PASSED")
    print("=" * 70)
    print("Evaluation candidates: 105162/105162")
    print("Original opportunities: 138/138")
    print("Selected candidate parity: 138/138")
    print("Original statistical coefficients preserved: YES")
    print("Risk cap preserved: YES")
    print("Direction and strategy preserved: YES")
    print("Candidates rejected: NO")
    print("Additional NO_TRADE filters: NO")
    print("New training: NO")
    print("Protected artifacts modified: NO")
    print("Fresh candle scoring verified: NO")
    print("GRU-assisted scoring verified: NO")
    print("Production ready: NO")
    print("=" * 70)


if __name__ == "__main__":

    historical_test(
        Path(__file__).resolve().parent
    )