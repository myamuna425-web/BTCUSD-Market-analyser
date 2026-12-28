"""Step 9G.7E.5: frozen joint GRU ranking, diagnostic only."""
from pathlib import Path
import numpy as np
import pandas as pd
from fresh_economic_scoring import verified_load
from fresh_statistical_ranking import FreshStatisticalRanking
from fresh_entry_gru import FreshEntryGRU, require, file_hash
from fresh_stop_gru import FreshStopGRU
from fresh_cover_gru import FreshCoverGRU

ROOT = Path(__file__).resolve().parent
KEYS = ["Direction_Sign", "Entry_Offset_ATR", "Validity_Bars"]
STOP_KEYS = KEYS + ["Stop_Distance_ATR"]

class FreshJointGRURanking:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.stat = FreshStatisticalRanking(self.root)
        self.entry = FreshEntryGRU(self.root)
        self.stop = FreshStopGRU(self.root)
        self.cover = FreshCoverGRU(self.root)
        fit = self.stat.economic.fit_rows
        for model in (self.entry, self.stop, self.cover):
            require(np.array_equal(model.fit_rows, fit), "Fit mismatch")
            require(np.array_equal(model.eval_rows, self.stat.economic.eval_rows), "Evaluation mismatch")
        labels = verified_load(self.root, "17B1", "V3_TRAIN_Entry_Behaviour_Labels.joblib")
        f = labels.loc[labels.Situation_Row.isin(fit)]
        b = f.groupby(KEYS).agg(
            Missed_Sum=("Favourable_300_Before_Touch", "sum"),
            Count=("Entry_Touched", "size"),
            Baseline_MFE_ATR=("Post_Touch_MFE_ATR", "median"),
            Baseline_MAE_ATR=("Post_Touch_MAE_ATR", "median")
        ).reset_index()
        b["Baseline_Missed"] = (b.Missed_Sum + 1)/(b.Count + 2)
        self.entry_base = b.drop(columns=["Missed_Sum", "Count"])
        del labels, f
        labels = verified_load(self.root, "17C1", "V3_TRAIN_Stop_Loss_Behaviour_Labels.joblib")
        b = labels.loc[labels.Situation_Row.isin(fit)].groupby(STOP_KEYS)["SL_Before_300"].agg(["sum", "count"]).reset_index()
        b["Baseline_SL_Before_300"] = (b["sum"]+1)/(b["count"]+2)
        self.stop_base = b[STOP_KEYS + ["Baseline_SL_Before_300"]]
        del labels
        bench = verified_load(self.root, "17E1", "Fit_Only_Cover_Benchmark_Tables.joblib")
        table = np.asarray(bench["Fold_Tables"][3]["Cover_Activated"])
        require(table.shape == (42,21), "Cover benchmark shape")
        self.cover_base = table
        require(len(self.entry_base)==42 and len(self.stop_base)==294, "Benchmark coverage")
        require(np.isfinite(self.entry_base.to_numpy()).all() and np.isfinite(self.stop_base.to_numpy()).all() and np.isfinite(table).all(), "Invalid benchmarks")
        print("Fit-only benchmarks: VERIFIED")

    def rank(self, candidates, sequences, situations, feature_names):
        # situations contains one row per input sequence, in the same order.
        s = situations.reset_index(drop=True).copy()
        X = np.asarray(sequences, dtype=np.float32)
        require(X.shape == (len(s),64,38), "Sequence shape")
        require(s.Situation_Row.is_unique, "Duplicate situation")
        require(list(feature_names)==self.stat.economic.market_names, "Feature order")
        require(candidates.Situation_Row.isin(s.Situation_Row).all(), "Missing situation")
        lookup = pd.Series(np.arange(len(s)), index=s.Situation_Row)
        positions = lookup.loc[candidates.Situation_Row].to_numpy(int)
        for col in ["Reference_ATR15", "Reference_Price"]:
            require(np.array_equal(candidates[col].to_numpy(float), s.iloc[positions][col].to_numpy(float)), col+" mismatch")
        require(np.array_equal(pd.to_datetime(candidates.Decision_Time,utc=True).to_numpy(), pd.to_datetime(s.iloc[positions].Decision_Time,utc=True).to_numpy()), "Time mismatch")
        E = self.stat.rank(candidates, X[positions,-1,:])
        times = s.Decision_Time.to_numpy()
        atr = s.Reference_ATR15.to_numpy()
        ep = self.entry.predict(X, atr, times, feature_names)
        sp = self.stop.predict(X, times, feature_names)
        cp = self.cover.predict(X, atr, times, feature_names)
        for frame in (ep,sp,cp):
            frame["Situation_Row"] = s.Situation_Row.to_numpy()[frame.Input_Row.to_numpy(int)]
        ep = ep[["Situation_Row"]+KEYS+["GRU_Missed","GRU_MFE_ATR","GRU_MAE_ATR"]]
        sp = sp[["Situation_Row"]+STOP_KEYS+["GRU_sl_before_move"]]
        cp = cp[["Situation_Row","Group_ID","Action_ID","GRU_Cover_Activated"]].copy()
        cp["Baseline_Cover_Activated"] = self.cover_base[cp.Group_ID.to_numpy(int),cp.Action_ID.to_numpy(int)]
        cp = cp.rename(columns={"Group_ID":"Cover_Group_ID"})
        for frame, keys in [(self.entry_base,KEYS),(self.stop_base,STOP_KEYS),(ep,["Situation_Row"]+KEYS),(sp,["Situation_Row"]+STOP_KEYS),(cp,["Situation_Row","Cover_Group_ID","Action_ID"])]:
            E = E.merge(frame,on=keys,how="left",validate="many_to_one")
        E.loc[~E.Cover_Enabled.astype(bool),["GRU_Cover_Activated","Baseline_Cover_Activated"]] = 0.0
        cols = ["Baseline_Missed","Baseline_MFE_ATR","Baseline_MAE_ATR","Baseline_SL_Before_300","GRU_Missed","GRU_MFE_ATR","GRU_MAE_ATR","GRU_sl_before_move","GRU_Cover_Activated","Baseline_Cover_Activated"]
        require(np.isfinite(E[cols].to_numpy()).all(), "Incomplete GRU coverage")
        a = E.Reference_ATR15.to_numpy(float)
        r = E.Candidate_Risk_Points.to_numpy(float)
        reward = E.Candidate_Reward_Points.to_numpy(float)
        entry = E.Entry_Probe_Supported.to_numpy(float)
        stop = (E.Entry_Probe_Supported & E.Stop_Probe_Supported).to_numpy(float)
        cover = E.Fit_Cover_Mean_ATR.to_numpy(float)*a*np.exp(-E.Cover_Probe_Distance.to_numpy())
        raw = (
            0.10*(E.Baseline_Missed-E.GRU_Missed).to_numpy(float)*reward*entry
            +0.05*(E.GRU_MFE_ATR-E.Baseline_MFE_ATR).to_numpy(float)*a*entry
            +0.05*(E.Baseline_MAE_ATR-E.GRU_MAE_ATR).to_numpy(float)*a*entry
            +0.10*(E.Baseline_SL_Before_300-E.GRU_sl_before_move).to_numpy(float)*r*stop
            +0.10*(E.GRU_Cover_Activated-E.Baseline_Cover_Activated).to_numpy(float)*cover*entry
        )
        E["GRU_Adjustment_Points"] = np.clip(raw,-0.10*r,0.10*r)
        E["GRU_Assisted_Score"] = E.Statistical_Score+E.GRU_Adjustment_Points
        require(len(E)==len(candidates) and E.Candidate_ID.is_unique, "Candidate population changed")
        require(np.isfinite(E.GRU_Assisted_Score).all(), "Invalid score")
        E["Additional_NO_TRADE_Gate"] = False
        E["DL_Direction_Override"] = False
        E["Trade_Authorized"] = False
        return E

    def select(self, ranked):
        out = ranked.sort_values(["Signal_ID","GRU_Assisted_Score","Predicted_Execution_Probability","Is_Exact_Original_Control","Candidate_ID"],ascending=[True,False,False,False,True]).drop_duplicates("Signal_ID").copy()
        out["Arm"] = "GRU_ASSISTED_SETUP"
        require(set(out.Signal_ID)==set(ranked.Signal_ID), "Opportunity loss")
        require((out.Candidate_Risk_Points<=out.Original_Risk+1e-6).all(), "Risk cap")
        return out

def historical_test(root=ROOT):
    print("STEP 9G.7E.5 - JOINT GRU RANKING")
    engine = FreshJointGRURanking(root)
    paths = [p for m in (engine.entry,engine.stop,engine.cover) for p in (m.model_path,m.scaler_path)]
    hashes = {p:file_hash(p) for p in paths}
    ready = verified_load(root,"17B1","V3_TRAIN_Entry_Learning_Inputs.joblib")
    library = verified_load(root,"16B","V3_TRAIN_Dynamic_Candidate_Library.joblib")
    saved = verified_load(root,"17F2","V3_TRAIN_Joint_Selected_Setups.joblib")
    ref = saved.loc[saved.Fold.eq(3)&saved.Arm.eq("GRU_ASSISTED_SETUP")].copy()
    require(len(ref)==138 and ref.Signal_ID.is_unique,"Reference population")
    c = library.loc[library.Signal_ID.isin(ref.Signal_ID)].copy()
    s = ready["Situation_Index"].copy()
    s["Decision_Time"] = pd.to_datetime(s.Decision_Time,utc=True)
    c["Decision_Time"] = pd.to_datetime(c.Decision_Time,utc=True)
    cols = ["Situation_Row","Reference_Price","Reference_ATR15"]
    c = c.drop(columns=cols,errors="ignore").merge(s[["Decision_Time"]+cols],on="Decision_Time",validate="many_to_one",how="left")
    require(len(c)==105162 and c.Signal_ID.nunique()==138,"Candidate population")
    require(c.Situation_Row.isin(engine.entry.eval_rows).all(),"Evaluation membership")
    s = s.loc[s.Situation_Row.isin(c.Situation_Row)].sort_values("Situation_Row")
    X = ready["X_Sequences"][s.Situation_Row.to_numpy(int)]
    ranked = engine.rank(c,X,s,ready["Feature_Names"])
    actual = engine.select(ranked).set_index("Signal_ID").sort_index()
    expected = ref.set_index("Signal_ID").sort_index()
    require(actual.index.equals(expected.index),"Signal mismatch")
    same = actual.Candidate_ID.eq(expected.Candidate_ID)
    print("Selected candidate parity:",same.sum(),"/138")
    require(same.all(),"Selected candidate mismatch")
    for col in ["Statistical_Score","GRU_Adjustment_Points","GRU_Assisted_Score","Baseline_Missed","Baseline_MFE_ATR","Baseline_MAE_ATR","Baseline_SL_Before_300","GRU_Missed","GRU_MFE_ATR","GRU_MAE_ATR","GRU_sl_before_move","GRU_Cover_Activated","Baseline_Cover_Activated","Candidate_Entry","Candidate_Stop","Candidate_Target","Cover_Activation_Points","Cover_Lock_Points"]:
        a,b=actual[col].to_numpy(float),expected[col].to_numpy(float)
        ok=np.isclose(a,b,atol=1e-4,rtol=1e-5)
        print(f"{col:35s} {ok.sum()}/138 | Max error: {np.max(abs(a-b)):.9g}")
        require(ok.all(),col+" parity")
    for col in ["Original_Direction","Strategy","Action_ID","Cover_Enabled"]:
        require(actual[col].eq(expected[col]).all(),col+" mismatch")
    require(all(file_hash(p)==h for p,h in hashes.items()),"Frozen artifact changed")
    print("="*70)
    print("JOINT GRU RANKING: PASSED")
    print("Candidates: 105162/105162")
    print("Opportunities and selected IDs: 138/138")
    print("Frozen GRU model/scaler hashes: 6/6 unchanged")
    print("New training: NO")
    print("Additional NO_TRADE filters: NO")
    print("Direction override: NO")
    print("Fresh candle joint GRU parity: NOT TESTED")
    print("Profitability verified: NO")
    print("Production ready: NO")
    print("="*70)

if __name__ == "__main__":
    historical_test()
