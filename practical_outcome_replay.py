"""Step 9I.4A: independent matured opportunity replay; no trading."""
from pathlib import Path
import ast
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
V3 = ROOT / "BTCUSD_V3_Integration"
SOURCE = V3 / "03_Checkpoints" / "V3_Verified_Replay_Functions.py"
CONSTANTS = V3 / "06_Configuration" / "Cell09A_Replay_Constants.json"
COVER = ROOT / "Original_Cell16C_Source.txt"

def require(ok, message):
    if not ok:
        raise RuntimeError(message)

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def load_replay(source=SOURCE, constants=CONSTANTS, cover=COVER):
    cfg = json.loads(constants.read_text(encoding="utf-8-sig"))
    require(cfg == {"HORIZON_BARS_137B": 48, "GST_RATE_137A": .18,
                    "FEE_RATE_137A": .0005}, "Frozen constants mismatch")
    ns = {"np": np, "pd": pd, **cfg, "COST_RATE_16C": .00069,
          "SLIPPAGE_BPS_16C": 1.0}
    for path, names in [(source, {"estimated_execution_cost_137A",
            "validate_replay_input_137B", "replay_setup_137B"}),
            (cover, {"protective_price_16C", "scan_dynamic_cover_16C",
                     "apply_cover_16C"})]:
        tree = ast.parse(path.read_text(encoding="utf-8-sig"))
        nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                 and n.name in names]
        require(len(nodes) == len(names), "Missing frozen functions: " + str(path))
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), ns)
    ns["cost_function_16C"] = ns["estimated_execution_cost_137A"]
    return ns

def window_from_anchor(history, decision):
    w = history.copy()
    w["time"] = pd.to_datetime(w["time"], utc=True)
    deadline = decision + pd.Timedelta(hours=12)
    w = w.loc[(w.time >= decision) & (w.time < deadline)].sort_values("time").copy()
    w["Decision_Time"] = w.time + pd.Timedelta(minutes=15)
    expected = pd.date_range(decision + pd.Timedelta(minutes=15), periods=48, freq="15min")
    require(pd.DatetimeIndex(w.Decision_Time).equals(expected), "Incomplete future window")
    return w[["Decision_Time", "open", "high", "low", "close"]].reset_index(drop=True)

def replay(ns, row, window, decision):
    require(pd.Timestamp(row["Decision_Time"]) == decision, "Candidate timestamp mismatch")
    base = ns["replay_setup_137B"](
        direction=row["Original_Direction"], entry=row["Candidate_Entry"],
        stop=row["Candidate_Stop"], target=row["Candidate_Target"],
        original_risk=row["Original_Risk"], validity_bars=row["Replay_Validity_Bars"],
        decision_time=decision, candles=window, slippage_bps=1)
    ns["array_cache_16C"] = {row["Signal_ID"]: {
        "Prices": window[["open","high","low","close"]].to_numpy(float),
        "Times": window.Decision_Time.tolist()}}
    result = ns["apply_cover_16C"](row, base)
    require(result["Release_Time"] <= decision + pd.Timedelta(hours=12), "Deadline exceeded")
    require(np.isfinite(result["Net_Points"]), "Nonfinite return")
    return result

def main():
    from practical_active_validation import prepare_case, validate_active_result
    from practical_combined_inference import load_snapshot
    from strategy_adapter import analyze_original_strategies
    from final_combined_engine import FinalCombinedEngine
    from combined_engine_integrity import model_fingerprints
    from fresh_joint_gru_ranking import FreshJointGRURanking

    ns = load_replay()
    protected = [SOURCE, CONSTANTS, COVER] + [ROOT / n for n in (
        "strategy_adapter.py", "btcusd_strategy_engine.py",
        "btcusd_five_strategy_rules.py", "consolidated_decision.py",
        "final_combined_engine.py", "original_cover_execution.py",
        "combined_trade_optimization.py", "fresh_candle_gru_test.py",
        "fresh_statistical_ranking.py", "fresh_joint_gru_ranking.py")]
    hashes = {x: digest(x) for x in protected}
    models = model_fingerprints()
    anchor = load_snapshot()
    history = anchor["history"]
    found = {}
    # Select by direction and maturity only, never by future return.
    for hours in range(12, 73):
        decision = anchor["decision"] - pd.Timedelta(hours=hours)
        past = history.loc[history.time + pd.Timedelta(minutes=15) <= decision].copy().reset_index(drop=True)
        strategy = analyze_original_strategies(past, decision)
        require(strategy["evaluation_completed"], "Strategy discovery failed")
        direction = strategy["direction"]
        if direction in ("BUY", "SELL") and direction not in found:
            found[direction] = {"decision": decision, "strategy": strategy["selected_strategy"],
                                "original_result": strategy["original_result"]}
        if len(found) == 2:
            break
    require(len(found) == 2, "Both matured directions not found")
    engine = FinalCombinedEngine(ROOT, trusted_local_models=True)
    plans = []
    # Freeze all selections before supplying any forward window to replay.
    for direction, discovery in found.items():
        case = prepare_case(direction, discovery, anchor)
        decision = case["decision"]
        past = case["history"].copy(deep=True)
        require((past.time + pd.Timedelta(minutes=15) <= decision).all(), "Future inference input")
        result = engine.analyze(past, decision)
        pd.testing.assert_frame_equal(past, case["history"])
        require(len(validate_active_result(result, direction, case)) == 27, "Active validation failed")
        opt = result["original_analysis"]["combined_analysis"]["trade_optimization"]
        ranked = opt["ranked"].copy(deep=True)
        control = ranked.loc[ranked.Is_Exact_Original_Control.astype(bool)]
        require(len(control) == 1, "Control count mismatch")
        # Exact frozen statistical tie-break order.
        stat = ranked.sort_values(["Signal_ID", "Statistical_Score",
            "Predicted_Execution_Probability", "Is_Exact_Original_Control", "Candidate_ID"],
            ascending=[True, False, False, False, True]).drop_duplicates("Signal_ID").copy()
        gru = FreshJointGRURanking.select(None, ranked.copy(deep=True))
        require(len(stat) == len(gru) == 1, "Selection count mismatch")
        require(gru.iloc[0].Candidate_ID == opt["selected"]["Candidate_ID"], "GRU selection parity")
        for arm, frame in [("A_ORIGINAL", control), ("B_STATISTICAL", stat), ("C_GRU", gru)]:
            row = frame.iloc[0].to_dict()
            require(row["Signal_ID"] == control.iloc[0].Signal_ID, "Opportunity mismatch")
            require(row["Original_Direction"] == direction, "Direction mismatch")
            require(row["Strategy"] == discovery["strategy"], "Strategy mismatch")
            require(abs(row["Candidate_Entry"] - row["Candidate_Stop"]) <= row["Original_Risk"] + 1e-8, "Risk cap")
            plans.append((arm, direction, decision, row))
    results = []
    for arm, direction, decision, row in plans:
        w = window_from_anchor(history, decision)
        r = replay(ns, row, w, decision)
        results.append({"Arm": arm, "Candidate_ID": row["Candidate_ID"],
                        "Signal_ID": row["Signal_ID"], **r})
    df = pd.DataFrame(results)
    require(len(df) == 6 and df.groupby("Arm").Signal_ID.nunique().eq(2).all(), "Opportunity parity")
    require(models == model_fingerprints(), "Model artifacts changed")
    require(all(digest(x) == h for x,h in hashes.items()), "Source changed")
    require(digest(anchor["csv_path"]) == anchor["fingerprint"], "Anchor changed")
    print(df[["Arm","Direction","Outcome","Filled","Planned_Entry","Original_Stop",
              "Original_Target","Fill_Price","Exit_Price","Cover_Activated",
              "Gross_Points","Total_Cost_Points","Net_Points"]].to_string(index=False))
    print("\nIndependent opportunity comparison:")
    print(df.groupby("Arm").agg(Opportunities=("Signal_ID","size"), Fills=("Filled","sum"),
          Net_Points=("Net_Points","sum"), Net_R=("Net_R","sum")).to_string())
    print("Source/model integrity: PASS")
    print("Funding and mark triggers verified: NO")
    print("Portfolio profitability verified: NO")
    print("Production ready / automatic trading: NO")
    print("STEP 9I.4A: COMPLETED — diagnostic only")

if __name__ == "__main__":
    main()
