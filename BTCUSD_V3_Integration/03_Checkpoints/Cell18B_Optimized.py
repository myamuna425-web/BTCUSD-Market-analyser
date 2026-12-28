import gc
import json
import time
import hashlib
import itertools
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import ExtraTreesRegressor
START_18B = time.perf_counter()
print('=' * 78)
print('CELL 18B — FINAL EXECUTION-AWARE ECONOMIC OPTIMIZATION')
print('=' * 78)
SEED_18B = 1802
ARMS_18B = ['ORIGINAL_CONTROL', 'STATISTICAL_SETUP', 'GRU_ASSISTED_SETUP', 'FINAL_ECONOMIC_SETUP']
STRATEGIES_18B = ['ORIGINAL_WICK', 'CONTINUATION', 'PULLBACK', 'REVERSAL', 'IMPULSE_PULLBACK']
HORIZON_MINUTES_18B = 720
N_JOBS_18B = 2
CALIBRATION_FRACTION_18B = 0.25
OCCUPANCY_WEIGHTS_18B = [0.0, 0.25, 0.5]
FILL_WEIGHTS_18B = [0.0, 0.25, 0.5]
PRESERVATION_WEIGHTS_18B = [0.0, 0.05, 0.1]
GRU_WEIGHTS_18B = [0.0, 0.5, 1.0]
CHECKS_18B = []
RUN_ID_18B = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
ROOT_CANDIDATES_18B = [Path.cwd(), *Path.cwd().parents]
PROJECT_ROOT_18B = next((p for p in ROOT_CANDIDATES_18B if (p / 'BTCUSD_V3_Integration').exists()), None)
if PROJECT_ROOT_18B is None:
    raise FileNotFoundError('BTCUSD_V3_Integration directory not found.')
V3_ROOT_18B = PROJECT_ROOT_18B / 'BTCUSD_V3_Integration'
CONFIG_DIR_18B = V3_ROOT_18B / '06_Configuration'
RESULT_DIR_18B = V3_ROOT_18B / '04_Results' / 'Final_Economic_Optimization' / RUN_ID_18B
RESULT_DIR_18B.mkdir(parents=True, exist_ok=False)

def check_18B(name, condition):
    passed = bool(condition)
    CHECKS_18B.append({'Check': name, 'Passed': passed})
    if not passed:
        raise AssertionError(f'[FAIL] {name}')
    print(f'[PASS] {name}')

def sha256_18B(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def read_manifest_18B(cell):
    path = CONFIG_DIR_18B / f'Cell{cell}_Checkpoint_Manifest.json'
    if not path.exists():
        raise FileNotFoundError(path)
    with open(path, 'r', encoding='utf-8') as f:
        manifest = json.load(f)
    check_18B(f'Cell {cell} checkpoint', manifest.get(f'Cell{cell}_Passed') is True)
    return manifest

def verified_path_18B(manifest, filename):
    matches = [a for a in manifest['Artifacts'] if Path(a['Path']).name == filename]
    if len(matches) != 1:
        raise RuntimeError(f'Expected one artifact: {filename}; found {len(matches)}')
    artifact = matches[0]
    path = Path(artifact['Path'])
    if not path.is_absolute():
        path = PROJECT_ROOT_18B / path
    check_18B(f'Integrity: {filename}', path.exists() and sha256_18B(path) == artifact['SHA256'])
    return path

def load_18B(manifest, filename):
    return joblib.load(verified_path_18B(manifest, filename))

def require_columns_18B(df, columns, name):
    missing = sorted(set(columns) - set(df.columns))
    if missing:
        raise KeyError(f'{name}: missing columns {missing}')
    check_18B(f'{name}: required schema', True)
M16B_18B = read_manifest_18B('16B')
M16C_18B = read_manifest_18B('16C')
M17B1_18B = read_manifest_18B('17B1')
M17B2_18B = read_manifest_18B('17B2')
M17C2_18B = read_manifest_18B('17C2')
M17F2_18B = read_manifest_18B('17F2')
M17G_18B = read_manifest_18B('17G')
M18A_18B = read_manifest_18B('18A')
CAND_18B = load_18B(M16B_18B, 'V3_TRAIN_Dynamic_Candidate_Library.joblib')
OUT_18B = load_18B(M16C_18B, 'V3_TRAIN_Dynamic_Isolated_Outcomes.joblib')
INPUT_18B = load_18B(M17B1_18B, 'V3_TRAIN_Entry_Learning_Inputs.joblib')
ENTRY_GRU_18B = load_18B(M17B2_18B, 'GRU_Entry_Chronological_Predictions.joblib')
STOP_GRU_18B = load_18B(M17C2_18B, 'GRU_Stop_Chronological_Predictions.joblib')
PREVIOUS_18B = load_18B(M17F2_18B, 'V3_TRAIN_Joint_Selected_Setups.joblib')
PREVIOUS_PORT_18B = load_18B(M17G_18B, 'V3_TRAIN_Joint_Portfolio.joblib')
print('\n--- RECOVERED POPULATION ---')
print('Candidates:', len(CAND_18B))
print('Outcomes:', len(OUT_18B))
print('Previous selections:', len(PREVIOUS_18B))
print('Previous portfolio:', len(PREVIOUS_PORT_18B))
require_columns_18B(CAND_18B, ['Candidate_ID', 'Signal_ID', 'Decision_Time', 'Partition', 'Strategy', 'Original_Direction', 'Original_Risk', 'Original_Entry', 'Original_Stop', 'Original_Target', 'Candidate_Entry', 'Candidate_Stop', 'Candidate_Target', 'Candidate_Risk_Points', 'Candidate_Reward_Points', 'Replay_Validity_Bars', 'Cover_Enabled', 'Cover_Activation_Points', 'Cover_Lock_Points', 'Is_Exact_Original_Control'], 'Candidate library')
require_columns_18B(OUT_18B, ['Candidate_ID', 'Signal_ID', 'Decision_Time', 'Release_Time', 'Partition', 'Filled', 'Outcome', 'Net_Points', 'Net_R', 'Total_Cost_Points'], 'Execution outcomes')
require_columns_18B(PREVIOUS_18B, ['Candidate_ID', 'Signal_ID', 'Fold', 'Arm', 'Decision_Time', 'Partition'], 'Previous selected setups')
for name, df in [('Candidates', CAND_18B), ('Outcomes', OUT_18B), ('Previous selections', PREVIOUS_18B), ('Previous portfolio', PREVIOUS_PORT_18B)]:
    check_18B(f'{name}: TRAIN only', df['Partition'].eq('TRAIN').all())
check_18B('Unique candidate identities', CAND_18B['Candidate_ID'].is_unique)
check_18B('Unique execution identities', OUT_18B['Candidate_ID'].is_unique)
check_18B('Complete candidate outcome coverage', set(CAND_18B['Candidate_ID']) == set(OUT_18B['Candidate_ID']))
check_18B('Original opportunity population', CAND_18B['Signal_ID'].nunique() == 637)
check_18B('Original planned risk cap', (CAND_18B['Candidate_Risk_Points'] <= CAND_18B['Original_Risk'] + 1e-06).all())
SITUATIONS_18B = INPUT_18B['Situation_Index'].copy()
X_SEQ_18B = np.asarray(INPUT_18B['X_Sequences'], dtype=np.float32)
FEATURE_NAMES_18B = list(INPUT_18B['Feature_Names'])
FOLDS_18B = INPUT_18B['Folds']
check_18B('Verified causal sequence shape', X_SEQ_18B.shape == (5269, 64, 38))
check_18B('Finite causal sequence features', np.isfinite(X_SEQ_18B).all())
SITUATIONS_18B['Decision_Time'] = pd.to_datetime(SITUATIONS_18B['Decision_Time'], utc=True)
require_columns_18B(SITUATIONS_18B, ['Situation_Row', 'Decision_Time', 'Reference_ATR15', 'Label_Maturity_Time'], 'Causal situation registry')
check_18B('Unique causal decision timestamps', SITUATIONS_18B['Decision_Time'].is_unique)
check_18B('Sequence row alignment', np.array_equal(SITUATIONS_18B['Situation_Row'].to_numpy(), np.arange(len(X_SEQ_18B))))
SITUATIONS_18B['Label_Maturity_Time'] = pd.to_datetime(SITUATIONS_18B['Label_Maturity_Time'], utc=True)
CAND_18B['Decision_Time'] = pd.to_datetime(CAND_18B['Decision_Time'], utc=True)
OUT_18B['Decision_Time'] = pd.to_datetime(OUT_18B['Decision_Time'], utc=True)
OUT_18B['Release_Time'] = pd.to_datetime(OUT_18B['Release_Time'], utc=True)
PREVIOUS_18B['Decision_Time'] = pd.to_datetime(PREVIOUS_18B['Decision_Time'], utc=True)
DATA_18B = CAND_18B.merge(SITUATIONS_18B[['Decision_Time', 'Situation_Row', 'Reference_ATR15']], on='Decision_Time', how='left', validate='many_to_one')
check_18B('Complete causal situation alignment', DATA_18B['Situation_Row'].notna().all())
check_18B('Positive causal ATR', DATA_18B['Reference_ATR15'].gt(0).all())
DATA_18B['Situation_Row'] = DATA_18B['Situation_Row'].astype(np.int32)
DATA_18B = DATA_18B.reset_index(drop=True)
DATA_18B['Candidate_Row_18B'] = np.arange(len(DATA_18B))
ATR_18B = DATA_18B['Reference_ATR15'].to_numpy(dtype=np.float64)
RISK_18B = DATA_18B['Candidate_Risk_Points'].to_numpy(dtype=np.float64)
REWARD_18B = DATA_18B['Candidate_Reward_Points'].to_numpy(dtype=np.float64)
ORISK_18B = DATA_18B['Original_Risk'].to_numpy(dtype=np.float64)
PRICE_18B = DATA_18B['Candidate_Entry'].to_numpy(dtype=np.float64)
SIGN_18B = np.where(DATA_18B['Original_Direction'].eq('BUY'), 1.0, -1.0)
check_18B('Valid candidate direction', DATA_18B['Original_Direction'].isin(['BUY', 'SELL']).all())
check_18B('Positive setup geometry', (RISK_18B > 0).all() and (REWARD_18B > 0).all() and (ORISK_18B > 0).all())
EST_COST_18B = PRICE_18B * 2 * 0.00069
ENTRY_IMPROVEMENT_18B = SIGN_18B * (DATA_18B['Original_Entry'].to_numpy(dtype=np.float64) - PRICE_18B)
COVER_ON_18B = DATA_18B['Cover_Enabled'].astype(float).to_numpy()
ACTIVATION_18B = DATA_18B['Cover_Activation_Points'].fillna(0).to_numpy(dtype=np.float64)
LOCK_18B = DATA_18B['Cover_Lock_Points'].fillna(0).to_numpy(dtype=np.float64)
STATIC_18B = pd.DataFrame({'Direction_Sign': SIGN_18B, 'Original_Risk_ATR': ORISK_18B / ATR_18B, 'Entry_Improvement_ATR': ENTRY_IMPROVEMENT_18B / ATR_18B, 'Stop_ATR': RISK_18B / ATR_18B, 'Target_ATR': REWARD_18B / ATR_18B, 'Risk_Original_Ratio': RISK_18B / ORISK_18B, 'Log_Gross_RR': np.log1p(REWARD_18B / RISK_18B), 'Cost_To_Risk': EST_COST_18B / RISK_18B, 'Cost_To_Reward': EST_COST_18B / REWARD_18B, 'ATR_Price_Ratio': ATR_18B / PRICE_18B, 'Validity_Bars': DATA_18B['Replay_Validity_Bars'], 'Cover_Enabled': COVER_ON_18B, 'Cover_Activation_ATR': ACTIVATION_18B / ATR_18B, 'Cover_Lock_ATR': LOCK_18B / ATR_18B, 'Original_Control': DATA_18B['Is_Exact_Original_Control'].astype(float)})
for strategy in STRATEGIES_18B:
    STATIC_18B[f'Strategy_{strategy}'] = DATA_18B['Strategy'].eq(strategy).astype(float)
ROWS_18B = DATA_18B['Situation_Row'].to_numpy(dtype=np.int32)
LAST_18B = X_SEQ_18B[:, -1, :]
MEAN_18B = X_SEQ_18B[:, -16:, :].mean(axis=1)
STD_18B = X_SEQ_18B[:, -16:, :].std(axis=1)
X_18B = np.concatenate([STATIC_18B.to_numpy(dtype=np.float32), LAST_18B[ROWS_18B], MEAN_18B[ROWS_18B], STD_18B[ROWS_18B]], axis=1).astype(np.float32)
ECONOMIC_FEATURE_NAMES_18B = list(STATIC_18B.columns) + [f'Last_{x}' for x in FEATURE_NAMES_18B] + [f'Mean16_{x}' for x in FEATURE_NAMES_18B] + [f'Std16_{x}' for x in FEATURE_NAMES_18B]
check_18B('Finite economic feature matrix', np.isfinite(X_18B).all())
check_18B('Feature names aligned', X_18B.shape[1] == len(ECONOMIC_FEATURE_NAMES_18B))
print('\nEconomic feature shape:', X_18B.shape)
LABELS_18B = DATA_18B[['Candidate_ID', 'Signal_ID', 'Decision_Time']].merge(OUT_18B[['Candidate_ID', 'Filled', 'Outcome', 'Release_Time', 'Net_Points', 'Net_R', 'Total_Cost_Points']], on='Candidate_ID', how='left', validate='one_to_one')
check_18B('Execution labels aligned', LABELS_18B['Net_Points'].notna().all() and LABELS_18B['Release_Time'].notna().all())
LABELS_18B['Occupied_Minutes'] = (LABELS_18B['Release_Time'] - LABELS_18B['Decision_Time']).dt.total_seconds() / 60
check_18B('Frozen occupancy horizon', LABELS_18B['Occupied_Minutes'].between(0, HORIZON_MINUTES_18B).all())
Y_NET_18B = LABELS_18B['Net_Points'].to_numpy(dtype=np.float64)
Y_FILL_18B = LABELS_18B['Filled'].astype(float).to_numpy()
Y_DURATION_18B = LABELS_18B['Occupied_Minutes'].to_numpy(dtype=np.float64)
check_18B('Finite economic labels', np.isfinite(Y_NET_18B).all() and np.isfinite(Y_DURATION_18B).all())
ORIGINAL_ROWS_18B = DATA_18B.loc[DATA_18B['Is_Exact_Original_Control'].astype(bool)].set_index('Signal_ID')['Candidate_Row_18B']
check_18B('One original setup per opportunity', ORIGINAL_ROWS_18B.is_unique and len(ORIGINAL_ROWS_18B) == 637)
ORIGINAL_FOR_ROW_18B = DATA_18B['Signal_ID'].map(ORIGINAL_ROWS_18B).to_numpy(dtype=np.int64)
Y_ADVANTAGE_18B = Y_NET_18B - Y_NET_18B[ORIGINAL_FOR_ROW_18B]
Y_LOST_WINNER_18B = ((Y_NET_18B[ORIGINAL_FOR_ROW_18B] > 0) & (Y_NET_18B <= 0)).astype(float)
Y_STOP_CORRECTION_18B = (LABELS_18B['Outcome'].to_numpy()[ORIGINAL_FOR_ROW_18B] == 'STOP') & (Y_FILL_18B == 1) & (Y_NET_18B > 0)
Y_STOP_CORRECTION_18B = Y_STOP_CORRECTION_18B.astype(float)

def fit_economic_18B(indices, seed):
    indices = np.asarray(indices, dtype=np.int64)
    fit_data = DATA_18B.iloc[indices]
    counts = fit_data.groupby('Signal_ID')['Signal_ID'].transform('size')
    weights = 1.0 / counts.to_numpy(dtype=np.float64)
    weights = weights / weights.mean()
    y = np.column_stack([Y_NET_18B[indices] / 1000.0, Y_FILL_18B[indices], Y_DURATION_18B[indices] / 720.0, Y_ADVANTAGE_18B[indices] / 1000.0, Y_LOST_WINNER_18B[indices], Y_STOP_CORRECTION_18B[indices]])
    model = ExtraTreesRegressor(n_estimators=24, max_depth=6, min_samples_leaf=200, max_features=0.5, random_state=seed, n_jobs=N_JOBS_18B, verbose=1)
    model.fit(X_18B[indices], y, sample_weight=weights)
    return model

def predict_economic_18B(model, indices):
    indices = np.asarray(indices, dtype=np.int64)
    pred = model.predict(X_18B[indices])
    result = DATA_18B.iloc[indices][['Candidate_Row_18B', 'Candidate_ID', 'Signal_ID', 'Decision_Time', 'Situation_Row', 'Strategy', 'Original_Direction', 'Original_Risk', 'Is_Exact_Original_Control']].copy()
    result['Predicted_Net_Points'] = pred[:, 0] * 1000.0
    result['Predicted_Fill'] = np.clip(pred[:, 1], 0, 1)
    result['Predicted_Occupied_Minutes'] = np.clip(pred[:, 2] * 720.0, 0, 720)
    result['Predicted_Paired_Advantage'] = pred[:, 3] * 1000.0
    result['Predicted_Lost_Winner'] = np.clip(pred[:, 4], 0, 1)
    result['Predicted_Stop_Correction'] = np.clip(pred[:, 5], 0, 1)
    return result.reset_index(drop=True)

def fit_strategy_value_18B(fit_indices):
    fit = DATA_18B.iloc[fit_indices].copy()
    fit = fit.loc[fit['Is_Exact_Original_Control'].astype(bool)].copy()
    rows = fit['Candidate_Row_18B'].to_numpy(dtype=np.int64)
    fit['Net_Label'] = Y_NET_18B[rows]
    overall = float(fit['Net_Label'].mean())
    grouped = fit.groupby('Strategy')['Net_Label'].agg(['sum', 'count'])
    values = {}
    for strategy in STRATEGIES_18B:
        if strategy in grouped.index:
            total = float(grouped.loc[strategy, 'sum'])
            count = int(grouped.loc[strategy, 'count'])
        else:
            total = 0.0
            count = 0
        shrunk_mean = (total + 20.0 * overall) / (count + 20.0)
        values[strategy] = max(0.0, shrunk_mean)
    return values
require_columns_18B(ENTRY_GRU_18B, ['Fold', 'Situation_Row', 'Direction_Sign', 'Entry_Offset_ATR', 'Validity_Bars', 'GRU_Missed', 'Baseline_Missed'], 'GRU entry predictions')
require_columns_18B(STOP_GRU_18B, ['Fold', 'Situation_Row', 'Direction_Sign', 'Entry_Offset_ATR', 'Validity_Bars', 'Stop_Distance_ATR', 'GRU_sl_before_move'], 'GRU stop predictions')
ENTRY_GRID_18B = np.array([0, 0.25, 0.5, 0.75, 1, 1.5, 2])
STOP_GRID_18B = np.array([0.25, 0.5, 0.75, 1, 1.5, 2, 3])
VALIDITY_GRID_18B = np.array([1, 2, 4])

def nearest_18B(values, grid):
    values = np.asarray(values)
    return grid[np.abs(values[:, None] - grid[None, :]).argmin(axis=1)]

def gru_adjustment_18B(predictions, fold):
    rows = predictions['Candidate_Row_18B'].to_numpy(dtype=np.int64)
    d = DATA_18B.iloc[rows].reset_index(drop=True)
    reference_map = SITUATIONS_18B.set_index('Situation_Row')['Reference_Price']
    reference = d['Situation_Row'].map(reference_map).to_numpy(dtype=np.float64)
    atr = d['Reference_ATR15'].to_numpy(dtype=np.float64)
    direction = np.where(d['Original_Direction'].eq('BUY'), 1, -1)
    offset = direction * (reference - d['Candidate_Entry'].to_numpy(dtype=np.float64)) / atr
    stop = d['Candidate_Risk_Points'].to_numpy(dtype=np.float64) / atr
    validity = d['Replay_Validity_Bars'].to_numpy(dtype=np.float64)
    probe = pd.DataFrame({'Row': np.arange(len(d)), 'Situation_Row': d['Situation_Row'], 'Direction_Sign': direction, 'Entry_Offset_ATR': nearest_18B(offset, ENTRY_GRID_18B), 'Validity_Bars': nearest_18B(validity, VALIDITY_GRID_18B), 'Stop_Distance_ATR': nearest_18B(stop, STOP_GRID_18B)})
    entry_keys = ['Situation_Row', 'Direction_Sign', 'Entry_Offset_ATR', 'Validity_Bars']
    stop_keys = entry_keys + ['Stop_Distance_ATR']
    entry = ENTRY_GRU_18B.loc[ENTRY_GRU_18B['Fold'].eq(fold), entry_keys + ['GRU_Missed', 'Baseline_Missed']].copy()
    stop_predictions = STOP_GRU_18B.loc[STOP_GRU_18B['Fold'].eq(fold), stop_keys + ['GRU_sl_before_move']].copy()
    check_18B(f'Fold {fold}: unique GRU entry probes', not entry.duplicated(entry_keys).any())
    check_18B(f'Fold {fold}: unique GRU stop probes', not stop_predictions.duplicated(stop_keys).any())
    probe = probe.merge(entry, on=entry_keys, how='left', validate='many_to_one')
    probe = probe.merge(stop_predictions, on=stop_keys, how='left', validate='many_to_one').sort_values('Row')
    check_18B(f'Fold {fold}: GRU probe coverage', probe[['GRU_Missed', 'Baseline_Missed', 'GRU_sl_before_move']].notna().all().all())
    supported = (offset >= 0) & (offset <= 2) & (stop >= 0.25) & (stop <= 3) & np.isin(validity, VALIDITY_GRID_18B)
    missed_improvement = probe['Baseline_Missed'].to_numpy(dtype=np.float64) - probe['GRU_Missed'].to_numpy(dtype=np.float64)
    stop_probability = probe['GRU_sl_before_move'].to_numpy(dtype=np.float64)
    original_risk = d['Original_Risk'].to_numpy(dtype=np.float64)
    stop_frame = pd.DataFrame({'Signal_ID': d['Signal_ID'], 'Stop_Probability': stop_probability})
    relative_stop = stop_frame.groupby('Signal_ID')['Stop_Probability'].transform('mean').to_numpy() - stop_probability
    adjustment = original_risk * (0.1 * missed_improvement + 0.1 * relative_stop)
    adjustment = np.clip(adjustment, -0.1 * original_risk, 0.1 * original_risk)
    return np.where(supported, adjustment, 0.0)

def score_candidates_18B(predictions, policy, strategy_values, gru_adjustment=None):
    p = predictions.copy()
    original = p.loc[p['Is_Exact_Original_Control'].astype(bool)].set_index('Signal_ID')
    if not original.index.is_unique:
        raise AssertionError('Duplicate original control.')
    original_fill = p['Signal_ID'].map(original['Predicted_Fill']).to_numpy(dtype=np.float64)
    original_net = p['Signal_ID'].map(original['Predicted_Net_Points']).to_numpy(dtype=np.float64)
    risk = p['Original_Risk'].to_numpy(dtype=np.float64)
    net = p['Predicted_Net_Points'].to_numpy(dtype=np.float64)
    fill = p['Predicted_Fill'].to_numpy(dtype=np.float64)
    duration = p['Predicted_Occupied_Minutes'].to_numpy(dtype=np.float64)
    paired = p['Predicted_Paired_Advantage'].to_numpy(dtype=np.float64)
    lost_winner = p['Predicted_Lost_Winner'].to_numpy(dtype=np.float64)
    corrected_stop = p['Predicted_Stop_Correction'].to_numpy(dtype=np.float64)
    is_original = p['Is_Exact_Original_Control'].astype(bool).to_numpy()
    strategy_value = p['Strategy'].map(strategy_values).fillna(0).to_numpy(dtype=np.float64)
    occupancy_cost = duration / 720.0 * (strategy_value + 0.1 * risk)
    fill_penalty = risk * np.maximum(original_fill - fill, 0.0)
    paired_net = original_net + paired
    base_score = 0.5 * net + 0.5 * paired_net
    preservation_penalty = np.where(is_original, 0.0, risk * (1.0 + lost_winner))
    score = base_score - policy['Occupancy_Weight'] * occupancy_cost - policy['Fill_Weight'] * fill_penalty - policy['Preservation_Weight'] * preservation_penalty + 0.05 * risk * corrected_stop
    if gru_adjustment is not None:
        score = score + policy['GRU_Weight'] * gru_adjustment
    p['Economic_Score'] = score
    return p

def select_one_18B(scored):
    selected = scored.sort_values(['Signal_ID', 'Economic_Score', 'Predicted_Fill', 'Is_Exact_Original_Control', 'Candidate_ID'], ascending=[True, False, False, False, True], kind='stable').drop_duplicates('Signal_ID', keep='first')
    return selected.sort_values(['Decision_Time', 'Signal_ID']).reset_index(drop=True)

def calibration_replay_18B(selected):
    rows = selected['Candidate_Row_18B'].to_numpy(dtype=np.int64)
    labels = LABELS_18B.iloc[rows].copy()
    labels = labels.sort_values(['Decision_Time', 'Signal_ID'])
    busy_until = None
    total_net = 0.0
    executions = 0
    blocked = 0
    equity = 0.0
    peak = 0.0
    max_drawdown = 0.0
    positive = 0.0
    negative = 0.0
    for row in labels.itertuples(index=False):
        if busy_until is not None and row.Decision_Time < busy_until:
            blocked += 1
            continue
        busy_until = row.Release_Time
        if bool(row.Filled):
            executions += 1
            net = float(row.Net_Points)
            total_net += net
            positive += max(net, 0.0)
            negative += max(-net, 0.0)
            equity += net
            peak = max(peak, equity)
            max_drawdown = max(max_drawdown, peak - equity)
    pf = positive / negative if negative > 0 else np.inf if positive > 0 else np.nan
    return {'Net_Points': total_net, 'Executions': executions, 'Blocked': blocked, 'Profit_Factor': pf, 'Max_Drawdown_Points': max_drawdown}
POLICIES_18B = []
for occupancy, fill, preserve in itertools.product(OCCUPANCY_WEIGHTS_18B, FILL_WEIGHTS_18B, PRESERVATION_WEIGHTS_18B):
    POLICIES_18B.append({'Occupancy_Weight': occupancy, 'Fill_Weight': fill, 'Preservation_Weight': preserve, 'GRU_Weight': 0.0})

def calibration_objective_18B(result, original_result, median_risk):
    deficit = max(original_result['Executions'] - result['Executions'], 0)
    return result['Net_Points'] - 0.25 * median_risk * deficit - 0.05 * result['Max_Drawdown_Points']
FINAL_SELECTIONS_18B = []
CALIBRATION_RESULTS_18B = []
FOLD_SUMMARIES_18B = []
FOLD_MODELS_18B = []
SAVED_18B = []
PRIOR_GRU_EVIDENCE_18B = []
for fold_info in FOLDS_18B:
    FOLD_18B = int(fold_info['Fold'])
    print('\n' + '=' * 72)
    print(f'FINAL OPTIMIZATION — FOLD {FOLD_18B}')
    print('=' * 72)
    fit_situations = np.asarray(fold_info['Fit_Indices'], dtype=np.int64)
    eval_situations = np.asarray(fold_info['Evaluation_Indices'], dtype=np.int64)
    check_18B(f'Fold {FOLD_18B}: disjoint outer partitions', len(np.intersect1d(fit_situations, eval_situations)) == 0)
    fit_rows = np.flatnonzero(DATA_18B['Situation_Row'].isin(fit_situations).to_numpy())
    eval_rows = np.flatnonzero(DATA_18B['Situation_Row'].isin(eval_situations).to_numpy())
    fit_registry = SITUATIONS_18B.loc[SITUATIONS_18B['Situation_Row'].isin(fit_situations)].sort_values('Decision_Time')
    eval_registry = SITUATIONS_18B.loc[SITUATIONS_18B['Situation_Row'].isin(eval_situations)]
    outer_eval_start = eval_registry['Decision_Time'].min()
    check_18B(f'Fold {FOLD_18B}: outer maturity embargo', fit_registry['Label_Maturity_Time'].max() < outer_eval_start)
    split_position = int(len(fit_registry) * (1.0 - CALIBRATION_FRACTION_18B))
    calibration_start = fit_registry.iloc[split_position]['Decision_Time']
    inner_fit_registry = fit_registry.loc[(fit_registry['Decision_Time'] < calibration_start) & (fit_registry['Label_Maturity_Time'] < calibration_start)]
    calibration_registry = fit_registry.loc[fit_registry['Decision_Time'] >= calibration_start]
    inner_fit_rows = np.flatnonzero(DATA_18B['Situation_Row'].isin(inner_fit_registry['Situation_Row']).to_numpy())
    calibration_rows = np.flatnonzero(DATA_18B['Situation_Row'].isin(calibration_registry['Situation_Row']).to_numpy())
    check_18B(f'Fold {FOLD_18B}: nonempty inner partitions', len(inner_fit_rows) > 0 and len(calibration_rows) > 0 and (len(eval_rows) > 0))
    check_18B(f'Fold {FOLD_18B}: inner maturity embargo', inner_fit_registry['Label_Maturity_Time'].max() < calibration_start)
    check_18B(f'Fold {FOLD_18B}: calibration within fit', np.isin(calibration_rows, fit_rows).all())
    print('Inner fit candidates:', len(inner_fit_rows))
    print('Calibration candidates:', len(calibration_rows))
    print('Outer fit candidates:', len(fit_rows))
    print('Evaluation candidates:', len(eval_rows))
    inner_model = fit_economic_18B(inner_fit_rows, SEED_18B + FOLD_18B)
    inner_predictions = predict_economic_18B(inner_model, calibration_rows)
    inner_strategy_values = fit_strategy_value_18B(inner_fit_rows)
    original_calibration = inner_predictions.loc[inner_predictions['Is_Exact_Original_Control'].astype(bool)]
    original_calibration_result = calibration_replay_18B(original_calibration)
    median_risk = float(original_calibration['Original_Risk'].median())
    fold_policy_results = []
    original_policy = {'Fold': FOLD_18B, 'Policy_ID': 'ORIGINAL_ONLY', 'Occupancy_Weight': 0.0, 'Fill_Weight': 0.0, 'Preservation_Weight': 0.0, 'GRU_Weight': 0.0, **original_calibration_result}
    original_policy['Objective'] = calibration_objective_18B(original_calibration_result, original_calibration_result, median_risk)
    fold_policy_results.append(original_policy)
    for policy_id, policy in enumerate(POLICIES_18B, start=1):
        scored = score_candidates_18B(inner_predictions, policy, inner_strategy_values)
        selected = select_one_18B(scored)
        result = calibration_replay_18B(selected)
        record = {'Fold': FOLD_18B, 'Policy_ID': f'ECON_{policy_id:02d}', **policy, **result}
        record['Objective'] = calibration_objective_18B(result, original_calibration_result, median_risk)
        fold_policy_results.append(record)
    policy_table = pd.DataFrame(fold_policy_results).sort_values(['Objective', 'Net_Points', 'Executions', 'Policy_ID'], ascending=[False, False, False, True])
    best_policy = policy_table.iloc[0].to_dict()
    CALIBRATION_RESULTS_18B.append(policy_table)
    print('\n--- FIT-ONLY POLICY CALIBRATION ---')
    print(policy_table.head(5)[['Policy_ID', 'Net_Points', 'Executions', 'Profit_Factor', 'Objective']].to_string(index=False))
    print('\nSelected policy:', best_policy['Policy_ID'])
    eligible_gru_evidence = [x for x in PRIOR_GRU_EVIDENCE_18B if x['Maturity_Time'] < outer_eval_start]
    gru_weight = 0.0
    if eligible_gru_evidence:
        total_advantage = sum((x['GRU_Advantage'] for x in eligible_gru_evidence))
        total_count = sum((x['Opportunities'] for x in eligible_gru_evidence))
        mean_advantage = total_advantage / max(total_count, 1)
        if mean_advantage > 0:
            gru_weight = 0.5
    best_policy['GRU_Weight'] = gru_weight
    print('Frozen GRU weight:', gru_weight)
    final_model = fit_economic_18B(fit_rows, SEED_18B + 100 + FOLD_18B)
    final_strategy_values = fit_strategy_value_18B(fit_rows)
    evaluation_predictions = predict_economic_18B(final_model, eval_rows)
    if best_policy['Policy_ID'] == 'ORIGINAL_ONLY':
        chosen = evaluation_predictions.loc[evaluation_predictions['Is_Exact_Original_Control'].astype(bool)].copy()
        chosen['Economic_Score'] = chosen['Predicted_Net_Points']
    else:
        if gru_weight > 0:
            gru_adjustment = gru_adjustment_18B(evaluation_predictions, FOLD_18B)
        else:
            gru_adjustment = np.zeros(len(evaluation_predictions), dtype=np.float64)
        scored = score_candidates_18B(evaluation_predictions, best_policy, final_strategy_values, gru_adjustment)
        chosen = select_one_18B(scored)
    expected_signals = set(DATA_18B.iloc[eval_rows]['Signal_ID'])
    check_18B(f'Fold {FOLD_18B}: opportunity preservation', set(chosen['Signal_ID']) == expected_signals)
    check_18B(f'Fold {FOLD_18B}: one setup per signal', chosen['Signal_ID'].is_unique)
    chosen_rows = chosen['Candidate_Row_18B'].to_numpy(dtype=np.int64)
    full_selected = DATA_18B.iloc[chosen_rows].copy().reset_index(drop=True)
    prediction_columns = ['Predicted_Net_Points', 'Predicted_Fill', 'Predicted_Occupied_Minutes', 'Predicted_Paired_Advantage', 'Predicted_Lost_Winner', 'Predicted_Stop_Correction', 'Economic_Score']
    for column in prediction_columns:
        full_selected[column] = chosen[column].to_numpy(copy=True)
    full_selected['Fold'] = FOLD_18B
    full_selected['Arm'] = 'FINAL_ECONOMIC_SETUP'
    full_selected['Selected_Policy'] = best_policy['Policy_ID']
    full_selected['GRU_Weight'] = gru_weight
    full_selected['Alternative_Selected'] = ~full_selected['Is_Exact_Original_Control'].astype(bool)
    full_selected['Evaluation_Outcome_Used'] = False
    full_selected['Additional_NO_TRADE_Gate'] = False
    full_selected['DL_Direction_Override'] = False
    full_selected['Trade_Authorized'] = False
    FINAL_SELECTIONS_18B.append(full_selected)
    model_path = RESULT_DIR_18B / f'Fold_{FOLD_18B}_Final_Economic_Estimator.joblib'
    joblib.dump({'Model': final_model, 'Feature_Names': ECONOMIC_FEATURE_NAMES_18B, 'Policy': best_policy, 'Strategy_Values': final_strategy_values, 'Fit_Situation_Indices': fit_situations, 'Evaluation_Situation_Indices': eval_situations, 'Inner_Fit_End': inner_fit_registry['Decision_Time'].max(), 'Calibration_Start': calibration_start, 'Outer_Evaluation_Start': outer_eval_start, 'Evaluation_Outcomes_Used': False, 'Original_Models_Modified': False, 'Trade_Authorized': False}, model_path, compress=3)
    SAVED_18B.append(model_path)
    FOLD_MODELS_18B.append({'Fold': FOLD_18B, 'Policy': best_policy['Policy_ID'], 'GRU_Weight': gru_weight, 'Model_Path': str(model_path)})
    FOLD_SUMMARIES_18B.append({'Fold': FOLD_18B, 'Opportunities': len(full_selected), 'Customized_Setups': int(full_selected['Alternative_Selected'].sum()), 'Original_Setups_Retained': int(full_selected['Is_Exact_Original_Control'].sum()), 'Selected_Policy': best_policy['Policy_ID'], 'GRU_Weight': gru_weight, 'Calibration_Net_Points': best_policy['Net_Points'], 'Calibration_Executions': best_policy['Executions'], 'Mean_Predicted_Net_Points': full_selected['Predicted_Net_Points'].mean(), 'Mean_Predicted_Fill': full_selected['Predicted_Fill'].mean(), 'Mean_Predicted_Occupancy': full_selected['Predicted_Occupied_Minutes'].mean(), 'Mean_Risk': full_selected['Candidate_Risk_Points'].mean(), 'Mean_Reward': full_selected['Candidate_Reward_Points'].mean()})
    previous_fold = PREVIOUS_18B.loc[PREVIOUS_18B['Fold'].eq(FOLD_18B)]
    previous_stat = previous_fold.loc[previous_fold['Arm'].eq('STATISTICAL_SETUP')]
    previous_gru = previous_fold.loc[previous_fold['Arm'].eq('GRU_ASSISTED_SETUP')]
    candidate_to_row = DATA_18B.set_index('Candidate_ID')['Candidate_Row_18B']
    stat_rows = previous_stat['Candidate_ID'].map(candidate_to_row).to_numpy(dtype=np.int64)
    gru_rows = previous_gru['Candidate_ID'].map(candidate_to_row).to_numpy(dtype=np.int64)
    stat_result = calibration_replay_18B(DATA_18B.iloc[stat_rows])
    gru_result = calibration_replay_18B(DATA_18B.iloc[gru_rows])
    maturity = eval_registry['Label_Maturity_Time'].max()
    PRIOR_GRU_EVIDENCE_18B.append({'Fold': FOLD_18B, 'Maturity_Time': maturity, 'GRU_Advantage': gru_result['Net_Points'] - stat_result['Net_Points'], 'Opportunities': len(previous_gru)})
    print(f'\nFold {FOLD_18B} completed:', len(full_selected), 'opportunities')
    del inner_model
    del final_model
    del inner_predictions
    del evaluation_predictions
    gc.collect()
FINAL_18B = pd.concat(FINAL_SELECTIONS_18B, ignore_index=True)
FINAL_18B = FINAL_18B.sort_values(['Decision_Time', 'Signal_ID']).reset_index(drop=True)
CALIBRATION_18B = pd.concat(CALIBRATION_RESULTS_18B, ignore_index=True)
SUMMARY_18B = pd.DataFrame(FOLD_SUMMARIES_18B)
check_18B('Final opportunity population', len(FINAL_18B) == 323)
check_18B('Unique final opportunity identities', FINAL_18B['Signal_ID'].is_unique)
check_18B('Final TRAIN-only selection', FINAL_18B['Partition'].eq('TRAIN').all())
check_18B('Final original risk cap', (FINAL_18B['Candidate_Risk_Points'] <= FINAL_18B['Original_Risk'] + 1e-06).all())
check_18B('No evaluation outcome used in selection', not FINAL_18B['Evaluation_Outcome_Used'].astype(bool).any())
check_18B('No additional NO_TRADE gate', not FINAL_18B['Additional_NO_TRADE_Gate'].astype(bool).any())
check_18B('No DL direction override', not FINAL_18B['DL_Direction_Override'].astype(bool).any())
check_18B('No production trade authorized', not FINAL_18B['Trade_Authorized'].astype(bool).any())
REFERENCE_18B = DATA_18B.loc[DATA_18B['Is_Exact_Original_Control'].astype(bool), ['Signal_ID', 'Original_Direction', 'Strategy']]
direction_audit = FINAL_18B.merge(REFERENCE_18B, on='Signal_ID', suffixes=('', '_Reference'), validate='one_to_one')
check_18B('Original ML direction preserved', direction_audit['Original_Direction'].eq(direction_audit['Original_Direction_Reference']).all())
check_18B('Original strategy preserved', direction_audit['Strategy'].eq(direction_audit['Strategy_Reference']).all())
COMBINED_18B = pd.concat([PREVIOUS_18B.copy(), FINAL_18B.copy()], ignore_index=True, sort=False)
check_18B('Four research arms', set(COMBINED_18B['Arm']) == set(ARMS_18B))
check_18B('Equal opportunities across four arms', COMBINED_18B.groupby('Arm')['Signal_ID'].nunique().eq(323).all())
check_18B('Unique arm-signal identities', not COMBINED_18B.duplicated(['Arm', 'Signal_ID']).any())
check_18B('Complete four-arm population', len(COMBINED_18B) == 1292)
original_signal_set = set(PREVIOUS_18B.loc[PREVIOUS_18B['Arm'].eq('ORIGINAL_CONTROL'), 'Signal_ID'])
check_18B('Identical original signal population', set(FINAL_18B['Signal_ID']) == original_signal_set)
FINAL_18B['Final_Stop_ATR'] = FINAL_18B['Candidate_Risk_Points'] / FINAL_18B['Reference_ATR15']
FINAL_18B['Final_Target_ATR'] = FINAL_18B['Candidate_Reward_Points'] / FINAL_18B['Reference_ATR15']
FINAL_18B['Final_Gross_RR'] = FINAL_18B['Candidate_Reward_Points'] / FINAL_18B['Candidate_Risk_Points']
FINAL_18B['Reward_300_Plus'] = FINAL_18B['Candidate_Reward_Points'] >= 300
STRATEGY_SUMMARY_18B = FINAL_18B.groupby('Strategy').agg(Opportunities=('Signal_ID', 'size'), Customized_Setups=('Alternative_Selected', 'sum'), Original_Retained=('Is_Exact_Original_Control', 'sum'), Mean_Predicted_Net_Points=('Predicted_Net_Points', 'mean'), Mean_Predicted_Fill=('Predicted_Fill', 'mean'), Mean_Predicted_Occupancy=('Predicted_Occupied_Minutes', 'mean'), Mean_Risk=('Candidate_Risk_Points', 'mean'), Mean_Reward=('Candidate_Reward_Points', 'mean'), Cover_Enabled_Pct=('Cover_Enabled', lambda x: 100 * x.astype(float).mean())).reset_index()
print('\n' + '=' * 72)
print('FINAL FOLD-WISE SETUP SUMMARY')
print('=' * 72)
print(SUMMARY_18B.round(4).to_string(index=False))
print('\n--- STRATEGY-SPECIFIC SETUP SUMMARY ---')
print(STRATEGY_SUMMARY_18B.round(4).to_string(index=False))
print('\n--- FINAL GEOMETRY DIAGNOSTICS ---')
print('Original setups retained:', int(FINAL_18B['Is_Exact_Original_Control'].sum()))
print('Customized setups:', int(FINAL_18B['Alternative_Selected'].sum()))
print('Mean predicted fill:', round(FINAL_18B['Predicted_Fill'].mean(), 4))
print('Mean predicted occupancy:', round(FINAL_18B['Predicted_Occupied_Minutes'].mean(), 2))
print('Mean risk points:', round(FINAL_18B['Candidate_Risk_Points'].mean(), 2))
print('Mean reward points:', round(FINAL_18B['Candidate_Reward_Points'].mean(), 2))
print('Median gross RR:', round(FINAL_18B['Final_Gross_RR'].median(), 4))
print('Stop below 0.25 ATR:', int(FINAL_18B['Final_Stop_ATR'].lt(0.25).sum()))
print('Target above 6 ATR:', int(FINAL_18B['Final_Target_ATR'].gt(6).sum()))
print('Reward 300+ percentage:', round(100 * FINAL_18B['Reward_300_Plus'].mean(), 2))
print('Cover enabled percentage:', round(100 * FINAL_18B['Cover_Enabled'].astype(float).mean(), 2))
CONTRACT_18B = {'Cell': '18B', 'Purpose': 'Final execution-aware economic optimization', 'Original_ML_Role': 'Direction and strategy', 'DL_Role': 'Bounded setup customization assistance', 'Partition': 'TRAIN', 'Original_Opportunity_Population': 637, 'Evaluation_Opportunities_Per_Arm': 323, 'Research_Arms': ARMS_18B, 'Execution_Horizon_Minutes': 720, 'One_Active_Order_Or_Position': True, 'Original_Risk_Maximum_Planned': True, 'Reward_300_Preferred_Not_Mandatory': True, 'Fixed_RR_Required': False, 'Fixed_Minimum_Stop_Required': False, 'Fixed_Maximum_Target_Required': False, 'Dynamic_Cover': True, 'Original_Setup_Fallback': True, 'Strategy_Removal': False, 'Additional_NO_TRADE_Gate': False, 'No_Artificial_Trade_Reduction': True, 'No_Forced_Fills': True, 'DL_Direction_Override': False, 'Original_Models_Modified': False, 'Original_Strategies_Modified': False, 'Original_DL_Weights_Modified': False, 'New_Research_Estimators_Trained': 6, 'New_Neural_Networks_Trained': 0, 'Inner_Chronological_Calibration': True, 'Calibration_Fraction': CALIBRATION_FRACTION_18B, 'Label_Maturity_Embargo': True, 'GRU_Weighting': 'Earlier matured chronological evidence only', 'GRU_Weight_Fold1': 0.0, 'Policy_Weights_Predefined': True, 'Evaluation_Outcomes_Used_For_Current_Selection': False, 'Net_Labels_Already_Include_Costs': True, 'Double_Cost_Deduction': False, 'Funding_Verified': False, 'Mark_Price_Execution_Verified': False, 'Protected_Partitions_Accessed': False, 'Development_Data_Previously_Examined': True, 'Final_Unseen_Validation_Completed': False, 'Portfolio_Validation_Completed': False, 'Final_Model_Selected': False, 'Economic_Approval': False, 'Production_Integration_Authorized': False}

def save_joblib_18B(obj, filename):
    path = RESULT_DIR_18B / filename
    joblib.dump(obj, path, compress=3)
    SAVED_18B.append(path)
    return path

def save_csv_18B(df, filename):
    path = RESULT_DIR_18B / filename
    df.to_csv(path, index=False)
    SAVED_18B.append(path)
    return path

def save_json_18B(obj, filename):
    path = RESULT_DIR_18B / filename
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, default=str)
    SAVED_18B.append(path)
    return path
save_joblib_18B(FINAL_18B, 'V3_TRAIN_Final_Economic_Selected_Setups.joblib')
save_joblib_18B(COMBINED_18B, 'V3_TRAIN_Final_Four_Arm_Selected_Setups.joblib')
save_csv_18B(CALIBRATION_18B, 'Final_Economic_Policy_Calibration.csv')
save_csv_18B(SUMMARY_18B, 'Final_Economic_Fold_Summary.csv')
save_csv_18B(STRATEGY_SUMMARY_18B, 'Final_Economic_Strategy_Summary.csv')
save_json_18B(CONTRACT_18B, 'Final_Economic_Research_Contract.json')
save_json_18B(FOLD_MODELS_18B, 'Frozen_Fold_Policy_Registry.json')
TAKEAWAY_18B = {'Opportunities': len(FINAL_18B), 'Original_Setups_Retained': int(FINAL_18B['Is_Exact_Original_Control'].sum()), 'Customized_Setups': int(FINAL_18B['Alternative_Selected'].sum()), 'Mean_Predicted_Net_Points': float(FINAL_18B['Predicted_Net_Points'].mean()), 'Mean_Predicted_Fill': float(FINAL_18B['Predicted_Fill'].mean()), 'Mean_Predicted_Occupied_Minutes': float(FINAL_18B['Predicted_Occupied_Minutes'].mean()), 'Mean_Risk_Points': float(FINAL_18B['Candidate_Risk_Points'].mean()), 'Mean_Reward_Points': float(FINAL_18B['Candidate_Reward_Points'].mean()), 'Median_Gross_RR': float(FINAL_18B['Final_Gross_RR'].median()), 'Actual_Profitability_Verified': False, 'Economic_Approval': False, 'Next': 'Cell 18C — Final Four-Arm Portfolio Replay'}
save_json_18B(TAKEAWAY_18B, 'Final_Economic_Optimization_Takeaway.json')
check_18B('All validation checks passed', all((x['Passed'] for x in CHECKS_18B)))
save_csv_18B(pd.DataFrame(CHECKS_18B), 'Final_Economic_Validation_Checks.csv')
MANIFEST_18B = {'Cell18B_Passed': True, 'Run_ID': RUN_ID_18B, 'Run_Directory': str(RESULT_DIR_18B.relative_to(PROJECT_ROOT_18B)), 'Validation_Checks': len(CHECKS_18B), 'Final_Optimization_Completed': True, 'Portfolio_Validation_Completed': False, 'Stage5_Completed': False, 'Final_Model_Selected': False, 'Economic_Approval': False, 'Production_Integration_Authorized': False, 'Original_Models_Modified': False, 'Original_Strategies_Modified': False, 'Original_DL_Weights_Modified': False, 'Research_Contract': CONTRACT_18B, 'Artifacts': [{'Path': str(path.relative_to(PROJECT_ROOT_18B)), 'SHA256': sha256_18B(path)} for path in SAVED_18B]}
MANIFEST_PATH_18B = CONFIG_DIR_18B / 'Cell18B_Checkpoint_Manifest.json'
with open(MANIFEST_PATH_18B, 'w', encoding='utf-8') as f:
    json.dump(MANIFEST_18B, f, indent=2, default=str)
RUNTIME_18B = time.perf_counter() - START_18B
print('\n' + '=' * 78)
print('CELL 18B — FINAL RESULT')
print('=' * 78)
print('Technical execution: PASSED')
print('Validation checks:', f"{sum((x['Passed'] for x in CHECKS_18B))}/{len(CHECKS_18B)}")
print('Research arms: 4')
print('Opportunities per arm: 323')
print('Total selected setups: 1292')
print('Original setups retained:', TAKEAWAY_18B['Original_Setups_Retained'])
print('Customized setups:', TAKEAWAY_18B['Customized_Setups'])
print('New research estimators: 6')
print('New neural networks: 0')
print('Original ML models modified: NO')
print('Original strategies modified: NO')
print('Original DL weights modified: NO')
print('Additional NO_TRADE gate: NO')
print('DL direction override: NO')
print('Fixed risk-reward imposed: NO')
print('Original risk cap preserved: YES')
print('Opportunity population preserved: YES')
print('Fit-only policy calibration: COMPLETED')
print('Original setup fallback: ENABLED')
print('Execution-aware selection: COMPLETED')
print('Actual execution retention verified: NO')
print('Portfolio profitability verified: NO')
print('Economic approval: NO')
print('Artifacts saved:', len(SAVED_18B))
print('Runtime seconds:', round(RUNTIME_18B, 2))
print('\nNEXT: Cell 18C — Final Four-Arm Portfolio Profitability Validation.')
print('=' * 78)