import json
import time
import hashlib
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import joblib
from IPython.display import display
START_19A3 = time.perf_counter()
print('=' * 78)
print('CELL 19A.3 — EXECUTION FAILURE ANALYSIS')
print('=' * 78)
PROJECT_ROOT_19A3 = next((p for p in [Path.cwd(), *Path.cwd().parents, Path.home() / 'Delta_Exchange'] if (p / 'BTCUSD_V3_Integration').is_dir()), None)
if PROJECT_ROOT_19A3 is None:
    raise FileNotFoundError('BTCUSD V3 project directory not found.')
PROJECT_ROOT_19A3 = PROJECT_ROOT_19A3.resolve()
V3_ROOT_19A3 = PROJECT_ROOT_19A3 / 'BTCUSD_V3_Integration'
CONFIG_19A3 = V3_ROOT_19A3 / '06_Configuration'
RUN_ID_19A3 = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
RESULT_DIR_19A3 = V3_ROOT_19A3 / '04_Results' / 'Fundamental_ML_Audit' / 'Execution_Failure_Analysis' / RUN_ID_19A3
CHECKS_19A3 = []
ARTIFACTS_19A3 = []
SOURCE_HASHES_19A3 = {}

def check_19A3(name, condition):
    passed = bool(condition)
    CHECKS_19A3.append({'Check': name, 'Passed': passed})
    if not passed:
        raise AssertionError(f'[FAIL] {name}')
    print(f'[PASS] {name}')

def sha256_19A3(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def utc_19A3(values):
    return pd.to_datetime(values, utc=True, errors='raise')

def require_19A3(df, columns, name):
    check_19A3(f'{name}: DataFrame', isinstance(df, pd.DataFrame))
    missing = sorted(set(columns) - set(df.columns))
    if missing:
        raise KeyError(f'{name}: missing columns {missing}')
    check_19A3(f'{name}: schema verified', True)

def pct_19A3(numerator, denominator):
    if denominator == 0:
        return np.nan
    return 100.0 * numerator / denominator

def mean_19A3(values):
    if len(values) == 0:
        return np.nan
    return float(np.mean(values))

def profit_factor_19A3(values):
    values = np.asarray(values, dtype=float)
    positive = values[values > 0].sum()
    negative = -values[values < 0].sum()
    if negative == 0:
        return np.inf if positive > 0 else np.nan
    return float(positive / negative)

def load_manifest_19A3(cell):
    path = CONFIG_19A3 / f'Cell{cell}_Checkpoint_Manifest.json'
    check_19A3(f'Cell {cell}: manifest exists', path.is_file())
    with open(path, 'r', encoding='utf-8') as f:
        manifest = json.load(f)
    check_19A3(f'Cell {cell}: checkpoint passed', manifest.get(f'Cell{cell}_Passed') is True)
    SOURCE_HASHES_19A3[str(path)] = sha256_19A3(path)
    return manifest

def verified_path_19A3(record):
    path = Path(record['Path'])
    if not path.is_absolute():
        path = PROJECT_ROOT_19A3 / path
    path = path.resolve()
    check_19A3(f'{path.name}: inside project', path.is_relative_to(PROJECT_ROOT_19A3))
    check_19A3(f'{path.name}: exists', path.is_file())
    actual_hash = sha256_19A3(path)
    check_19A3(f'{path.name}: SHA256 verified', actual_hash == record['SHA256'])
    SOURCE_HASHES_19A3[str(path)] = actual_hash
    return path

def manifest_artifact_19A3(manifest, filename):
    matches = [record for record in manifest['Artifacts'] if Path(record['Path']).name == filename]
    check_19A3(f'{filename}: unique manifest artifact', len(matches) == 1)
    return verified_path_19A3(matches[0])
M19A1_19A3 = load_manifest_19A3('19A1')
M19A2_19A3 = load_manifest_19A3('19A2')
M18C_19A3 = load_manifest_19A3('18C')
M16C_19A3 = load_manifest_19A3('16C')
check_19A3('Independent direction audit completed', M19A2_19A3.get('Direction_Audit_Completed') is True)
check_19A3('Protected partitions remain untouched', M19A2_19A3.get('Protected_Partitions_Accessed') is False)
check_19A3('Production integration not authorized', M19A2_19A3.get('Production_Integration_Authorized') is False)
RECOVERY_PATH_19A3 = manifest_artifact_19A3(M19A1_19A3, 'Fundamental_ML_Audit_Recovery.joblib')
RECOVERY_19A3 = joblib.load(RECOVERY_PATH_19A3)
REGISTRY_19A3 = RECOVERY_19A3['Evidence_Registry'].copy()

def recover_19A3(filename):
    matches = REGISTRY_19A3.loc[REGISTRY_19A3['Filename'].eq(filename)]
    check_19A3(f'{filename}: unique evidence record', len(matches) == 1)
    path = verified_path_19A3(matches.iloc[0].to_dict())
    return joblib.load(path)
PRIMARY_19A3 = joblib.load(manifest_artifact_19A3(M19A2_19A3, 'V3_TRAIN_Primary_Direction_Evidence.joblib'))
ORIGINAL_19A3 = recover_19A3('V3_TRAIN_Original_Arm_Inputs.joblib')
REPLAY_19A3 = recover_19A3('V3_TRAIN_Verified_Replay_Results.joblib')
MARKET_19A3 = recover_19A3('V3_TRAIN_Market_Candles.joblib')
WINDOWS_19A3 = recover_19A3('V3_TRAIN_Execution_Windows_LABEL_ONLY.joblib')
DYNAMIC_19A3 = recover_19A3('V3_TRAIN_Dynamic_Isolated_Outcomes.joblib')
FINAL_PORTFOLIO_19A3 = recover_19A3('V3_TRAIN_Final_Four_Arm_Portfolio.joblib')
FINAL_ISOLATED_19A3 = joblib.load(manifest_artifact_19A3(M18C_19A3, 'V3_TRAIN_Final_Four_Arm_Isolated.joblib'))
COVER_COUNTERFACTUALS_19A3 = joblib.load(manifest_artifact_19A3(M18C_19A3, 'V3_TRAIN_Final_Cover_Counterfactuals.joblib'))
COVER_SUMMARY_19A3 = pd.read_csv(manifest_artifact_19A3(M18C_19A3, 'Final_Cover_Effectiveness.csv'))
print('\n--- RECOVERED EVIDENCE ---')
for name, obj in {'Independent direction': PRIMARY_19A3, 'Original setups': ORIGINAL_19A3, 'Verified replay': REPLAY_19A3, 'Market candles': MARKET_19A3, 'Dynamic isolated outcomes': DYNAMIC_19A3, 'Final portfolio': FINAL_PORTFOLIO_19A3, 'Final isolated': FINAL_ISOLATED_19A3, 'Cover counterfactuals': COVER_COUNTERFACTUALS_19A3}.items():
    print(f'{name}: {obj.shape}')
require_19A3(PRIMARY_19A3, ['Signal_ID', 'Decision_Time', 'Source', 'Prediction', 'Strategy', 'Partition', 'First_Touch_Direction', 'First_Touch_Correct', 'First_Touch_Wrong', 'Closing_Direction_Correct', 'Direction_Evidence', 'Net_Close_Proxy_Points', 'MFE_Points', 'MAE_Points'], 'Independent direction evidence')
require_19A3(ORIGINAL_19A3, ['Signal_ID', 'Decision_Time', 'Original_Direction', 'Original_Entry', 'Original_Stop', 'Original_Target', 'Original_Risk', 'Strategy', 'Partition', 'Partition_Boundary'], 'Original setups')
require_19A3(REPLAY_19A3, ['Signal_ID', 'Partition', 'Arm', 'Direction', 'Decision_Time', 'Outcome', 'Reason', 'Filled', 'Fill_Price', 'Fill_Time', 'Exit_Price', 'Exit_Time', 'Release_Time', 'Original_Risk', 'Gross_Points', 'Total_Cost_Points', 'Net_Points', 'Net_R'], 'Verified replay')
require_19A3(DYNAMIC_19A3, ['Candidate_ID', 'Signal_ID', 'Partition', 'Direction', 'Filled', 'Outcome', 'Gross_Points', 'Total_Cost_Points', 'Net_Points'], 'Dynamic outcomes')
for name, df in {'Direction': PRIMARY_19A3, 'Original': ORIGINAL_19A3, 'Replay': REPLAY_19A3, 'Dynamic': DYNAMIC_19A3, 'Final portfolio': FINAL_PORTFOLIO_19A3, 'Final isolated': FINAL_ISOLATED_19A3}.items():
    check_19A3(f'{name}: TRAIN only', df['Partition'].eq('TRAIN').all())
for df in [PRIMARY_19A3, ORIGINAL_19A3, REPLAY_19A3, FINAL_PORTFOLIO_19A3, FINAL_ISOLATED_19A3]:
    df['Decision_Time'] = utc_19A3(df['Decision_Time'])
for column in ['Fill_Time', 'Exit_Time', 'Release_Time']:
    REPLAY_19A3[column] = utc_19A3(REPLAY_19A3[column])
ORIGINAL_19A3['Partition_Boundary'] = utc_19A3(ORIGINAL_19A3['Partition_Boundary'])
for column in ['Open_Time', 'Close_Time']:
    MARKET_19A3[column] = utc_19A3(MARKET_19A3[column])
BOUNDARY_19A3 = ORIGINAL_19A3['Partition_Boundary'].max()
check_19A3('Market data remains within TRAIN boundary', MARKET_19A3['Close_Time'].max() <= BOUNDARY_19A3)
print('\n--- VERIFIED REPLAY ARM REGISTRY ---')
display(REPLAY_19A3.groupby('Arm').agg(Opportunities=('Signal_ID', 'size'), Executions=('Filled', 'sum'), Net_Points=('Net_Points', 'sum')).reset_index())
ORIGINAL_ARM_MATCHES_19A3 = [arm for arm in REPLAY_19A3['Arm'].unique() if str(arm).upper() in ['ORIGINAL', 'ORIGINAL_CONTROL', 'ORIGINAL_SETUP', 'ORIGINAL_ARM', 'ORIGINAL_BASELINE']]
check_19A3('Unique original replay arm identified', len(ORIGINAL_ARM_MATCHES_19A3) == 1)
ORIGINAL_ARM_19A3 = ORIGINAL_ARM_MATCHES_19A3[0]
BASE_REPLAY_19A3 = REPLAY_19A3.loc[REPLAY_19A3['Arm'].eq(ORIGINAL_ARM_19A3)].copy()
BASE_DIRECTION_19A3 = PRIMARY_19A3.loc[PRIMARY_19A3['Source'].eq('ORIGINAL_STRATEGY')].copy()
check_19A3('637 original replay opportunities', len(BASE_REPLAY_19A3) == 637)
check_19A3('637 independent original direction observations', len(BASE_DIRECTION_19A3) == 637)
check_19A3('Unique original replay signal IDs', BASE_REPLAY_19A3['Signal_ID'].is_unique)
check_19A3('Unique original direction signal IDs', BASE_DIRECTION_19A3['Signal_ID'].is_unique)
check_19A3('Identical signal population', set(BASE_REPLAY_19A3['Signal_ID']) == set(BASE_DIRECTION_19A3['Signal_ID']) == set(ORIGINAL_19A3['Signal_ID']))
check_19A3('Verified replay accounting parity', np.allclose(BASE_REPLAY_19A3['Gross_Points'] - BASE_REPLAY_19A3['Total_Cost_Points'], BASE_REPLAY_19A3['Net_Points'], atol=1e-06, rtol=1e-09))
CONTRACT_19A3 = {'Cell': '19A3', 'Partition': 'TRAIN', 'Original_Opportunities': 637, 'Direction_Reference': 'Cell19A2', 'Primary_Barrier_Points': 300, 'Primary_Horizon_Bars': 48, 'Execution_Reference': 'Cell09A verified replay', 'Stop_Recovery_Observation': 'Only candles opening at or after the recorded stop exit time', 'Entry_Miss_Observation': 'Only candles after recorded order resolution time', 'Recovery_Deadline': 'Original decision time plus 48 bars', 'Same_Exit_Candle_Recovery_Credited': False, 'Dynamic_Candidate_Best_Result': 'Hindsight feasibility bound only', 'Portfolio_And_Isolated_Results_Separated': True, 'Direction_Diagnostics_Are_Trading_Rules': False, 'Causal_Root_Cause_Proven': False, 'Original_Models_Modified': False, 'Original_Strategies_Modified': False, 'Original_DL_Weights_Modified': False, 'New_Models_Trained': 0, 'Parameters_Changed': False, 'Additional_NO_TRADE_Gate': False, 'Protected_Partitions_Accessed': False, 'Funding_Verified': False, 'Mark_Price_Execution_Verified': False, 'Economic_Approval': False, 'Production_Integration_Authorized': False}
RESULT_DIR_19A3.mkdir(parents=True, exist_ok=False)

def save_json_19A3(obj, filename):
    path = RESULT_DIR_19A3 / filename
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, default=str, allow_nan=False)
    ARTIFACTS_19A3.append(path)

def save_csv_19A3(df, filename):
    path = RESULT_DIR_19A3 / filename
    df.to_csv(path, index=False)
    ARTIFACTS_19A3.append(path)

def save_joblib_19A3(obj, filename):
    path = RESULT_DIR_19A3 / filename
    joblib.dump(obj, path)
    ARTIFACTS_19A3.append(path)
save_json_19A3(CONTRACT_19A3, 'Execution_Failure_Audit_Contract.json')
DIRECTION_COLUMNS_19A3 = ['Signal_ID', 'Decision_Time', 'Prediction', 'Strategy', 'First_Touch_Direction', 'First_Touch_Correct', 'First_Touch_Wrong', 'Closing_Direction_Correct', 'Direction_Evidence', 'Net_Close_Proxy_Points', 'MFE_Points', 'MAE_Points']
AUDIT_19A3 = BASE_REPLAY_19A3.merge(BASE_DIRECTION_19A3[DIRECTION_COLUMNS_19A3], on=['Signal_ID', 'Decision_Time'], how='inner', validate='one_to_one')
AUDIT_19A3 = AUDIT_19A3.merge(ORIGINAL_19A3[['Signal_ID', 'Original_Direction', 'Original_Entry', 'Original_Stop', 'Original_Target', 'Partition_Boundary']].rename(columns={'Original_Stop': 'Setup_Stop', 'Original_Target': 'Setup_Target'}), on='Signal_ID', how='inner', validate='one_to_one')
check_19A3('637 matched direction-execution observations', len(AUDIT_19A3) == 637)
check_19A3('Original direction parity', AUDIT_19A3['Direction'].eq(AUDIT_19A3['Prediction']).all() and AUDIT_19A3['Direction'].eq(AUDIT_19A3['Original_Direction']).all())
check_19A3('No missing execution outcomes', AUDIT_19A3['Outcome'].notna().all())
AUDIT_19A3['Outcome_Normalized'] = AUDIT_19A3['Outcome'].astype(str).str.upper()
AUDIT_19A3['Reason_Normalized'] = AUDIT_19A3['Reason'].fillna('').astype(str).str.upper()
print('\n--- ORIGINAL OUTCOME REGISTRY ---')
display(AUDIT_19A3.groupby(['Outcome', 'Reason'], dropna=False).agg(Opportunities=('Signal_ID', 'size'), Executions=('Filled', 'sum'), Net_Points=('Net_Points', 'sum')).reset_index())
AUDIT_19A3['Executed'] = AUDIT_19A3['Filled'].eq(True)
AUDIT_19A3['Blocked'] = ~AUDIT_19A3['Executed'] & (AUDIT_19A3['Outcome_Normalized'].str.contains('BLOCK|BUSY', regex=True) | AUDIT_19A3['Reason_Normalized'].str.contains('BLOCK|BUSY|OCCUPIED|ACTIVE_ORDER|ACTIVE_POSITION', regex=True))
AUDIT_19A3['Not_Filled'] = ~AUDIT_19A3['Executed'] & ~AUDIT_19A3['Blocked']
AUDIT_19A3['Net_Winner'] = AUDIT_19A3['Executed'] & AUDIT_19A3['Net_Points'].gt(0)
AUDIT_19A3['Net_Loser'] = AUDIT_19A3['Executed'] & AUDIT_19A3['Net_Points'].lt(0)
AUDIT_19A3['Net_Zero'] = AUDIT_19A3['Executed'] & AUDIT_19A3['Net_Points'].eq(0)
AUDIT_19A3['Stop_Exit'] = AUDIT_19A3['Executed'] & AUDIT_19A3['Outcome_Normalized'].isin(['STOP', 'SL', 'STOP_LOSS', 'STOP_HIT'])
AUDIT_19A3['Target_Exit'] = AUDIT_19A3['Executed'] & AUDIT_19A3['Outcome_Normalized'].isin(['TARGET', 'TP', 'TARGET_HIT', 'TAKE_PROFIT'])
AUDIT_19A3['Timeout_Exit'] = AUDIT_19A3['Executed'] & AUDIT_19A3['Outcome_Normalized'].isin(['TIMEOUT', 'TIME_EXIT', 'TIME_LIMIT'])
AUDIT_19A3['Cost_Converted_Loss'] = AUDIT_19A3['Executed'] & AUDIT_19A3['Gross_Points'].gt(0) & AUDIT_19A3['Net_Points'].lt(0)
AUDIT_19A3['Gross_Nonpositive_Execution'] = AUDIT_19A3['Executed'] & AUDIT_19A3['Gross_Points'].le(0)
check_19A3('Execution population reconciles', int(AUDIT_19A3['Executed'].sum()) + int(AUDIT_19A3['Blocked'].sum()) + int(AUDIT_19A3['Not_Filled'].sum()) == 637)
check_19A3('Executed result classifications reconcile', int(AUDIT_19A3['Net_Winner'].sum()) + int(AUDIT_19A3['Net_Loser'].sum()) + int(AUDIT_19A3['Net_Zero'].sum()) == int(AUDIT_19A3['Executed'].sum()))
check_19A3('Original verified execution count preserved', int(AUDIT_19A3['Executed'].sum()) == 254)
check_19A3('Original verified stop count preserved', int(AUDIT_19A3['Stop_Exit'].sum()) == 87)
check_19A3('Original verified target count preserved', int(AUDIT_19A3['Target_Exit'].sum()) == 163)
check_19A3('Original verified timeout count preserved', int(AUDIT_19A3['Timeout_Exit'].sum()) == 4)
check_19A3('Nonexecuted opportunities have zero net points', AUDIT_19A3.loc[~AUDIT_19A3['Executed'], 'Net_Points'].eq(0).all())
EXECUTED_19A3 = AUDIT_19A3.loc[AUDIT_19A3['Executed']]
BASE_SUMMARY_19A3 = pd.DataFrame([{'Opportunities': len(AUDIT_19A3), 'Executions': len(EXECUTED_19A3), 'Blocked': int(AUDIT_19A3['Blocked'].sum()), 'Not_Filled': int(AUDIT_19A3['Not_Filled'].sum()), 'Net_Winners': int(AUDIT_19A3['Net_Winner'].sum()), 'Net_Losers': int(AUDIT_19A3['Net_Loser'].sum()), 'Net_Zero': int(AUDIT_19A3['Net_Zero'].sum()), 'Stop_Exits': int(AUDIT_19A3['Stop_Exit'].sum()), 'Target_Exits': int(AUDIT_19A3['Target_Exit'].sum()), 'Timeout_Exits': int(AUDIT_19A3['Timeout_Exit'].sum()), 'Gross_Points': float(AUDIT_19A3['Gross_Points'].sum()), 'Cost_Points': float(AUDIT_19A3['Total_Cost_Points'].sum()), 'Net_Points': float(AUDIT_19A3['Net_Points'].sum()), 'Net_R': float(AUDIT_19A3['Net_R'].sum()), 'Profit_Factor_Points': profit_factor_19A3(EXECUTED_19A3['Net_Points']), 'Profit_Factor_R': profit_factor_19A3(EXECUTED_19A3['Net_R']), 'Win_Rate_Pct': pct_19A3(AUDIT_19A3['Net_Winner'].sum(), len(EXECUTED_19A3))}])
print('\n' + '=' * 78)
print('A. ORIGINAL EXECUTION SUMMARY')
print('=' * 78)
display(BASE_SUMMARY_19A3.T.round(4))
AUDIT_19A3['Execution_Class'] = np.select([AUDIT_19A3['Net_Winner'], AUDIT_19A3['Net_Loser'], AUDIT_19A3['Net_Zero'], AUDIT_19A3['Blocked'], AUDIT_19A3['Not_Filled']], ['NET_WINNER', 'NET_LOSER', 'NET_ZERO', 'BLOCKED', 'NOT_FILLED'], default='UNCLASSIFIED')
check_19A3('All execution outcomes classified', not AUDIT_19A3['Execution_Class'].eq('UNCLASSIFIED').any())
DIRECTION_EXECUTION_MATRIX_19A3 = pd.crosstab(AUDIT_19A3['Direction_Evidence'], AUDIT_19A3['Execution_Class']).reset_index()
DIRECTION_EXECUTION_ECONOMICS_19A3 = AUDIT_19A3.groupby('Direction_Evidence').agg(Opportunities=('Signal_ID', 'size'), Executions=('Executed', 'sum'), Net_Winners=('Net_Winner', 'sum'), Net_Losers=('Net_Loser', 'sum'), Stop_Exits=('Stop_Exit', 'sum'), Gross_Points=('Gross_Points', 'sum'), Cost_Points=('Total_Cost_Points', 'sum'), Net_Points=('Net_Points', 'sum'), Net_R=('Net_R', 'sum')).reset_index()
print('\n' + '=' * 78)
print('B. DIRECTION VS EXECUTION')
print('=' * 78)
display(DIRECTION_EXECUTION_MATRIX_19A3)
display(DIRECTION_EXECUTION_ECONOMICS_19A3.round(4))

def subsequent_window_19A3(signal_id, decision_time, event_time, partition_boundary):
    if pd.isna(event_time):
        return None
    deadline = min(decision_time + pd.Timedelta(hours=12), partition_boundary)
    if event_time > deadline:
        raise AssertionError(f'Resolution beyond deadline: {signal_id}')
    window = WINDOWS_19A3[signal_id].copy()
    window['Open_Time'] = utc_19A3(window['Open_Time'])
    window['Close_Time'] = utc_19A3(window['Close_Time'])
    if len(window) != 48:
        raise AssertionError(f'Invalid window size: {signal_id}')
    expected_close = pd.date_range(decision_time + pd.Timedelta(minutes=15), periods=48, freq='15min').as_unit('ns')
    actual_close = pd.DatetimeIndex(window['Close_Time']).as_unit('ns')
    if not actual_close.equals(expected_close):
        raise AssertionError(f'Timestamp mismatch: {signal_id}')
    return window.loc[window['Open_Time'].ge(event_time) & window['Close_Time'].le(deadline)].copy()

def favourable_move_19A3(window, direction, reference):
    if window is None or len(window) == 0:
        return np.nan
    if direction == 'BUY':
        return max(0.0, float(window['High'].max()) - reference)
    return max(0.0, reference - float(window['Low'].min()))

def level_touched_19A3(window, direction, level):
    if window is None or len(window) == 0:
        return False
    if direction == 'BUY':
        return bool(window['High'].ge(level).any())
    return bool(window['Low'].le(level).any())
STOP_ROWS_19A3 = []
for row in AUDIT_19A3.loc[AUDIT_19A3['Stop_Exit']].itertuples(index=False):
    window = subsequent_window_19A3(row.Signal_ID, row.Decision_Time, row.Exit_Time, row.Partition_Boundary)
    sign = 1.0 if row.Direction == 'BUY' else -1.0
    recovery_300_level = float(row.Fill_Price) + sign * 300
    recovery_entry = level_touched_19A3(window, row.Direction, float(row.Fill_Price))
    recovery_target = level_touched_19A3(window, row.Direction, float(row.Setup_Target))
    recovery_300 = level_touched_19A3(window, row.Direction, recovery_300_level)
    STOP_ROWS_19A3.append({'Signal_ID': row.Signal_ID, 'Decision_Time': row.Decision_Time, 'Strategy': row.Strategy, 'Direction': row.Direction, 'Fill_Price': row.Fill_Price, 'Stop_Exit_Price': row.Exit_Price, 'Stop_Exit_Time': row.Exit_Time, 'Original_Target': row.Setup_Target, 'Net_Points': row.Net_Points, 'Net_R': row.Net_R, 'First_Touch_Direction': row.First_Touch_Direction, 'First_Touch_Correct': row.First_Touch_Correct, 'Closing_Direction_Correct': row.Closing_Direction_Correct, 'Post_Stop_Bars': 0 if window is None else len(window), 'Post_Stop_Observation_Available': window is not None and len(window) > 0, 'Recovered_Entry': recovery_entry, 'Reached_Original_Target_After_Stop': recovery_target, 'Reached_300_From_Fill_After_Stop': recovery_300, 'Post_Stop_Favourable_Move_From_Fill': favourable_move_19A3(window, row.Direction, float(row.Fill_Price)), 'Recovery_Is_Proof_Of_Better_Stop': False, 'Label_Only': True})
STOP_AUDIT_19A3 = pd.DataFrame(STOP_ROWS_19A3)
check_19A3('All original stop exits audited', len(STOP_AUDIT_19A3) == 87)
STOP_OBSERVED_19A3 = STOP_AUDIT_19A3.loc[STOP_AUDIT_19A3['Post_Stop_Observation_Available']]
STOP_SUMMARY_19A3 = pd.DataFrame([{'Stop_Exits': len(STOP_AUDIT_19A3), 'Post_Stop_Observation_Available': len(STOP_OBSERVED_19A3), 'No_Remaining_Observation': len(STOP_AUDIT_19A3) - len(STOP_OBSERVED_19A3), 'Favourable_First': int(STOP_AUDIT_19A3['First_Touch_Correct'].sum()), 'Correct_Closing_Direction': int(STOP_AUDIT_19A3['Closing_Direction_Correct'].sum()), 'Recovered_Entry': int(STOP_OBSERVED_19A3['Recovered_Entry'].sum()), 'Recovered_Entry_Pct': pct_19A3(STOP_OBSERVED_19A3['Recovered_Entry'].sum(), len(STOP_OBSERVED_19A3)), 'Reached_Original_Target_After_Stop': int(STOP_OBSERVED_19A3['Reached_Original_Target_After_Stop'].sum()), 'Reached_300_After_Stop': int(STOP_OBSERVED_19A3['Reached_300_From_Fill_After_Stop'].sum()), 'Net_Points_Lost': float(STOP_AUDIT_19A3['Net_Points'].sum())}])
print('\n' + '=' * 78)
print('C. STOP-LOSS RECOVERY AUDIT')
print('=' * 78)
display(STOP_SUMMARY_19A3.T.round(4))
ENTRY_ROWS_19A3 = []
for row in AUDIT_19A3.loc[AUDIT_19A3['Not_Filled']].itertuples(index=False):
    window = subsequent_window_19A3(row.Signal_ID, row.Decision_Time, row.Release_Time, row.Partition_Boundary)
    sign = 1.0 if row.Direction == 'BUY' else -1.0
    target_300 = float(row.Original_Entry) + sign * 300
    ENTRY_ROWS_19A3.append({'Signal_ID': row.Signal_ID, 'Decision_Time': row.Decision_Time, 'Strategy': row.Strategy, 'Direction': row.Direction, 'Outcome': row.Outcome, 'Reason': row.Reason, 'Original_Entry': row.Original_Entry, 'Original_Target': row.Setup_Target, 'Release_Time': row.Release_Time, 'First_Touch_Correct': row.First_Touch_Correct, 'Closing_Direction_Correct': row.Closing_Direction_Correct, 'Post_Resolution_Bars': 0 if window is None else len(window), 'Post_Resolution_Observation_Available': window is not None and len(window) > 0, 'Target_Touched_After_Resolution': level_touched_19A3(window, row.Direction, float(row.Setup_Target)), '300_Point_Move_After_Resolution': level_touched_19A3(window, row.Direction, target_300), 'Post_Resolution_Favourable_Move': favourable_move_19A3(window, row.Direction, float(row.Original_Entry)), 'Proven_Missed_Profitable_Trade': False, 'Label_Only': True})
ENTRY_AUDIT_19A3 = pd.DataFrame(ENTRY_ROWS_19A3)
check_19A3('All nonblocked no-fill outcomes audited', len(ENTRY_AUDIT_19A3) == int(AUDIT_19A3['Not_Filled'].sum()))
ENTRY_SUMMARY_19A3 = ENTRY_AUDIT_19A3.groupby(['Outcome', 'Reason'], dropna=False).agg(Opportunities=('Signal_ID', 'size'), Favourable_First=('First_Touch_Correct', 'sum'), Correct_Closing_Direction=('Closing_Direction_Correct', 'sum'), Remaining_Observation=('Post_Resolution_Observation_Available', 'sum'), Target_After_Resolution=('Target_Touched_After_Resolution', 'sum'), Move_300_After_Resolution=('300_Point_Move_After_Resolution', 'sum')).reset_index()
print('\n' + '=' * 78)
print('D. ENTRY FAILURE AUDIT')
print('=' * 78)
display(ENTRY_SUMMARY_19A3)
AUDIT_19A3['Planned_Reward_Points'] = (AUDIT_19A3['Setup_Target'] - AUDIT_19A3['Original_Entry']).abs()
AUDIT_19A3['Planned_Risk_Points'] = (AUDIT_19A3['Original_Entry'] - AUDIT_19A3['Setup_Stop']).abs()
AUDIT_19A3['Planned_Gross_RR'] = AUDIT_19A3['Planned_Reward_Points'] / AUDIT_19A3['Planned_Risk_Points']
check_19A3('Positive original risk distances', AUDIT_19A3['Planned_Risk_Points'].gt(0).all())
check_19A3('Positive original reward distances', AUDIT_19A3['Planned_Reward_Points'].gt(0).all())
AUDIT_19A3['Reward_Band'] = pd.cut(AUDIT_19A3['Planned_Reward_Points'], bins=[0, 100, 200, 300, 500, 750, 1000, 1500, 2000, np.inf], include_lowest=True)
TARGET_ROWS_19A3 = []
for band, group in AUDIT_19A3.loc[AUDIT_19A3['Executed']].groupby('Reward_Band', observed=True):
    TARGET_ROWS_19A3.append({'Reward_Band': str(band), 'Executions': len(group), 'Target_Exits': int(group['Target_Exit'].sum()), 'Stop_Exits': int(group['Stop_Exit'].sum()), 'Timeout_Exits': int(group['Timeout_Exit'].sum()), 'Target_Hit_Rate_Pct': pct_19A3(group['Target_Exit'].sum(), len(group)), 'Mean_Planned_Reward': mean_19A3(group['Planned_Reward_Points']), 'Mean_Planned_Risk': mean_19A3(group['Planned_Risk_Points']), 'Gross_Points': float(group['Gross_Points'].sum()), 'Cost_Points': float(group['Total_Cost_Points'].sum()), 'Net_Points': float(group['Net_Points'].sum()), 'Net_R': float(group['Net_R'].sum())})
TARGET_SUMMARY_19A3 = pd.DataFrame(TARGET_ROWS_19A3)
TIMEOUT_AUDIT_19A3 = AUDIT_19A3.loc[AUDIT_19A3['Timeout_Exit']].copy()
print('\n' + '=' * 78)
print('E. TARGET AND TIMEOUT DIAGNOSIS')
print('=' * 78)
display(TARGET_SUMMARY_19A3.round(4))
display(TIMEOUT_AUDIT_19A3[['Signal_ID', 'Strategy', 'Direction', 'Planned_Reward_Points', 'Gross_Points', 'Total_Cost_Points', 'Net_Points', 'Direction_Evidence']].round(4))
COST_CONVERTED_19A3 = AUDIT_19A3.loc[AUDIT_19A3['Cost_Converted_Loss']].copy()
COST_SUMMARY_19A3 = pd.DataFrame([{'Executions': int(AUDIT_19A3['Executed'].sum()), 'Gross_Winners': int((AUDIT_19A3['Executed'] & AUDIT_19A3['Gross_Points'].gt(0)).sum()), 'Net_Winners': int(AUDIT_19A3['Net_Winner'].sum()), 'Gross_Profit_Converted_To_Net_Loss': len(COST_CONVERTED_19A3), 'Gross_Nonpositive_Executions': int(AUDIT_19A3['Gross_Nonpositive_Execution'].sum()), 'Gross_Points': float(AUDIT_19A3['Gross_Points'].sum()), 'Total_Cost_Points': float(AUDIT_19A3['Total_Cost_Points'].sum()), 'Net_Points': float(AUDIT_19A3['Net_Points'].sum()), 'Mean_Cost_Per_Execution': mean_19A3(AUDIT_19A3.loc[AUDIT_19A3['Executed'], 'Total_Cost_Points']), 'Cost_Converted_Loss_Points': float(COST_CONVERTED_19A3['Net_Points'].sum()), 'Positive_Without_Costs': bool(AUDIT_19A3['Gross_Points'].sum() > 0)}])
print('\n' + '=' * 78)
print('F. EXECUTION COST DIAGNOSIS')
print('=' * 78)
display(COST_SUMMARY_19A3.T.round(4))
check_19A3('Dynamic candidate IDs unique', DYNAMIC_19A3['Candidate_ID'].is_unique)
check_19A3('Dynamic evidence covers original population', set(DYNAMIC_19A3['Signal_ID']) == set(AUDIT_19A3['Signal_ID']))
DYNAMIC_DIRECTION_CHECK_19A3 = DYNAMIC_19A3[['Signal_ID', 'Direction']].drop_duplicates().merge(ORIGINAL_19A3[['Signal_ID', 'Original_Direction']], on='Signal_ID', validate='many_to_one')
check_19A3('Dynamic candidates preserve original direction', DYNAMIC_DIRECTION_CHECK_19A3['Direction'].eq(DYNAMIC_DIRECTION_CHECK_19A3['Original_Direction']).all())
DYNAMIC_EVIDENCE_19A3 = DYNAMIC_19A3[['Signal_ID', 'Candidate_ID', 'Filled', 'Net_Points']].copy()
DYNAMIC_EVIDENCE_19A3['Profitable_Fill'] = DYNAMIC_EVIDENCE_19A3['Filled'].eq(True) & DYNAMIC_EVIDENCE_19A3['Net_Points'].gt(0)
DYNAMIC_CAPACITY_19A3 = DYNAMIC_EVIDENCE_19A3.groupby('Signal_ID').agg(Tested_Candidates=('Candidate_ID', 'size'), Filled_Candidates=('Filled', 'sum'), Profitable_Candidates=('Profitable_Fill', 'sum'), Best_Hindsight_Net_Points=('Net_Points', 'max')).reset_index()
DYNAMIC_CAPACITY_19A3['Profitable_Candidate_Exists'] = DYNAMIC_CAPACITY_19A3['Profitable_Candidates'].gt(0)
DYNAMIC_CAPACITY_19A3['Profitable_Candidate_Rate_Pct'] = 100 * DYNAMIC_CAPACITY_19A3['Profitable_Candidates'] / DYNAMIC_CAPACITY_19A3['Tested_Candidates']
AUDIT_19A3 = AUDIT_19A3.merge(DYNAMIC_CAPACITY_19A3, on='Signal_ID', how='left', validate='one_to_one')
check_19A3('Dynamic feasibility evidence available for all signals', AUDIT_19A3['Tested_Candidates'].notna().all())
FEASIBILITY_ROWS_19A3 = []
for outcome, group in AUDIT_19A3.groupby('Execution_Class'):
    profitable_exists = group['Profitable_Candidate_Exists']
    FEASIBILITY_ROWS_19A3.append({'Original_Execution_Class': outcome, 'Opportunities': len(group), 'Profitable_Dynamic_Candidate_Exists': int(profitable_exists.sum()), 'No_Profitable_Dynamic_Candidate': int((~profitable_exists).sum()), 'Potential_Feasibility_Pct': pct_19A3(profitable_exists.sum(), len(group)), 'Original_Net_Points': float(group['Net_Points'].sum()), 'Mean_Profitable_Candidate_Rate_Pct': mean_19A3(group['Profitable_Candidate_Rate_Pct'])})
FEASIBILITY_SUMMARY_19A3 = pd.DataFrame(FEASIBILITY_ROWS_19A3)
print('\n' + '=' * 78)
print('G. EXISTING DYNAMIC SETUP FEASIBILITY')
print('=' * 78)
display(FEASIBILITY_SUMMARY_19A3.round(4))
print('\nWARNING: These are hindsight feasibility bounds, not achievable portfolio returns.')
ISOLATED_CONTROL_19A3 = DYNAMIC_19A3.loc[DYNAMIC_19A3['Candidate_ID'].astype(str).str.endswith('::ORIGINAL_CONTROL'), ['Signal_ID', 'Filled', 'Outcome', 'Gross_Points', 'Total_Cost_Points', 'Net_Points']].copy()
check_19A3('637 isolated original-control outcomes', len(ISOLATED_CONTROL_19A3) == 637)
check_19A3('Unique isolated original-control signals', ISOLATED_CONTROL_19A3['Signal_ID'].is_unique)
ISOLATED_CONTROL_19A3 = ISOLATED_CONTROL_19A3.rename(columns={'Filled': 'Isolated_Filled', 'Outcome': 'Isolated_Outcome', 'Gross_Points': 'Isolated_Gross_Points', 'Total_Cost_Points': 'Isolated_Cost_Points', 'Net_Points': 'Isolated_Net_Points'})
AUDIT_19A3 = AUDIT_19A3.merge(ISOLATED_CONTROL_19A3, on='Signal_ID', how='left', validate='one_to_one')
check_19A3('Original isolated evidence complete', AUDIT_19A3['Isolated_Filled'].notna().all())
BLOCKED_AUDIT_19A3 = AUDIT_19A3.loc[AUDIT_19A3['Blocked']].copy()
BLOCKED_SUMMARY_19A3 = pd.DataFrame([{'Blocked_Opportunities': len(BLOCKED_AUDIT_19A3), 'Would_Fill_In_Isolation': int(BLOCKED_AUDIT_19A3['Isolated_Filled'].sum()), 'Profitable_In_Isolation': int((BLOCKED_AUDIT_19A3['Isolated_Filled'].eq(True) & BLOCKED_AUDIT_19A3['Isolated_Net_Points'].gt(0)).sum()), 'Loss_In_Isolation': int((BLOCKED_AUDIT_19A3['Isolated_Filled'].eq(True) & BLOCKED_AUDIT_19A3['Isolated_Net_Points'].lt(0)).sum()), 'Net_Isolated_Points': float(BLOCKED_AUDIT_19A3['Isolated_Net_Points'].sum()), 'Profitable_Dynamic_Candidate_Exists': int(BLOCKED_AUDIT_19A3['Profitable_Candidate_Exists'].sum())}])
print('\n' + '=' * 78)
print('H. BLOCKED OPPORTUNITY DIAGNOSIS')
print('=' * 78)
display(BLOCKED_SUMMARY_19A3.T.round(4))

def normalize_arm_19A3(df):
    df = df.copy()
    if 'Arm' not in df.columns:
        if 'Research_Arm' in df.columns:
            df['Arm'] = df['Research_Arm']
        else:
            raise KeyError('Neither Arm nor Research_Arm exists.')
    return df
FINAL_PORTFOLIO_19A3 = normalize_arm_19A3(FINAL_PORTFOLIO_19A3)
FINAL_ISOLATED_19A3 = normalize_arm_19A3(FINAL_ISOLATED_19A3)
FINAL_ISOLATED_19A3 = FINAL_ISOLATED_19A3.copy()
ISOLATED_COLUMN_MAPPING_19A3 = {'Filled': 'Isolated_Filled', 'Outcome': 'Isolated_Outcome', 'Gross_Points': 'Isolated_Gross_Points', 'Total_Cost_Points': 'Isolated_Total_Cost_Points', 'Net_Points': 'Isolated_Net_Points'}
for target, source in ISOLATED_COLUMN_MAPPING_19A3.items():
    check_19A3(f'Isolated schema: {source} exists', source in FINAL_ISOLATED_19A3.columns)
    if target in FINAL_ISOLATED_19A3.columns:
        check_19A3(f'Isolated schema: {target} parity', FINAL_ISOLATED_19A3[target].equals(FINAL_ISOLATED_19A3[source]))
    else:
        FINAL_ISOLATED_19A3[target] = FINAL_ISOLATED_19A3[source].copy()
    check_19A3(f'Isolated schema: {target} verified', FINAL_ISOLATED_19A3[target].equals(FINAL_ISOLATED_19A3[source]))
check_19A3('Isolated execution accounting verified', np.allclose(FINAL_ISOLATED_19A3['Gross_Points'] - FINAL_ISOLATED_19A3['Total_Cost_Points'], FINAL_ISOLATED_19A3['Net_Points'], atol=1e-06, rtol=1e-09))
print('[PASS] Isolated schema compatibility completed')
for name, df in {'Final portfolio': FINAL_PORTFOLIO_19A3, 'Final isolated': FINAL_ISOLATED_19A3}.items():
    require_19A3(df, ['Signal_ID', 'Decision_Time', 'Arm', 'Filled', 'Outcome', 'Gross_Points', 'Total_Cost_Points', 'Net_Points'], name)
    check_19A3(f'{name}: 1292 rows', len(df) == 323 * 4)
    check_19A3(f'{name}: four research arms', df['Arm'].nunique() == 4)
    check_19A3(f'{name}: unique arm-signal pairs', not df.duplicated(['Arm', 'Signal_ID']).any())
    check_19A3(f'{name}: 323 opportunities per arm', df.groupby('Arm').size().eq(323).all())
check_19A3('Final isolated and portfolio keys match', set(zip(FINAL_PORTFOLIO_19A3['Arm'], FINAL_PORTFOLIO_19A3['Signal_ID'])) == set(zip(FINAL_ISOLATED_19A3['Arm'], FINAL_ISOLATED_19A3['Signal_ID'])))
FINAL_DIRECTION_19A3 = FINAL_PORTFOLIO_19A3.merge(BASE_DIRECTION_19A3[['Signal_ID', 'Decision_Time', 'Direction_Evidence', 'First_Touch_Correct', 'First_Touch_Wrong', 'Closing_Direction_Correct']], on=['Signal_ID', 'Decision_Time'], how='inner', validate='many_to_one')
check_19A3('All four-arm portfolio records linked to direction', len(FINAL_DIRECTION_19A3) == 1292)
FINAL_DIRECTION_19A3['Net_Loser'] = FINAL_DIRECTION_19A3['Filled'].eq(True) & FINAL_DIRECTION_19A3['Net_Points'].lt(0)
FINAL_DIRECTION_19A3['Net_Winner'] = FINAL_DIRECTION_19A3['Filled'].eq(True) & FINAL_DIRECTION_19A3['Net_Points'].gt(0)
FINAL_DIRECTION_SUMMARY_19A3 = FINAL_DIRECTION_19A3.groupby(['Arm', 'Direction_Evidence']).agg(Opportunities=('Signal_ID', 'size'), Executions=('Filled', 'sum'), Net_Winners=('Net_Winner', 'sum'), Net_Losers=('Net_Loser', 'sum'), Gross_Points=('Gross_Points', 'sum'), Cost_Points=('Total_Cost_Points', 'sum'), Net_Points=('Net_Points', 'sum')).reset_index()
FOUR_ARM_ROWS_19A3 = []
for arm, group in FINAL_DIRECTION_19A3.groupby('Arm'):
    executed = group.loc[group['Filled'].eq(True)]
    losers = executed.loc[executed['Net_Points'].lt(0)]
    favourable_losers = losers.loc[losers['First_Touch_Correct']]
    adverse_losers = losers.loc[losers['First_Touch_Wrong']]
    FOUR_ARM_ROWS_19A3.append({'Arm': arm, 'Opportunities': len(group), 'Executions': len(executed), 'Net_Losers': len(losers), 'Favourable_First_Losers': len(favourable_losers), 'Adverse_First_Losers': len(adverse_losers), 'Correct_Closing_Direction_Losers': int(losers['Closing_Direction_Correct'].sum()), 'Favourable_First_Loss_Points': float(favourable_losers['Net_Points'].sum()), 'Adverse_First_Loss_Points': float(adverse_losers['Net_Points'].sum()), 'Gross_Points': float(group['Gross_Points'].sum()), 'Cost_Points': float(group['Total_Cost_Points'].sum()), 'Net_Points': float(group['Net_Points'].sum())})
FOUR_ARM_SUMMARY_19A3 = pd.DataFrame(FOUR_ARM_ROWS_19A3)
print('\n' + '=' * 78)
print('I. FOUR-ARM DIRECTION-EXECUTION COMPARISON')
print('=' * 78)
display(FOUR_ARM_SUMMARY_19A3.round(4))
print('\n' + '=' * 78)
print('J. VERIFIED COVER EFFECTIVENESS')
print('=' * 78)
display(COVER_SUMMARY_19A3)
print('Recovered cover counterfactual records:', len(COVER_COUNTERFACTUALS_19A3))
print('Cover evidence belongs to the 323-opportunity four-arm comparison.')
STOP_AUDIT_19A3 = STOP_AUDIT_19A3.merge(DYNAMIC_CAPACITY_19A3, on='Signal_ID', how='left', validate='one_to_one')
STOP_AUDIT_19A3['Recovery_And_Profitable_Candidate'] = STOP_AUDIT_19A3['Reached_Original_Target_After_Stop'] & STOP_AUDIT_19A3['Profitable_Candidate_Exists']
STOP_AUDIT_19A3['Stop_Evidence_Class'] = np.select([STOP_AUDIT_19A3['Recovery_And_Profitable_Candidate'], STOP_AUDIT_19A3['Profitable_Candidate_Exists'], STOP_AUDIT_19A3['Reached_Original_Target_After_Stop']], ['RECOVERY_AND_FEASIBLE_ALTERNATIVE', 'FEASIBLE_ALTERNATIVE_ONLY', 'RECOVERY_WITHOUT_PROFITABLE_CANDIDATE'], default='NO_POSITIVE_EVIDENCE_IN_TESTED_SET')
STOP_FEASIBILITY_19A3 = STOP_AUDIT_19A3.groupby('Stop_Evidence_Class').agg(Stop_Exits=('Signal_ID', 'size'), Net_Points=('Net_Points', 'sum'), Recovered_Entry=('Recovered_Entry', 'sum'), Reached_Target_After_Stop=('Reached_Original_Target_After_Stop', 'sum')).reset_index()
print('\n' + '=' * 78)
print('K. STOP RECOVERY VS TESTED SETUP FEASIBILITY')
print('=' * 78)
display(STOP_FEASIBILITY_19A3.round(4))

def loss_evidence_19A3(row):
    if not row.Net_Loser:
        return 'NOT_A_NET_LOSS'
    if row.Cost_Converted_Loss:
        return 'COST_CONVERTED_GROSS_WINNER'
    if row.First_Touch_Correct:
        return 'FAVOURABLE_FIRST_EXECUTION_LOSS'
    if row.First_Touch_Wrong:
        if row.Closing_Direction_Correct:
            return 'ADVERSE_FIRST_LATER_RECOVERY_LOSS'
        return 'ADVERSE_FIRST_NO_CORRECT_CLOSE_LOSS'
    return 'UNRESOLVED_DIRECTION_EXECUTION_LOSS'
AUDIT_19A3['Loss_Evidence_Class'] = [loss_evidence_19A3(row) for row in AUDIT_19A3.itertuples(index=False)]
LOSS_AUDIT_19A3 = AUDIT_19A3.loc[AUDIT_19A3['Net_Loser']].copy()
LOSS_SUMMARY_19A3 = LOSS_AUDIT_19A3.groupby('Loss_Evidence_Class').agg(Loss_Trades=('Signal_ID', 'size'), Stop_Exits=('Stop_Exit', 'sum'), Profitable_Candidate_Exists=('Profitable_Candidate_Exists', 'sum'), Gross_Points=('Gross_Points', 'sum'), Cost_Points=('Total_Cost_Points', 'sum'), Net_Loss_Points=('Net_Points', 'sum'), Net_Loss_R=('Net_R', 'sum')).reset_index()
TOTAL_LOSS_POINTS_19A3 = float(LOSS_AUDIT_19A3['Net_Points'].sum())
LOSS_SUMMARY_19A3['Loss_Trade_Share_Pct'] = 100 * LOSS_SUMMARY_19A3['Loss_Trades'] / len(LOSS_AUDIT_19A3)
LOSS_SUMMARY_19A3['Loss_Points_Share_Pct'] = 100 * LOSS_SUMMARY_19A3['Net_Loss_Points'] / TOTAL_LOSS_POINTS_19A3
check_19A3('Exclusive loss counts reconcile', LOSS_SUMMARY_19A3['Loss_Trades'].sum() == len(LOSS_AUDIT_19A3))
check_19A3('Exclusive loss points reconcile', np.isclose(LOSS_SUMMARY_19A3['Net_Loss_Points'].sum(), TOTAL_LOSS_POINTS_19A3))
check_19A3('Loss contribution shares reconcile', np.isclose(LOSS_SUMMARY_19A3['Loss_Points_Share_Pct'].sum(), 100.0))
print('\n' + '=' * 78)
print('L. CONSOLIDATED LOSS EVIDENCE')
print('=' * 78)
display(LOSS_SUMMARY_19A3.sort_values('Net_Loss_Points').round(4))
STRATEGY_EXECUTION_19A3 = AUDIT_19A3.groupby('Strategy').agg(Opportunities=('Signal_ID', 'size'), Executions=('Executed', 'sum'), Net_Winners=('Net_Winner', 'sum'), Net_Losers=('Net_Loser', 'sum'), Stops=('Stop_Exit', 'sum'), Targets=('Target_Exit', 'sum'), Timeouts=('Timeout_Exit', 'sum'), Blocked=('Blocked', 'sum'), Not_Filled=('Not_Filled', 'sum'), Favourable_First=('First_Touch_Correct', 'sum'), Adverse_First=('First_Touch_Wrong', 'sum'), Profitable_Dynamic_Candidate_Exists=('Profitable_Candidate_Exists', 'sum'), Cost_Converted_Losses=('Cost_Converted_Loss', 'sum'), Gross_Points=('Gross_Points', 'sum'), Cost_Points=('Total_Cost_Points', 'sum'), Net_Points=('Net_Points', 'sum'), Net_R=('Net_R', 'sum')).reset_index()
check_19A3('Five original strategies preserved', STRATEGY_EXECUTION_19A3['Strategy'].nunique() == 5)
check_19A3('Strategy opportunity counts reconcile', STRATEGY_EXECUTION_19A3['Opportunities'].sum() == 637)
print('\n' + '=' * 78)
print('M. PRELIMINARY STRATEGY EXECUTION EVIDENCE')
print('=' * 78)
display(STRATEGY_EXECUTION_19A3.round(4))
TAKEAWAY_19A3 = {'Execution_Audit_Completed': True, 'Original_Opportunities': 637, 'Original_Executions': int(AUDIT_19A3['Executed'].sum()), 'Original_Net_Winners': int(AUDIT_19A3['Net_Winner'].sum()), 'Original_Net_Losers': int(AUDIT_19A3['Net_Loser'].sum()), 'Original_Stop_Exits': int(AUDIT_19A3['Stop_Exit'].sum()), 'Original_Target_Exits': int(AUDIT_19A3['Target_Exit'].sum()), 'Original_Net_Points': float(AUDIT_19A3['Net_Points'].sum()), 'Original_Net_R': float(AUDIT_19A3['Net_R'].sum()), 'Favourable_First_Net_Losers': int(LOSS_AUDIT_19A3['First_Touch_Correct'].sum()), 'Adverse_First_Net_Losers': int(LOSS_AUDIT_19A3['First_Touch_Wrong'].sum()), 'Correct_Closing_Direction_Net_Losers': int(LOSS_AUDIT_19A3['Closing_Direction_Correct'].sum()), 'Stops_Recovering_Entry': int(STOP_AUDIT_19A3['Recovered_Entry'].sum()), 'Stops_Reaching_Original_Target_After_Exit': int(STOP_AUDIT_19A3['Reached_Original_Target_After_Stop'].sum()), 'Stops_With_Profitable_Dynamic_Candidate': int(STOP_AUDIT_19A3['Profitable_Candidate_Exists'].sum()), 'Net_Losers_With_Profitable_Dynamic_Candidate': int(LOSS_AUDIT_19A3['Profitable_Candidate_Exists'].sum()), 'Net_Losers_Without_Profitable_Dynamic_Candidate': int((~LOSS_AUDIT_19A3['Profitable_Candidate_Exists']).sum()), 'Gross_Profit_Converted_To_Net_Loss': int(AUDIT_19A3['Cost_Converted_Loss'].sum()), 'Nonblocked_No_Fill_Opportunities': int(AUDIT_19A3['Not_Filled'].sum()), 'Blocked_Opportunities': int(AUDIT_19A3['Blocked'].sum()), 'Four_Arm_Comparison_Opportunities': 323, 'Cover_Evidence_Recovered': True, 'Hindsight_Feasibility_Is_Deployable_Profit': False, 'Direction_And_Execution_Causally_Separated': False, 'Strategy_Root_Cause_Finalized': False, 'Final_Root_Cause_Verdict': 'PENDING', 'Next_Cell': '19A4', 'Next_Objective': 'Compare direction and execution weaknesses within each original strategy.', 'Economic_Approval': False, 'Production_Integration_Authorized': False}
print('\n--- FINAL SOURCE INTEGRITY VERIFICATION ---')
for path_string, original_hash in SOURCE_HASHES_19A3.items():
    path = Path(path_string)
    check_19A3(f'{path.name}: unchanged', sha256_19A3(path) == original_hash)
CSV_ARTIFACTS_19A3 = {'Original_Execution_Summary.csv': BASE_SUMMARY_19A3, 'Direction_Execution_Matrix.csv': DIRECTION_EXECUTION_MATRIX_19A3, 'Direction_Execution_Economics.csv': DIRECTION_EXECUTION_ECONOMICS_19A3, 'Stop_Recovery_Summary.csv': STOP_SUMMARY_19A3, 'Entry_Failure_Summary.csv': ENTRY_SUMMARY_19A3, 'Target_Distance_Diagnosis.csv': TARGET_SUMMARY_19A3, 'Execution_Cost_Diagnosis.csv': COST_SUMMARY_19A3, 'Dynamic_Setup_Feasibility.csv': FEASIBILITY_SUMMARY_19A3, 'Blocked_Opportunity_Diagnosis.csv': BLOCKED_SUMMARY_19A3, 'Four_Arm_Direction_Execution.csv': FOUR_ARM_SUMMARY_19A3, 'Four_Arm_Detailed_Direction_Evidence.csv': FINAL_DIRECTION_SUMMARY_19A3, 'Verified_Cover_Effectiveness.csv': COVER_SUMMARY_19A3, 'Stop_Recovery_Feasibility.csv': STOP_FEASIBILITY_19A3, 'Consolidated_Loss_Evidence.csv': LOSS_SUMMARY_19A3, 'Preliminary_Strategy_Execution.csv': STRATEGY_EXECUTION_19A3, 'Execution_Audit_Validation.csv': pd.DataFrame(CHECKS_19A3)}
for filename, df in CSV_ARTIFACTS_19A3.items():
    save_csv_19A3(df, filename)
JOBLIB_ARTIFACTS_19A3 = {'V3_TRAIN_Execution_Failure_Evidence.joblib': AUDIT_19A3, 'V3_TRAIN_Stop_Recovery_Evidence.joblib': STOP_AUDIT_19A3, 'V3_TRAIN_Entry_Failure_Evidence.joblib': ENTRY_AUDIT_19A3, 'V3_TRAIN_Blocked_Opportunity_Evidence.joblib': BLOCKED_AUDIT_19A3, 'V3_TRAIN_Dynamic_Feasibility_Evidence.joblib': DYNAMIC_CAPACITY_19A3, 'V3_TRAIN_Four_Arm_Direction_Execution.joblib': FINAL_DIRECTION_19A3, 'V3_TRAIN_Exclusive_Loss_Evidence.joblib': LOSS_AUDIT_19A3}
for filename, obj in JOBLIB_ARTIFACTS_19A3.items():
    save_joblib_19A3(obj, filename)
save_json_19A3(TAKEAWAY_19A3, 'Execution_Failure_Audit_Takeaway.json')
CHECKPOINT_19A3 = {'Cell19A3_Passed': True, 'Run_ID': RUN_ID_19A3, 'Run_Directory': str(RESULT_DIR_19A3.relative_to(PROJECT_ROOT_19A3)), 'Validation_Checks': len(CHECKS_19A3), 'Evidence_Recovery_Completed': True, 'Direction_Audit_Completed': True, 'Execution_Audit_Completed': True, 'Strategy_Root_Cause_Finalized': False, 'Root_Cause_Audit_Completed': False, 'Original_Models_Modified': False, 'Original_Strategies_Modified': False, 'Original_DL_Weights_Modified': False, 'New_Models_Trained': 0, 'Parameters_Changed': False, 'Additional_NO_TRADE_Gate': False, 'Protected_Partitions_Accessed': False, 'Economic_Approval': False, 'Production_Integration_Authorized': False, 'Source_Hashes': SOURCE_HASHES_19A3, 'Research_Contract': CONTRACT_19A3, 'Execution_Evidence': TAKEAWAY_19A3, 'Artifacts': [{'Path': str(path.relative_to(PROJECT_ROOT_19A3)), 'SHA256': sha256_19A3(path)} for path in ARTIFACTS_19A3]}
CHECKPOINT_PATH_19A3 = CONFIG_19A3 / 'Cell19A3_Checkpoint_Manifest.json'
TEMP_PATH_19A3 = CHECKPOINT_PATH_19A3.with_suffix('.tmp')
with open(TEMP_PATH_19A3, 'w', encoding='utf-8') as f:
    json.dump(CHECKPOINT_19A3, f, indent=2, default=str, allow_nan=False)
TEMP_PATH_19A3.replace(CHECKPOINT_PATH_19A3)
print('\n' + '=' * 78)
print('CELL 19A.3 — FINAL RESULT')
print('=' * 78)
print('Technical execution: PASSED')
print('Validation checks:', f"{sum((x['Passed'] for x in CHECKS_19A3))}/{len(CHECKS_19A3)}")
print('\n--- EXECUTION EVIDENCE ---')
for key, value in TAKEAWAY_19A3.items():
    if isinstance(value, float):
        value = round(value, 6)
    print(f'{key}: {value}')
print('\n--- ORIGINAL RESEARCH PRESERVATION ---')
print('Original models modified: NO')
print('Original strategies modified: NO')
print('Original DL weights modified: NO')
print('New model training: NO')
print('Parameter changes: NO')
print('Additional NO_TRADE gate: NO')
print('Protected partitions accessed: NO')
print('\nEconomic approval: NO')
print('Production approval: NO')
print('Artifacts saved:', len(ARTIFACTS_19A3))
print('Runtime seconds:', round(time.perf_counter() - START_19A3, 2))
print('\nCheckpoint:')
print(CHECKPOINT_PATH_19A3)
print('\nNEXT: Cell 19A.4 — Strategy-Wise Diagnosis')
print('=' * 78)