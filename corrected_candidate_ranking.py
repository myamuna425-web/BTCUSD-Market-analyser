import numpy as np
import pandas as pd
FEATURES=['Predicted_Execution_Probability','Entry_Offset_Raw_ATR','Candidate_Risk_R']
def select(ranked, calibrator):
    d=ranked.copy()
    if d.empty or d.duplicated(['Signal_ID','Candidate_ID']).any(): raise ValueError('Invalid candidate population')
    x=d[FEATURES].to_numpy(float)
    if not np.isfinite(x).all(): raise ValueError('Nonfinite features')
    if not d.Predicted_Execution_Probability.between(0,1).all(): raise ValueError('Invalid probability')
    for k in ['Future_Outcome_Used','Additional_NO_TRADE_Gate','DL_Direction_Override','Trade_Authorized']:
        if k not in d or d[k].ne(False).any(): raise ValueError(k)
    if not d.Candidate_Risk_R.between(0,1+1e-9).all() or (d.Original_Risk<=0).any(): raise ValueError('Risk contract')
    if (d.groupby('Signal_ID').Original_Direction.nunique()!=1).any(): raise ValueError('Direction contract')
    p=calibrator.predict_proba(x)[:,1]; r=d.Original_Risk
    d['Calibrated_Fill_Probability']=p
    d['Corrected_Score']=d.Statistical_Score+.5*d.GRU_Adjustment_Points+.25*r*(p-d.Predicted_Execution_Probability)+.4*r*p
    if not np.isfinite(d.Corrected_Score).all(): raise ValueError('Nonfinite score')
    return d.sort_values(['Signal_ID','Corrected_Score','Predicted_Execution_Probability','Is_Exact_Original_Control','Candidate_ID'],ascending=[True,False,False,False,True]).drop_duplicates('Signal_ID')
