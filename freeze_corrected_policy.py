import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn, joblib
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from corrected_candidate_ranking import FEATURES, select

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def fit(d):
    w=1/d.groupby('Signal_ID').Signal_ID.transform('size'); w=w/w.mean()
    m=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=2000,random_state=0))
    m.fit(d[FEATURES].to_numpy(float),d.Filled.astype(int),logisticregression__sample_weight=w,standardscaler__sample_weight=w)
    return m

def metrics(d):
    busy=None; rows=[]
    for row in d.sort_values('Decision_Time').itertuples():
        if busy is not None and row.Decision_Time<busy: continue
        busy=row.Release_Time; rows.append(row)
    return {'opportunities':len(d),'independent_fills':int(d.Filled.sum()),'independent_points':float(d.Net_Points.sum()),'portfolio_fills':sum(int(r.Filled) for r in rows),'portfolio_points':sum(r.Net_Points for r in rows),'portfolio_net_r':sum(r.Net_R for r in rows)}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('data',type=Path); ap.add_argument('--out',type=Path,required=True); a=ap.parse_args()
    p=a.data/'candidate_predictions.csv'; l=a.data/'candidate_labels.csv'; manifest=json.loads((a.data/'manifest.json').read_text())
    assert sha(p)==manifest['predictions_sha256'] and sha(l)==manifest['labels_sha256']
    x=pd.read_csv(p); y=pd.read_csv(l); keys=['Signal_ID','Candidate_ID']; assert len(x)==len(y)==60377
    d=x.merge(y[keys+['Filled','Net_Points','Net_R','Release_Time','Common_Deadline']],on=keys,validate='one_to_one'); assert len(d)==len(x) and d.Signal_ID.nunique()==81
    for k in ['Decision_Time','Release_Time','Common_Deadline']: d[k]=pd.to_datetime(d[k],utc=True)
    assert (d.Common_Deadline==d.Decision_Time+pd.Timedelta(hours=12)).all()
    assert (d.Release_Time<=d.Common_Deadline).all()
    selections=[]; folds=[]
    for day in pd.date_range('2026-12-03','2026-12-06',tz='UTC'):
        train=d[d.Common_Deadline<day]; test=d[(d.Decision_Time>=day)&(d.Decision_Time<day+pd.Timedelta(days=1))]
        chosen=select(test[x.columns],fit(train)); selections.append(chosen[keys]); folds.append({'day':str(day),'fit':train.Signal_ID.nunique(),'test':test.Signal_ID.nunique()})
    ids=pd.concat(selections); chosen=d.merge(ids,on=keys,validate='one_to_one'); assert len(chosen)==46
    evaluation=d[d.Signal_ID.isin(chosen.Signal_ID)]; results={k:metrics(evaluation[evaluation[v]]) for k,v in [('A','Selected_Original'),('B','Selected_Statistical'),('C','Selected_GRU')]}; results['D']=metrics(chosen)
    parity=results['D']['portfolio_fills']==19 and abs(results['D']['portfolio_points']-2957.56)<.01
    a.out.mkdir(parents=True,exist_ok=False)
    config={'features':FEATURES,'gru_weight':.5,'calibration_weight':.25,'execution_weight':.4,'training_cutoff':str(d.Common_Deadline.max()),'sklearn':sklearn.__version__,'production_ready':False,'development_parity':parity,'status':'FROZEN_RESEARCH_CHALLENGER' if parity else 'BLOCKED_PARITY_MISMATCH'}
    (a.out/'Corrected_Policy_Config.json').write_text(json.dumps(config,indent=2)); (a.out/'development_audit.json').write_text(json.dumps({'folds':folds,'results':results},indent=2)); print(json.dumps({'folds':folds,'results':results,'status':config['status']},indent=2))
    if parity:
        joblib.dump(fit(d),a.out/'Corrected_Entry_Calibrator.joblib')
    (a.out/'Corrected_Policy_Manifest.json').write_text(json.dumps({'inputs':{p.name:sha(p),l.name:sha(l)},'artifacts':{f.name:sha(f) for f in a.out.iterdir()},'source':{f.name:sha(f) for f in [Path(__file__),Path(__file__).with_name('corrected_candidate_ranking.py')]},'original_model_integrity_verified':False,'production_ready':False},indent=2))
if __name__=='__main__': main()
