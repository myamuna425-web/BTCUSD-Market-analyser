"""Research only: register a future window, then replay five frozen arms."""
import argparse, json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
ROOT=Path(__file__).resolve().parent
POL=ROOT/'Local_Frozen_Policy'
REG=ROOT/'Prospective_9I4D6_Registration.json'
ARMS=['A_ORIGINAL','B_STATISTICAL','C_GRU','D_CORRECTED','E_NO_GRU']
def require(ok,msg):
    if not ok: raise RuntimeError(msg)
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def canonical(x): return json.loads(json.dumps(x,default=str))
def fingerprints():
    from practical_outcome_replay import SOURCE, CONSTANTS, COVER
    from combined_engine_integrity import model_fingerprints
    m=json.loads((POL/'Corrected_Policy_Manifest.json').read_text())
    for n,h in m['artifacts'].items(): require(sha(POL/n)==h,'Artifact mismatch: '+n)
    for n,h in m['source'].items(): require(sha(ROOT/n)==h,'Source mismatch: '+n)
    cfg=json.loads((POL/'Corrected_Policy_Config.json').read_text())
    require(cfg['status']=='FROZEN_RESEARCH_CHALLENGER' and cfg['development_parity'] and not cfg['production_ready'],'Policy status')
    require([cfg[k] for k in ['gru_weight','calibration_weight','execution_weight']]==[.5,.25,.4],'Policy weights')
    from corrected_candidate_ranking import FEATURES
    require(cfg['features']==FEATURES,'Feature contract')
    names=['strategy_adapter.py','btcusd_strategy_engine.py','btcusd_five_strategy_rules.py','consolidated_decision.py','final_combined_engine.py','original_cover_execution.py','combined_trade_optimization.py','fresh_candle_gru_test.py','fresh_statistical_ranking.py','fresh_joint_gru_ranking.py','practical_market_data.py','practical_active_validation.py','practical_combined_inference.py','combined_engine_integrity.py','practical_outcome_replay.py','practical_large_scale_replay.py','corrected_candidate_ranking.py','freeze_corrected_policy.py']
    paths=[SOURCE,CONSTANTS,COVER,Path(__file__)]+[ROOT/n for n in names]+[POL/n for n in m['artifacts']]+[POL/'Corrected_Policy_Manifest.json']
    import sklearn
    return canonical({'files':{str(p):sha(p) for p in paths},'models':model_fingerprints(),'sklearn':sklearn.__version__,'numpy':np.__version__,'pandas':pd.__version__}),cfg

def register():
    require(not REG.exists(),'Registration already exists; do not reset window')
    fp,cfg=fingerprints()
    from corrected_candidate_ranking import FEATURES
    model=joblib.load(POL/'Corrected_Entry_Calibrator.joblib')
    require(list(model.classes_)==[False,True],'Calibrator classes')
    p=model.predict_proba(np.array([[.5,0.,1.]]))
    require(p.shape==(1,2) and np.isfinite(p).all(),'Calibrator prediction failed')
    now=pd.Timestamp.now(tz='UTC'); start=now.floor('h')+pd.Timedelta(hours=1)
    require(start>pd.Timestamp(cfg['training_cutoff']),'Training cutoff')
    last=start+pd.Timedelta(hours=167); mature=last+pd.Timedelta(hours=12)
    r=dict(registered=str(now),start=str(start),last=str(last),mature=str(mature),hours=168,fingerprints=fp,production_ready=False)
    with REG.open('x',encoding='utf-8') as f: json.dump(r,f,indent=2)
    print(json.dumps({k:v for k,v in r.items() if k!='fingerprints'},indent=2)); print('Saved:',REG)

def choose(ranked,model):
    from corrected_candidate_ranking import select
    from fresh_joint_gru_ranking import FreshJointGRURanking
    a=ranked.loc[ranked.Is_Exact_Original_Control.astype(bool)]
    b=ranked.sort_values(['Signal_ID','Statistical_Score','Predicted_Execution_Probability','Is_Exact_Original_Control','Candidate_ID'],ascending=[True,False,False,False,True]).drop_duplicates('Signal_ID')
    c=FreshJointGRURanking.select(None,ranked.copy(deep=True))
    d=select(ranked,model)
    z=ranked.copy(deep=True); z['GRU_Adjustment_Points']=0.; e=select(z,model)
    return [a,b,c,d,e]

def evaluate():
    r=json.loads(REG.read_text()); mature=pd.Timestamp(r['mature'])
    require(pd.Timestamp.now(tz='UTC')>=mature,'Evaluation not matured: '+str(mature))
    fp,_=fingerprints(); require(fp==r['fingerprints'],'Registered fingerprints changed')
    from practical_active_validation import validate_active_result,fetch_history,validate_history
    from strategy_adapter import analyze_original_strategies
    from final_combined_engine import FinalCombinedEngine
    from practical_outcome_replay import load_replay,window_from_anchor,replay
    from practical_large_scale_replay import portfolio,summarize
    model=joblib.load(POL/'Corrected_Entry_Calibrator.joblib')
    engine=FinalCombinedEngine(ROOT,trusted_local_models=True); ns=load_replay()
    start=pd.Timestamp(r['start']); decisions=pd.date_range(start,periods=168,freq='h')
    require(decisions[-1]==pd.Timestamp(r['last']) and decisions[-1]+pd.Timedelta(hours=12)==mature,'Registration window mismatch')
    dest=ROOT/'Practical_Market_Test'/('Prospective_9I4D6_'+start.strftime('%Y%m%d_%H%M')); dest.mkdir(parents=True,exist_ok=False)
    def fetch(t):
        h,stamp=fetch_history(t); require(stamp==t,'History timestamp mismatch'); require(validate_history(h,t)['checks']==23,'History validation'); return h
    prefix=fetch(start); history=fetch(mature)
    overlap=prefix.merge(history,on='time',suffixes=('_p','_a'),validate='one_to_one'); require(len(overlap)>0,'No overlap')
    for k in ['open','high','low','close','volume']: require(np.allclose(overlap[k+'_p'],overlap[k+'_a'],rtol=0,atol=1e-8),'Overlap mismatch '+k)
    merged=pd.concat([prefix,history]).drop_duplicates('time',keep='last').sort_values('time').reset_index(drop=True)
    require(merged.time.diff().dropna().eq(pd.Timedelta(minutes=15)).all(),'Candle gap')
    merged.to_csv(dest/'market_history.csv',index=False)
    plans=[]; scan=[]
    for i,t in enumerate(decisions,1):
        past=merged.loc[merged.time+pd.Timedelta(minutes=15)<=t].tail(4096).copy().reset_index(drop=True)
        require(len(past)==4096 and past.time.iloc[-1]+pd.Timedelta(minutes=15)==t,'Causal history')
        strategy=analyze_original_strategies(past,t); require(strategy['evaluation_completed'],'Strategy failed'); direction=strategy['direction']; require(direction in ('BUY','SELL','NO_TRADE'),'Direction')
        scan.append(dict(Decision_Time=t,Direction=direction))
        if direction!='NO_TRADE':
            before=past.copy(deep=True); result=engine.analyze(past,t); pd.testing.assert_frame_equal(past,before)
            require(len(validate_active_result(result,direction,{'strategy':strategy,'decision':t,'history':past}))==27,'Active audit')
            opt=result['original_analysis']['combined_analysis']['trade_optimization']; ranked=opt['ranked'].copy(deep=True)
            require(ranked.Candidate_ID.is_unique and len(ranked)==opt['candidate_count'],'Candidate population')
            selected=choose(ranked,model); require(all(len(f)==1 for f in selected),'Selection count'); require(selected[2].iloc[0].Candidate_ID==opt['selected']['Candidate_ID'],'GRU parity')
            for arm,f in zip(ARMS,selected):
                row=f.iloc[0].to_dict(); require(row['Signal_ID']==selected[0].iloc[0].Signal_ID and row['Original_Direction']==direction and row['Strategy']==strategy['selected_strategy'],'Opportunity parity'); require(abs(row['Candidate_Entry']-row['Candidate_Stop'])<=row['Original_Risk']+1e-8,'Risk cap'); require(row['Replay_Validity_Bars']==4,'Validity contract'); plans.append((arm,t,row))
        print(f'[{i}/168] {t} {direction}',flush=True)
    pd.DataFrame(scan).to_csv(dest/'scan.csv',index=False)
    require(plans,'No active opportunities; inconclusive')
    pd.DataFrame([dict(Arm=a,**v) for a,t,v in plans]).to_csv(dest/'selected_plans.csv',index=False)
    planhash=sha(dest/'selected_plans.csv'); rows=[]
    for arm,t,row in plans:
        out=replay(ns,row,window_from_anchor(history,t),t); mfe=out['MFE_Points_Observed']
        rows.append(dict(Arm=arm,Signal_ID=row['Signal_ID'],Candidate_ID=row['Candidate_ID'],Strategy=row['Strategy'],Stop_Before_300_Observed=bool(mfe<300) if out['Outcome']=='STOP' and np.isfinite(mfe) else np.nan,**out))
    df=pd.DataFrame(rows); ids=set(df.loc[df.Arm==ARMS[0],'Signal_ID']); require(len(ids)==sum(s['Direction']!='NO_TRADE' for s in scan),'Scan parity')
    for arm in ARMS:
        g=df[df.Arm==arm]; require(g.Signal_ID.is_unique and set(g.Signal_ID)==ids,'Arm parity')
    p=portfolio(df); require(fingerprints()[0]==fp and sha(dest/'selected_plans.csv')==planhash,'Integrity changed')
    for name,frame in [('independent',df),('portfolio',p)]:
        frame.to_csv(dest/(name+'.csv'),index=False); s=summarize(frame); s['Premature_Stop_Count']=s.Arm.map(frame.groupby('Arm').Stop_Before_300_Observed.sum()); s['Premature_Stop_Rate_Per_Fill']=s.Premature_Stop_Count/s.Fills.replace(0,np.nan); s.to_csv(dest/(name+'_summary.csv'),index=False); print(name+'\n'+s.to_string(index=False))
    (dest/'manifest.json').write_text(json.dumps(dict(registration=r,files={f.name:sha(f) for f in dest.iterdir()},funding_verified=False,mark_triggers_verified=False,full_leakage_audit=False,production_ready=False),indent=2)); print('Saved:',dest)

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('mode',choices=['register','evaluate']); args=ap.parse_args(); {'register':register,'evaluate':evaluate}[args.mode]()
