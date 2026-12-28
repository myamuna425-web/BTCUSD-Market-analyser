"""9I.4B: fixed recent-window diagnostic, independent and single-position replay."""
import argparse
import time
from pathlib import Path
import numpy as np
import pandas as pd
from practical_outcome_replay import ROOT, SOURCE, CONSTANTS, COVER, require, digest, load_replay, window_from_anchor, replay

ARMS = ['A_ORIGINAL','B_STATISTICAL','C_GRU']

def summarize(df):
    out=[]
    for arm,g in df.groupby('Arm',sort=False):
        f=g[g.Filled].sort_values(['Exit_Time','Signal_ID'])
        r=f.Net_R.to_numpy(float)
        eq=np.r_[0.,np.cumsum(r)]
        loss=-r[r<0].sum()
        out.append(dict(Arm=arm, Opportunities=len(g), Fills=len(f),
            Fill_Rate=100*len(f)/len(g), Blocked=g.Outcome.eq('BLOCKED').sum(),
            Unfilled=g.Outcome.eq('UNFILLED').sum(), Cancelled=g.Outcome.eq('CANCELLED').sum(),
            Targets=g.Outcome.eq('TARGET').sum(), Stops=g.Outcome.eq('STOP').sum(),
            Timeouts=g.Outcome.eq('TIMEOUT').sum(), Protected=g.Outcome.eq('PROTECTED_EXIT').sum(),
            Cover_Activated=g.Cover_Activated.sum(), Net_Points=g.Net_Points.sum(), Net_R=g.Net_R.sum(),
            Net_R_Per_Opportunity=g.Net_R.mean(), Net_R_Per_Fill=f.Net_R.mean(),
            Win_Rate=100*(r>0).mean() if len(r) else np.nan,
            Profit_Factor=r[r>0].sum()/loss if loss else (np.inf if (r>0).any() else np.nan),
            Drawdown_R=(np.maximum.accumulate(eq)-eq).max(), Costs=g.Total_Cost_Points.sum()))
    return pd.DataFrame(out)

def portfolio(df):
    rows=[]
    for arm,g in df.groupby('Arm',sort=False):
        busy=None
        for row in g.sort_values('Decision_Time').to_dict('records'):
            if busy is not None and row['Decision_Time']<busy:
                row.update(Outcome='BLOCKED',Reason='ACTIVE_ORDER_OR_POSITION',Filled=False,
                    Fill_Price=np.nan,Exit_Price=np.nan,Fill_Time=pd.NaT,Exit_Time=pd.NaT,
                    Release_Time=busy, Cover_Activated=False,Protection_Exit=False,
                    Gross_Points=0.,Net_Points=0.,Gross_R=0.,Net_R=0.,Total_Cost_Points=0.,
                    Fee_Points=0.,GST_Points=0.,Slippage_Points=0.)
                # Retain only plan fields and portfolio outcome; clear independent execution diagnostics.
                for k in ['Fill_Bar','Exit_Bar','Actual_Risk_Points','Actual_Reward_Points','Actual_Risk_Retention','MFE_Points_Observed','MAE_Points_Observed','Unmanaged_Net_R','Protective_Stop','Protection_Exit_Price','Protection_Exit_Bar','Stop_Before_300_Observed']:
                    row[k]=np.nan
                for k in ['Cover_Activation_Time','Cover_Active_From','Protection_Exit_Time']:
                    row[k]=pd.NaT
                row.update(Holding_Bars_Inclusive=0,Protection_Fallback=False,Protection_Exit_Reason=None,Unmanaged_Outcome=None,Entry_Bar_Target_Ignored=False)
            else:
                busy=row['Release_Time']
            rows.append(row)
    return pd.DataFrame(rows)

def main(hours):
    from practical_active_validation import validate_active_result, fetch_history, validate_history
    from practical_combined_inference import load_snapshot
    from strategy_adapter import analyze_original_strategies
    from final_combined_engine import FinalCombinedEngine
    from combined_engine_integrity import model_fingerprints
    from fresh_joint_gru_ranking import FreshJointGRURanking
    start=time.perf_counter()
    ns=load_replay()
    protected=[SOURCE,CONSTANTS,COVER,ROOT/'practical_outcome_replay.py']+[ROOT/n for n in ('strategy_adapter.py','btcusd_strategy_engine.py','btcusd_five_strategy_rules.py','consolidated_decision.py','final_combined_engine.py','original_cover_execution.py','combined_trade_optimization.py','fresh_candle_gru_test.py','fresh_statistical_ranking.py','fresh_joint_gru_ranking.py')]
    hashes={p:digest(p) for p in protected}; models=model_fingerprints()
    anchor=load_snapshot(); history=anchor['history'].copy(deep=True)
    earliest=anchor['decision']-pd.Timedelta(hours=hours)
    prefix, stamp=fetch_history(earliest)
    require(stamp==earliest,'Earliest history timestamp mismatch')
    require(validate_history(prefix,earliest)['checks']==23,'Prefix validation failed')
    overlap=prefix.merge(history,on='time',suffixes=('_p','_a'),validate='one_to_one')
    require(len(overlap)>0,'No verified overlap')
    for c in ['open','high','low','close','volume']:
        require(np.allclose(overlap[c+'_p'],overlap[c+'_a'],rtol=0,atol=1e-8),'Overlap mismatch: '+c)
    merged=pd.concat([prefix,history],ignore_index=True).drop_duplicates('time',keep='last').sort_values('time').reset_index(drop=True)
    require(merged.time.diff().dropna().eq(pd.Timedelta(minutes=15)).all(),'Merged candle gap')
    decisions=pd.date_range(earliest,anchor['decision']-pd.Timedelta(hours=12),freq='h')
    print(f'Fixed scan: {len(decisions)} hourly boundaries, {decisions[0]} to {decisions[-1]}',flush=True)
    engine=FinalCombinedEngine(ROOT,trusted_local_models=True)
    plans=[]; scan=[]
    for i,decision in enumerate(decisions,1):
        past=merged.loc[merged.time+pd.Timedelta(minutes=15)<=decision].tail(4096).copy().reset_index(drop=True)
        require(len(past)==4096 and past.time.iloc[-1]+pd.Timedelta(minutes=15)==decision,'Causal history incomplete')
        strategy=analyze_original_strategies(past,decision)
        require(strategy['evaluation_completed'],'Strategy discovery failed')
        direction=strategy['direction']; require(direction in ('BUY','SELL','NO_TRADE'),'Unexpected direction')
        scan.append(dict(Decision_Time=decision,Direction=direction))
        if direction!='NO_TRADE':
            before=past.copy(deep=True); result=engine.analyze(past,decision)
            pd.testing.assert_frame_equal(past,before)
            require(len(validate_active_result(result,direction,{'strategy':strategy,'decision':decision,'history':past}))==27,'Active audit failed')
            opt=result['original_analysis']['combined_analysis']['trade_optimization']; ranked=opt['ranked'].copy(deep=True)
            control=ranked.loc[ranked.Is_Exact_Original_Control.astype(bool)]
            stat=ranked.sort_values(['Signal_ID','Statistical_Score','Predicted_Execution_Probability','Is_Exact_Original_Control','Candidate_ID'],ascending=[True,False,False,False,True]).drop_duplicates('Signal_ID')
            gru=FreshJointGRURanking.select(None,ranked.copy(deep=True))
            require(len(control)==len(stat)==len(gru)==1,'Selection count mismatch')
            require(gru.iloc[0].Candidate_ID==opt['selected']['Candidate_ID'],'GRU selection parity')
            for arm,frame in zip(ARMS,[control,stat,gru]):
                row=frame.iloc[0].to_dict()
                require(row['Signal_ID']==control.iloc[0].Signal_ID and row['Original_Direction']==direction and row['Strategy']==strategy['selected_strategy'],'Opportunity mismatch')
                require(abs(row['Candidate_Entry']-row['Candidate_Stop'])<=row['Original_Risk']+1e-8,'Risk cap')
                plans.append((arm,decision,row))
        print(f'[{i}/{len(decisions)}] {decision} {direction} | active={len(plans)//3}',flush=True)
    require(bool(plans),'No active opportunities in fixed window')
    # All candidate choices completed before any future execution windows are supplied.
    rows=[]
    for arm,decision,row in plans:
        w=window_from_anchor(history,decision); r=replay(ns,row,w,decision)
        mfe=r['MFE_Points_Observed']
        rows.append(dict(Arm=arm,Signal_ID=row['Signal_ID'],Candidate_ID=row['Candidate_ID'],Strategy=row['Strategy'],
            Entry_Method=row['Entry_Method'],Stop_Method=row['Stop_Method'],Target_Method=row['Target_Method'],Cover_Method=row['Cover_Method'],
            Predicted_Net_Points=row['Predicted_Net_Points'],Predicted_Execution_Probability=row['Predicted_Execution_Probability'],
            Stop_Before_300_Observed=bool(mfe<300) if r['Outcome']=='STOP' and np.isfinite(mfe) else np.nan,**r))
    df=pd.DataFrame(rows); ids=set(df.loc[df.Arm==ARMS[0],'Signal_ID'])
    for arm in ARMS:
        g=df[df.Arm==arm]; require(g.Signal_ID.is_unique and set(g.Signal_ID)==ids,'Opportunity parity')
    require(len(ids)==sum(x['Direction']!='NO_TRADE' for x in scan),'Scan parity')
    p=portfolio(df); require(len(p)==len(df),'Portfolio parity')
    a=summarize(df); b=summarize(p)
    wide=df.pivot(index='Signal_ID',columns='Arm',values=['Candidate_ID','Planned_Entry','Original_Stop','Original_Target','Net_Points','Filled','Outcome'])
    paired=pd.DataFrame(index=wide.index)
    for arm in ARMS[1:]:
        paired[arm+'_Net_Delta']=wide['Net_Points'][arm]-wide['Net_Points'][ARMS[0]]
        paired[arm+'_Entry_Changed']=wide['Planned_Entry'][arm]!=wide['Planned_Entry'][ARMS[0]]
        paired[arm+'_Stop_Changed']=wide['Original_Stop'][arm]!=wide['Original_Stop'][ARMS[0]]
        paired[arm+'_Target_Changed']=wide['Original_Target'][arm]!=wide['Original_Target'][ARMS[0]]
        paired[arm+'_Lost_Control_Fill']=wide['Filled'][ARMS[0]].astype(bool)&~wide['Filled'][arm].astype(bool)
    paired['GRU_Selection_Changed']=wide['Candidate_ID'][ARMS[1]]!=wide['Candidate_ID'][ARMS[2]]
    paired['GRU_Incremental_Net']=wide['Net_Points'][ARMS[2]]-wide['Net_Points'][ARMS[1]]
    require(models==model_fingerprints(),'Model artifacts changed')
    require(all(digest(p)==h for p,h in hashes.items()),'Source changed')
    require(digest(anchor['csv_path'])==anchor['fingerprint'],'Anchor changed')
    dest=ROOT/'Practical_Market_Test'/('Replay_9I4B_'+pd.Timestamp.now(tz='UTC').strftime('%Y%m%d_%H%M%S_%f')); dest.mkdir(parents=True,exist_ok=False)
    for name,frame in [('scan',pd.DataFrame(scan)),('independent',df),('portfolio',p),('independent_summary',a),('portfolio_summary',b),('paired',paired.reset_index())]:
        frame.to_csv(dest/(name+'.csv'),index=False)
    print('\nINDEPENDENT\n'+a.to_string(index=False)); print('\nSINGLE POSITION\n'+b.to_string(index=False))
    print('\nPAIRED DIAGNOSTICS\n'+paired.sum().to_string()); print('\nSTOP BEFORE 300 (observed proxy)\n'+df.groupby('Arm').Stop_Before_300_Observed.agg(['count','sum']).to_string())
    print('Saved:',dest); print('Source/model integrity: PASS'); print('Funding/mark triggers/full leakage audit: NOT VERIFIED'); print('Production approval: NO'); print('Runtime seconds:',round(time.perf_counter()-start,2))

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--hours',type=int,default=72,choices=[72,168]); main(parser.parse_args().hours)
