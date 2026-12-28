"""Journal UI: diagnostic intentions stay separate from approved actual trades."""
import json
from datetime import datetime, timezone


def render(st, pd, fields, diagnostics, journal, archive):
    records = archive.list_records()
    all_rows=journal.list_trades(include_archived=True)
    research=[research_row(r) for r in records if r['trade_taken']=='Yes']
    st.subheader('Performance Summary')
    mode=st.radio('Period',['Lifetime','Yearly','Monthly'],horizontal=True,key='v10_summary_mode')
    selected=None if mode=='Lifetime' else choose_period(st,[period(r['exit_time'] or r['fill_time'] or r['decision_time']) for r in all_rows]+[period(r['Date & Time']) for r in research],'summary',mode=='Yearly',mode=='Monthly')
    aa=[r for r in all_rows if matches(period(r['exit_time'] or r['fill_time'] or r['decision_time']),selected)]
    rr=[r for r in research if matches(period(r['Date & Time']),selected)]
    m=journal._metrics(aa)
    fields({'Actual closed trades':m['total_trades'],'Actual win rate (%)':m['win_rate_pct'],'Net P&L (USD)':m['net_pnl_usd'],'Profit factor':m['profit_factor'] if m['profit_factor'] is not None else m['profit_factor_status'],'Average actual P&L':m['net_pnl_usd']/m['total_trades'] if m['total_trades'] else None,'Research taken':len(rr),**{v:sum(r['Result']==v for r in rr) for v in ['Achieved','Not Achieved','Break-even','Pending']}})
    st.subheader('Current Trade Setup')
    if records:
        ordered=sorted(records,key=lambda r:(r['saved_at'],r['id']),reverse=True)
        by_id={r['id']:r for r in ordered}
        selected=st.selectbox('Saved setup to review',list(by_id),format_func=lambda k: by_id[k]['decision_time']+' · '+by_id[k]['direction']+' · '+by_id[k]['trade_taken'],key='review_'+ordered[0]['id'])
        current=by_id[selected]
        card=json.loads(current['snapshot'])['card']; s=card['trade_setup']
        fields({'Decision time':display_time(current['decision_time']),'Direction':card['decision'],'Strategy':s['strategy'],'Entry':s['entry'],'Stop loss':s['stop_loss'],'TP1':s['target'],'Cover trigger':s['cover']['trigger_price'],'Protected stop':s['cover']['protected_stop'],'Confidence (%)':card['confidence']['score'],'Trade taken':current['trade_taken']})
        st.caption('Latest saved historical diagnostic setup · '+display_time(current['saved_at'])+' · Taken records intent only, not a fill or approved trade.')
        a,b=st.columns(2)
        for col,label,value,outcome in [(a,'Taken','Yes','Pending'),(b,'Not Taken','No','Not applicable')]:
            if col.button(label,key='intent_'+current['id']+'_'+value,disabled=(value=='No' and current['trade_taken']=='Yes' and current['trade_result']!='Pending')):
                if current['trade_taken']!=value:
                    archive.update_verification(current['id'],value,outcome)
                st.rerun()
    else: st.caption('Save a setup from Trading Setup first.')
    st.subheader('Pending Trade Management')
    pending = {r['id']: r for r in records if r['trade_taken']=='Yes' and r['trade_result']=='Pending' and period(r['decision_time'])==current_month()}
    show_table(st,pd,[research_row(r) for r in pending.values()],TRADE_COLUMNS,'No pending trades this month.',fixed=True)
    st.caption(f'{len(pending)} unresolved taken research trades. Select any trade to record its result later.')
    if pending:
        key = st.selectbox('Select pending trade', list(pending),
            format_func=lambda k: pending[k]['decision_time']+' · '+pending[k]['direction']+' · '+k[:8],
            key='v8_pending_selector')
        selected_trade = pending[key]
        setup = json.loads(selected_trade['snapshot'])['card']['trade_setup']
        fields({'Decision time':display_time(selected_trade['decision_time']),'Direction':selected_trade['direction'],
                'Strategy':setup['strategy'],'Entry':setup['entry'],'Stop loss':setup['stop_loss'],
                'TP1':setup['target'],'Protected stop':setup['cover']['protected_stop'],'Status':'Pending'})
        a,b,c = st.columns(3)
        for col,label,value in [(a,'Achieved','Profitable'),(b,'Not Achieved','Loss'),(c,'Break-even','Break-even')]:
            if col.button(label,key='v8_result_'+key+'_'+value,use_container_width=True):
                try:
                    archive.update_verification(key,'Yes',value)
                except Exception as exc:
                    st.error(str(exc))
                else:
                    st.rerun()
    else:
        st.caption('No pending research trades. Select Taken on a saved setup to register one.')
    taken=[r for r in records if r['trade_taken']=='Yes']
    with st.expander('Actual Trade Records',expanded=False):
        show_table(st,pd,research+[actual_row(r) for r in all_rows],TRADE_COLUMNS+['Record Type'],'No records.',key='actual')
    with st.expander('Record Trade Execution', expanded=False):
        eligible=[r for r in journal.list_trades() if r['status'] in ('PENDING','ACTIVE')]
        if eligible:
            key=st.selectbox('Approved trade',[r['signal_id'] for r in eligible]); r=next(r for r in eligible if r['signal_id']==key)
            with st.form('execution_'+key+'_'+r['status']):
                ts=st.text_input('Execution timestamp (ISO 8601 with timezone)',datetime.now(timezone.utc).isoformat())
                price=st.text_input('Actual fill price' if r['status']=='PENDING' else 'Actual exit price')
                if r['status']=='PENDING': qty=st.text_input('Quantity (BTC)')
                else:
                    fees=st.text_input('Total fees (USD)','0'); funding=st.text_input('Funding cost (USD; negative for credit)','0'); outcome=st.selectbox('Exit reason',['TARGET','STOP','COVER','MANUAL','TIMEOUT'])
                submit=st.form_submit_button('Save trade record')
            if submit:
                try:
                    if r['status']=='PENDING': journal.record_fill(key,price,qty,ts)
                    else: journal.close_trade(key,price,ts,fees,funding,outcome)
                    st.rerun()
                except Exception as exc: st.error(str(exc))
            if r['status']=='PENDING':
                reason=st.text_input('Cancellation reason')
                if st.button('Cancel pending trade'):
                    try: journal.cancel_trade(key,reason); st.rerun()
                    except Exception as exc: st.error(str(exc))
        else: st.caption('Execution recording requires an approved actual trade. Diagnostic intentions cannot be promoted.')
    all_rows=journal.list_trades(include_archived=True)
    with st.expander('Trading Performance', expanded=False):
        report_periods(st,pd,journal,all_rows,research,'performance')
    with st.expander('Five-Strategy Performance', expanded=False):
        report_periods(st,pd,journal,all_rows,research,'strategy')
    with st.expander('Monthly Performance', expanded=False):
        report_periods(st,pd,journal,all_rows,research,'monthly')
    with st.expander('Losing Trade Analysis', expanded=False):
        losses=[dict(actual_row(r),**{'Date & Time':r['exit_time'],'Actual Entry':r['fill_price'],'Actual Exit':r['exit_price'],'Exit Reason':r['outcome']}) for r in journal.losing_trades()]
        show_table(st,pd,losses+[r for r in research if r['Result']=='Not Achieved'],TRADE_COLUMNS+['Record Type','Actual Entry','Actual Exit','Exit Reason'],'No losing trades.',key='losses')
    with st.expander('Trade Execution History', expanded=False):
        history=[dict(actual_row(r),**{'Trade ID':r['signal_id'],'Actual Entry':r['fill_price'],'Actual Exit':r['exit_price'],'Quantity (BTC)':r['quantity_btc'],'Trading Fees':r['fees_usd'],'Funding Cost':r['funding_cost_usd'],'Gross P&L':r['gross_usd'],'Closing Time':display_time(r['exit_time']) if r['exit_time'] else None}) for r in all_rows]
        history += [dict(research_row(r),**{'Trade ID':r['id']}) for r in taken]
        show_table(st,pd,history,['Trade ID']+TRADE_COLUMNS+['Record Type','Actual Entry','Actual Exit','Quantity (BTC)','Trading Fees','Funding Cost','Gross P&L','Closing Time'],'No history.',key='history')
        older={r['id']:r for r in taken if r['trade_result']=='Pending' and period(r['decision_time'])!=current_month()}
        if older:
            key=st.selectbox('Older unresolved research trade',list(older),format_func=lambda k: older[k]['decision_time']+' · '+older[k]['direction']+' · '+k[:8],key='older_pending')
            outcome=st.selectbox('Reported outcome',['Profitable','Loss','Break-even'],key='older_outcome')
            if st.button('Update historical research outcome',key='older_save'):
                archive.update_verification(key,'Yes',outcome); st.rerun()
        if all_rows:
            key=st.selectbox('Signal ID',[r['signal_id'] for r in all_rows]); diagnostics(journal.events(key))
    with st.expander('Archived Trades', expanded=False):
        show_table(st,pd,[dict(actual_row(r),**{'Trade ID':r['signal_id'],'Final Status':r['status'],'Restore':'Available'}) for r in all_rows if r['archived']],['Trade ID','Date & Time','Strategy','Direction','Entry','Stop Loss','Target','Final Status','Result','Net P&L','Restore'],'No archived trades yet.',key='archive')
        terminal=[r for r in all_rows if r['status'] in ('CLOSED','CANCELLED')]
        if terminal:
            key=st.selectbox('Archive or restore',[r['signal_id'] for r in terminal]); r=next(r for r in terminal if r['signal_id']==key)
            if st.button('Restore' if r['archived'] else 'Archive'):
                journal.archive_trade(key,not r['archived']); st.rerun()

TRADE_COLUMNS=['Date & Time','Strategy','Direction','Entry','Stop Loss','Target','Cover','Status','Result','Net P&L']
PERF_COLUMNS=['Total Trades','Profitable','Loss','Break-even','Win Rate (%)','Gross Profit','Gross Loss','Net P&L','Profit Factor']
def display_time(value):
    return parse_time(value).strftime('%d %b %Y %H:%M:%S IST')
def parse_time(value):
    from datetime import timedelta
    dt=datetime.fromisoformat(str(value).replace('Z','+00:00'))
    if dt.tzinfo is None: raise ValueError('Journal timestamp must include timezone')
    return dt.astimezone(timezone(timedelta(hours=5,minutes=30)))
def period(value): return parse_time(value).strftime('%Y-%m')
def current_month(): return period(datetime.now(timezone.utc).isoformat())
def matches(month,selected): return selected is None or month.startswith(selected)
def choose_period(st,months,key,year_only=False,month_only=False):
    now=current_month(); years=sorted({m[:4] for m in months}|{now[:4]},reverse=True)
    year=st.selectbox('Year',years,index=years.index(now[:4]),key='v10_'+key+'_year')
    if year_only: return year
    import calendar
    options=([] if month_only else ['Full year'])+[f'{i:02d}' for i in range(1,13)]
    default=now[5:] if year==now[:4] or month_only else 'Full year'
    month=st.selectbox('Month',options,index=options.index(default),format_func=lambda v:v if v=='Full year' else calendar.month_name[int(v)],key='v10_'+key+'_month_'+year)
    return year if month=='Full year' else year+'-'+month

def raw_table(st,pd,rows,columns):
    frame=pd.DataFrame(rows,columns=columns)
    if 'Date & Time' in frame: frame['Date & Time']=frame['Date & Time'].map(display_time)
    st.dataframe(frame,hide_index=True,use_container_width=True,column_config={c:st.column_config.Column(width='medium') for c in columns})
def show_table(st,pd,rows,columns,empty,key='pending',fixed=False):
    selected=current_month() if fixed else choose_period(st,[period(r['Date & Time']) for r in rows],key)
    filtered=[r for r in rows if matches(period(r['Date & Time']),selected)]
    if not filtered: st.caption(empty)
    else: raw_table(st,pd,sorted(filtered,key=lambda r:parse_time(r['Date & Time']),reverse=True),columns)
def report_periods(st,pd,journal,actual,research,mode):
    closed=[r for r in actual if r['status']=='CLOSED']
    unresolved=[r for r in actual if r['status'] in ('PENDING','ACTIVE')]
    selected=choose_period(st,[period(r['exit_time']) for r in closed]+[period(r['fill_time'] or r['decision_time']) for r in unresolved]+[period(r['Date & Time']) for r in research],mode)
    groups=([selected+'-'+f'{i:02d}' for i in range(1,13)] if mode=='monthly' and len(selected)==4 else [selected])
    strategies=['ORIGINAL_WICK','CONTINUATION','PULLBACK','REVERSAL','IMPULSE_PULLBACK'] if mode=='strategy' else ['All']
    rows=[]
    for group in groups:
        for k in strategies:
            a=[r for r in closed if matches(period(r['exit_time']),group) and (k=='All' or r['strategy']==k)]
            b=[r for r in research if matches(period(r['Date & Time']),group) and (k=='All' or r['Strategy']==k)]
            pending_count=sum(matches(period(r['fill_time'] or r['decision_time']),group) and (k=='All' or r['strategy']==k) for r in unresolved)
            m=journal._metrics(a); vals=[float(r['net_usd']) for r in a]; counts={v:sum(r['Result']==v for r in b) for v in ['Pending','Achieved','Not Achieved','Break-even']}; n=len(b)-counts['Pending']
            rows.append({'Period':group,'Strategy':k,'Record Type':'Research','Trades':len(b),**counts,'Win Rate (%)':100*counts['Achieved']/n if n else None})
            rows.append({'Period':group,'Strategy':k,'Record Type':'Actual','Trades':m['total_trades'],'Pending':pending_count,'Achieved':m['wins'],'Not Achieved':m['losses'],'Break-even':m['breakeven'],'Win Rate (%)':m['win_rate_pct'],'Net P&L':m['net_pnl_usd'],'Profit Factor':m['profit_factor'] if m['profit_factor'] is not None else m['profit_factor_status'],'Gross Profit':sum(v for v in vals if v>0),'Gross Loss':-sum(v for v in vals if v<0),'Maximum Drawdown':m['max_drawdown_usd']})
    raw_table(st,pd,rows,['Period','Strategy','Record Type','Trades','Pending','Achieved','Not Achieved','Break-even','Win Rate (%)','Net P&L','Profit Factor','Gross Profit','Gross Loss','Maximum Drawdown'])
def actual_row(r):
    net=float(r['net_usd']) if r['net_usd'] is not None else None
    return {'Date & Time':r['fill_time'] or r['decision_time'],'Record Type':'Actual','Strategy':r['strategy'],'Direction':r['direction'],'Entry':r['entry'],'Stop Loss':r['stop_loss'],'Target':r['target'],'Cover':r['cover_stop'],'Status':r['status'].title(),'Result':('Profitable' if net>0 else 'Loss' if net<0 else 'Break-even') if net is not None else 'Pending' if r['status']!='CANCELLED' else 'Not applicable','Net P&L':net}
def research_row(r):
    s=json.loads(r['snapshot'])['card']['trade_setup']; result={'Pending':'Pending','Profitable':'Achieved','Loss':'Not Achieved','Break-even':'Break-even'}[r['trade_result']]
    return {'Date & Time':r['decision_time'],'Record Type':'Research','Strategy':s['strategy'],'Direction':r['direction'],'Entry':s['entry'],'Stop Loss':s['stop_loss'],'Target':s['target'],'Cover':s['cover']['protected_stop'],'Status':result,'Result':result,'Net P&L':None}
