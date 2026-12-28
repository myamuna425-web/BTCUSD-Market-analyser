"""Historical staging UI only. No live or prospective inference."""
import hashlib
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parent
# Streamlit Cloud does not execute launch.bat. Keep root-first registered integration imports.
import sys
for _module_dir in reversed((ROOT, ROOT / "07_BTCUSD_Research_App", ROOT / "10_ML_DL_Integration", ROOT / "11_OCR_Development")):
    _module_path = str(_module_dir)
    if _module_path in sys.path:
        sys.path.remove(_module_path)
    sys.path.insert(0, _module_path)
TFS = ('15M','1H','4H')
def fingerprint(images):
    return tuple((name,hashlib.sha256(data).hexdigest()) for name,data in images)

def display_value(value, label=""):
    """Format only for display; never mutate engine values."""
    if value is None: return "Unavailable"
    if isinstance(value, bool): return "Yes" if value else "No"
    if isinstance(value, (int, float)):
        if label in ("Entry", "Stop loss", "TP1", "Invalidation", "Cover trigger", "Protected stop"):
            return f"{value:,.8f}".rstrip("0").rstrip(".")
        return f"{value:,.2f}" + ("x" if label == "Volume ratio" else "")
    if isinstance(value, str) and value.isupper() and "_" in value:
        return value.replace("_", " ").capitalize()
    return str(value)

def clear_trade_setup(state):
    # Only transient analysis state; never touch journal or model cache.
    state.pop("stage55_result", None)
    state.pop("general_market", None)
    state.pop("stage55_key", None)
    state.pop("validation_timing", None)


def main():
    import streamlit as st
    import pandas as pd
    from btcusd_theme import controls, fields as original_fields
    from research_journal import ResearchJournal
    from feature_engineering import build_timeframes
    from integrated_engine import IntegratedEngine
    st.set_page_config(page_title="BTCUSD Terminal V3 — Staging",page_icon="₿",layout="wide")
    page, theme, device = controls()
    from html import escape
    # Explicit paired colors, independent of Streamlit's native theme.
    dark = str(theme).strip().lower() != "light"
    fg, muted, bg, edge = ("#F1F5F9", "#CBD5E1", "#151D2C", "#475569") if dark else ("#172033", "#334155", "#FFFFFF", "#CBD5E1")
    st.markdown(f'<style>[data-testid="stExpander"] summary {{background:{bg} !important;color:{fg} !important;}} [data-testid="stExpander"] summary * {{color:{fg} !important;}}</style>',unsafe_allow_html=True)
    def fields(values):
        rows = []
        for label, value in values.items():
            rows.append(f'<div style="display:flex;flex-wrap:wrap;justify-content:space-between;gap:4px 16px;padding:6px 0;border-bottom:1px solid {edge};font-size:14px;line-height:1.5"><span style="color:{muted} !important">{escape(str(label))}</span><span style="color:{fg} !important;font-weight:600;overflow-wrap:anywhere;min-width:0">{escape(display_value(value, label))}</span></div>')
        st.markdown(f'<div style="background:{bg} !important;color:{fg} !important;padding:10px 14px;border-radius:8px">'+''.join(rows)+'</div>', unsafe_allow_html=True)
    def diagnostics(value):
        raw = escape(json.dumps(value, indent=2, default=str))
        st.markdown(f'<pre style="background:{bg} !important;color:{fg} !important;border:1px solid {edge};padding:12px;border-radius:8px;white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px">{raw}</pre>', unsafe_allow_html=True)
    @st.cache_resource
    def engine():
        obj=IntegratedEngine(project_root=ROOT,trusted_local_models=True)
        obj.load_models()
        return obj
    @st.cache_resource
    def graph_engine():
        from staging_graph_inference import StagingGraphAdapter
        return StagingGraphAdapter(ROOT)
    if page == "Trading Setup":
        heading, refresh = st.columns([4,1])
        heading.title("BTCUSD.P")
        if refresh.button("Refresh", key="refresh_trade_setup"):
            clear_trade_setup(st.session_state)
            st.rerun()
        st.caption("Delta Exchange · Historical research only · Live inference blocked")
        with st.container(border=True):
            st.subheader("MARKET INPUT")
            state=st.session_state
            locked=bool(state.get('stage55_result') or state.get('general_market'))
            mode=st.radio('Analysis mode', ['Historical engine test','Current market validation'], horizontal=True, index=['Historical engine test','Current market validation'].index(state.get('retained_mode','Historical engine test')), disabled=locked)
            state['retained_mode']=mode
            st.caption('Desktop screenshots select the market hour using original Windows filenames (IST), OCR clocks and validated API history. Mobile screenshots support OCR and bounded API market validation; historical model inference remains blocked pending independent capture verification. Without screenshots, Settings selects a standalone historical test. Current validation never generates a trade.')
            uploads=st.file_uploader("Upload BTCUSD screenshots",type=["png","jpg","jpeg","webp"],accept_multiple_files=True,key='setup_uploads_'+str(state.get('upload_generation',0)),disabled=locked) or []
            if uploads and not locked:
                state['retained_images']=[(u.name,u.getvalue()) for u in uploads]
            images=state.get('retained_images',[])
            if st.button('Clear uploaded screenshots',disabled=locked or not images):
                state.pop('retained_images',None)
                state['upload_generation']=state.get('upload_generation',0)+1
                st.rerun()
            historical_hour=state.get("historical_hour", "2026-12-06T08:00:00Z")
            if images: fields({f'Screenshot {i}': name for i,(name,_) in enumerate(images,1)})
            if not images and mode == 'Historical engine test':
                st.caption('Standalone historical decision (UTC): '+historical_hour)
            key=(mode,fingerprint(images),historical_hour if mode=='Historical engine test' and not images else None)
            valid_count=len(images)==3 and len({h for _,h in key[1]})==3
            if locked: st.caption('Current analysis retained. Click Refresh before running another analysis.')
            if st.button('Analyze Market',type='primary',disabled=locked or not (valid_count or (mode=='Historical engine test' and not images))):
                state['stage55_key']=key
                for k in ('stage55_result','general_ocr','general_market','validation_timing'): state.pop(k,None)
                try:
                    import time
                    from unified_ocr_connector import extract_images
                    from practical_market_data import get_decision_time, fetch_history, validate_history
                    start=time.perf_counter(); timings={}
                    with st.spinner('Validating market inputs...'):
                        results=extract_images(images) if images else []
                        st.session_state['general_ocr']=results
                        mobile = any(r.get('ocr_route')=='MOBILE' for r in results)
                        if mobile and not all(r.get('ocr_route')=='MOBILE' for r in results):
                            raise ValueError('Use three screenshots of the same layout')
                        if images and not mobile:
                            fs=[r['fields'] for r in results]
                            if len(fs)!=3 or {f.get('timeframe') for f in fs}!=set(TFS) or not all(f.get('symbol')=='BTCUSD' and f.get('exchange')=='DELTA' and f.get('price_mode')=='traded_visible' for f in fs):
                                raise ValueError('Expected distinct 15M, 1H, 4H Delta BTCUSD traded-price charts')
                        st.session_state['general_ocr']=results
                        timings['OCR extraction']=time.perf_counter()-start
                        phase=time.perf_counter()
                        from staging_card_context import build_card_context
                        from staging_display_context import build_display_context
                        reg=json.loads((ROOT/'Prospective_9I4D6_Registration.json').read_text(encoding='utf-8-sig'))
                        alignment='STANDALONE_HISTORICAL_TEST'
                        numerical_audit={}
                        if mobile:
                            import requests
                            from mobile_api_recovery import recover_api, fetch_candle
                            with requests.Session() as session:
                                stamp,numerical_audit=recover_api(images,results,lambda symbol,tf,start: fetch_candle(session,symbol,tf,start))
                            d=pd.Timestamp(stamp)
                            history,actual=fetch_history(d)
                            if actual!=d: raise ValueError('API decision mismatch')
                            validated=validate_history(history,d)
                            if validated['checks']!=23: raise ValueError('Market validation failed')
                            alignment=numerical_audit['alignment']
                        elif images:
                            import requests
                            from practical_market_data import fetch_batch
                            from staging_recovery_inputs import prepare_inputs
                            with requests.Session() as session:
                                d,history,validated,numerical_audit=prepare_inputs(images,results,lambda a,b: fetch_batch(session,a,b),fetch_history)
                            alignment=numerical_audit['alignment']
                        else:
                            d=pd.Timestamp(historical_hour)
                            if d.tzinfo is None or d!=d.floor('h'): raise ValueError('Expected timezone-aware whole UTC hour')
                            d=d.tz_convert('UTC')
                            history,actual=fetch_history(d)
                            if actual!=d: raise ValueError('API decision mismatch')
                            validated=validate_history(history,d)
                            if validated['checks']!=23: raise ValueError('Market validation failed')
                        market=dict(status='VALIDATION_ONLY',decision_time=d.isoformat(),checks=23,source='DELTA_API',alignment=alignment,screenshot_prices_used=False,independent_capture_verified=False,production_ready=False,trade_authorized=False)
                        market.update(numerical_audit)
                        context=build_display_context(history,d)
                        c=context['market_context']
                        structure=dict(trend=context['market_trend'],structure=context['market_structure'],bias={tf:c[tf]['bias'] for tf in TFS},support=c['1H']['support'],resistance=c['1H']['resistance'],reference_price=c['reference_price'],indicators=c)
                        st.session_state['general_market']=dict(market,market_structure=structure,model_inference=False)
                        timings['API and context']=time.perf_counter()-phase
                        state['validation_timing']=dict(seconds=time.perf_counter()-start,timings=dict(timings))
                        if not mobile and mode=='Historical engine test' and d<pd.Timestamp(reg['start']):
                            from staging_card_mapper import map_card
                            from staging_trade_presentation import present_trade
                            from cloud_registration import verify_registration
                            verify_registration(reg)
                            context=build_card_context(history,d,reg)
                            phase=time.perf_counter()
                            result=graph_engine().analyze_history(history,d,graph=True)
                            card=map_card(context,result,reg); presentation=present_trade(card)
                            verify_registration(reg)
                            timings['Engine and mapping']=time.perf_counter()-phase
                            st.session_state['stage55_result']=dict(card=card,presentation=presentation,ocr=results,market=market,seconds=time.perf_counter()-start,timings=timings)
                except Exception as exc:
                    st.session_state['general_market']=dict(st.session_state.get('general_market',{}),status='ANALYSIS_UNAVAILABLE',reason=str(exc))
            bundle=st.session_state.get('stage55_result',{})
            results=bundle.get('ocr',st.session_state.get('general_ocr',[]))
            general_market=st.session_state.get('general_market',{})
            if general_market and not bundle:
                if general_market['status']=='VALIDATION_ONLY':
                    st.caption('API market validation completed for '+general_market['decision_time'])
                    if any(r.get('ocr_route')=='MOBILE' for r in results):
                        st.info('Mobile validation only: API corroboration is not independent capture verification. ML–DL inference remains blocked.')
                    elif mode=='Current market validation':
                        st.info('Current market validation does not run ML–DL inference.')
                    else:
                        st.info('Historical inference blocked by the registered-period restriction.')
                    timing=state.get('validation_timing',{})
                    if timing:
                        st.markdown(f"**Market validation completed · {timing['seconds']:.2f} s**")
                        with st.expander('Validation processing time'):
                            fields({label:f'{seconds:.2f} s' for label,seconds in timing['timings'].items()})
                            st.caption('Measured processing only; excludes UI rendering and imports before the timer.')
                else: st.error(general_market.get('reason','Validation failed'))
            fields({tf:'Extracted; unverified context' if any(r['fields'].get('timeframe')==tf for r in results) else 'Awaiting analysis' for tf in TFS})
            with st.expander('OCR & data verification'):
                for r in results:
                    f=r['fields']
                    st.markdown(f"**{escape(str(f.get('timeframe') or 'Unknown'))} · {escape(str(r.get('ocr_route','Unknown')))}**")
                    fields({'File':r['file'], **{k.replace('_',' ').capitalize():v for k,v in f.items()}})
                if bundle: diagnostics(bundle['market'])
                elif general_market: diagnostics(general_market)
            if bundle:
                st.caption('Setup source: completed historical API candles at '+str(bundle['card']['decision_time'])+'; screenshot filename and clock align; screenshot prices are unverified display context.' if images else 'Standalone historical API test; no screenshots.')
                st.markdown(f"**Historical analysis completed · {bundle['seconds']:.2f} s**")
                with st.expander('Processing time breakdown'):
                    fields({label: f'{seconds:.2f} s' for label, seconds in bundle.get('timings', {}).items()})
                    st.caption('Measured analysis processing only; excludes UI rendering and imports before the timer.')
        card=bundle.get('card',{}); presentation=bundle.get('presentation',{}); structure=card.get('market_structure',general_market.get('market_structure',{})); indicators=structure.get('indicators',{})
        cols=st.columns([1,1]) if device!='Mobile' else [st.container(),st.container()]
        with cols[0]:
            with st.container(border=True):
                st.subheader('Market chart')
                tf=st.radio('Timeframe',TFS,horizontal=True)
                hashes={r["image_sha256"] for r in st.session_state.get("general_ocr",[]) if r["fields"].get("timeframe")==tf}
                matches=[data for _,data in images if hashlib.sha256(data).hexdigest() in hashes]
                if len(matches)==1: st.image(matches[0],caption='Screenshot — unverified context; not API decision candle')
                else: st.info('Awaiting matching screenshot')
        with cols[1]:
            with st.container(border=True):
                st.caption('DELTA ANALYSIS CARD — HISTORICAL RESEARCH ONLY')
                st.header(card.get('decision','Validation only — no trade setup' if general_market.get('status')=='VALIDATION_ONLY' else 'Analysis unavailable' if general_market.get('status')=='ANALYSIS_UNAVAILABLE' else 'Awaiting analysis'))
                if card: st.caption('Historical API decision: '+str(card['decision_time']))
                if structure:
                    fields({'Trend':structure['trend'],'1H bias':structure['bias']['1H'],'4H bias':structure['bias']['4H'],'Structure':structure['structure'],'Support':structure['support'],'Resistance':structure['resistance'],'Reference price':structure['reference_price']})
                if card:
                    st.write(card['reason'])
                    m=presentation.get('management')
                    if m:
                        s=m['setup']; c=s['cover']
                        fields({'Strategy':s['strategy'],'Entry':s['entry'],'Stop loss':s['stop_loss'],'TP1':s['target'],'TP2':'Unavailable','Cover':m['cover_label'],'Cover trigger':c['trigger_price'],'Protected stop':c['protected_stop'],'Risk points':s['risk_points'],'Reward points':s['reward_points'],'Risk–reward':f"1 : {s['gross_risk_reward']:.2f}",'Risk reduction (%)':m['risk_reduction_percent'],'Invalidation':s['invalidation'],'Entry expiry (UTC)':s['entry_expiry'],'Predicted net points':s['predicted_net_points']})
                        st.caption('Historical entry; not active. Cover is not activated.')
                        for warning in presentation['warnings']: st.markdown(f"**Warning:** {warning.replace('_',' ').capitalize()}")
                    else: st.info('No active setup for this historical decision.')
                    conf=card.get('confidence')
                    if conf: st.caption(f"Confidence: {conf['score']:.2f}% — uncalibrated; not trade success probability")
                if st.button('Save to journal',disabled=not bool(presentation.get('management'))):
                    try:
                        from staging_research_archive_v2 import ResearchArchive
                        reg=json.loads((ROOT/'Prospective_9I4D6_Registration.json').read_text(encoding='utf-8-sig'))
                        archive=ResearchArchive(ROOT/'historical_research.sqlite3')
                        if archive.save(card,reg): st.success('Historical research saved for '+card['decision_time']+'. Open Trade Journal to review it. Not an actual trade.')
                        else: st.info('This exact research setup for '+card['decision_time']+' is already saved. Upload another eligible screenshot set or use a standalone historical test.')
                    except Exception as exc: st.error(f'Research save failed: {exc}')
        for tf,title in [('4H','Market regime'),('1H','Market structure'),('15M','Entry execution')]:
            with st.container(border=True):
                st.markdown(f'**{tf} · {title}**')
                c=indicators.get(tf,{})
                fields({label:c.get(k) for label,k in [('Bias','bias'),('RSI14','rsi14'),('ADX14','adx14'),('ATR14','atr14'),('+DI','plus_di'),('-DI','minus_di'),('Volume ratio','volume_ratio'),('Volume status','volume_status'),('EMA20','ema20'),('EMA50','ema50'),('SMA200','sma200'),('Support','support'),('Resistance','resistance'),('Upper wick','upper_wick'),('Lower wick','lower_wick')]})
        for title,value in [('Market structure & strategy',structure),('ML + DL intelligence',card),('Risk management & invalidation',presentation),('Historical verification',bundle.get('market',{}))]:
            with st.expander(title):
                if value: diagnostics(value)
                else: st.caption('Awaiting historical analysis')
    elif page == "Trade Journal":
        st.title(page)
        j = ResearchJournal(ROOT / "research_journal.sqlite3")
        from staging_research_archive_v2 import ResearchArchive
        from staging_journal_panel_v10 import render
        render(st, pd, fields, diagnostics, j, ResearchArchive(ROOT/'historical_research.sqlite3'))
    else:
        st.title("Settings")
        st.subheader("Application information")
        with st.container(border=True):
            st.subheader("Historical decision selection")
            st.caption("UTC only. Historical research before registration; not a live trade timestamp.")
            with st.form("historical_hour_form"):
                selected=st.text_input("Historical decision (ISO 8601 UTC)",st.session_state.get("historical_hour","2026-12-06T08:00:00Z"))
                apply=st.form_submit_button("Apply historical decision")
            if apply:
                try:
                    d=pd.Timestamp(selected)
                    reg=json.loads((ROOT/"Prospective_9I4D6_Registration.json").read_text(encoding="utf-8-sig"))
                    if pd.isna(d) or d.tzinfo is None or d!=d.floor("h") or d>=pd.Timestamp(reg["start"]): raise ValueError("Use a timezone-aware whole hour before registration")
                    st.session_state["historical_hour"]=d.tz_convert("UTC").isoformat()
                    st.caption("Applies to the next analysis after Refresh; current setup retained.")
                    st.success("Historical decision selected: "+st.session_state["historical_hour"])
                except Exception as exc: st.error(str(exc))
        st.write("Market: BTCUSD Perpetual | Timeframes: 15M / 1H / 4H")
        st.write("Execution: Analyzer only | Official inference: blocked")
        st.warning("Local research only. Do not expose this diagnostic workspace publicly.")
        if st.button("Load original models and check compatibility"):
            try:
                with st.spinner("Loading trusted local checkpoints..."):
                    st.json(engine().get_status())
            except Exception as exc: st.error(str(exc))
        with st.expander("Historical diagnostic analysis"):
            st.caption("CSV diagnostics disabled in this staging build to protect the prospective window.")
            csv=st.file_uploader("Local 15M OHLCV CSV",type=["csv"])
            ts=st.text_input("Decision time (ISO 8601 with timezone)")
            if st.button("Run historical diagnostics",disabled=True):
                try:
                    history=pd.read_csv(csv)
                    stamp=pd.Timestamp(ts)
                    build_timeframes(history,stamp)
                    with st.spinner("Running diagnostic engine..."):
                        report=engine().analyze_history(history,stamp,diagnostic_only=True).to_dict()
                    st.json(report)
                except Exception as exc: st.error(str(exc))
    st.caption("Research terminal · Historical staging · No automated execution")

if __name__ == "__main__":
    main()
