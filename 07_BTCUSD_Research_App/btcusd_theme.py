"""File 07: approved BTCUSD compact terminal presentation helpers.
No market inference, persistence or execution. Run with streamlit for preview.
"""
from html import escape

PALETTES = {
    'Dark': dict(bg='#0b1120', panel='#151f30', sub='#1e293b', fg='#f1f5f9', muted='#94a3b8', border='#334155', hover='#334155', focus='#60a5fa'),
    'Light': dict(bg='#f1f5f9', panel='#ffffff', sub='#e2e8f0', fg='#17212f', muted='#475569', border='#cbd5e1', hover='#cbd5e1', focus='#1d4ed8'),
}
PAGES = ('Trading Setup', 'Trade Journal', 'Settings')
TIMEFRAMES = ('15M', '1H', '4H')

def apply_theme(theme='Dark', device='Auto'):
    import streamlit as st
    if theme not in PALETTES or device not in ('Auto','Desktop','Mobile'):
        raise ValueError('Unsupported theme or display mode')
    variables = ';'.join(f'--{k}:{v}' for k,v in PALETTES[theme].items())
    mobile = '.stMainBlockContainer{max-width:430px!important;padding:10px!important}' if device=='Mobile' else ''
    st.markdown(f'''<style>
    .stApp {{{variables};background:var(--bg);color:var(--fg);color-scheme:{theme.lower()};font:14px system-ui}}
    .stMainBlockContainer {{padding:18px;max-width:100%}}
    [data-testid="stSidebar"] {{background:var(--panel);width:166px!important;min-width:166px!important}}
    [data-testid="stSidebar"] button {{font-size:12px;min-height:34px;padding:7px 9px}}
    [data-testid="stHeader"] {{background:var(--panel)}}
    .stApp h1,.stApp h2,.stApp h3,.stApp p,.stApp label {{color:var(--fg)}}
    .stApp h1 {{font-size:24px}} .stApp h2 {{font-size:18px}} .stApp h3 {{font-size:14px}}
    .stApp button {{background:var(--sub);color:var(--fg);border:1px solid var(--border);border-radius:7px}}
    .stApp button[kind="primary"] {{background:#1d4ed8;color:white}}
    .stApp button:disabled {{opacity:.5}}
    .stApp button:focus-visible {{outline:2px solid var(--focus);outline-offset:3px}}
    .stApp [data-baseweb="select"] > div,.stApp input {{background:var(--panel);color:var(--fg)}}
    [data-testid="stFileUploaderDropzone"], [data-testid="stExpander"], [data-testid="stVerticalBlockBorderWrapper"] {{background:var(--panel);border-color:var(--border);border-radius:10px}}
    .btc-header {{display:flex;align-items:center;gap:12px;padding:16px;background:var(--panel);border-bottom:1px solid var(--border)}}
    .btc-header strong {{font-size:18px}} .btc-muted {{color:var(--muted);font-size:12px}}
    .btc-grid {{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin:12px 0}}
    .btc-field {{background:var(--sub);padding:12px;border-radius:7px;overflow-wrap:anywhere}}
    .btc-field b {{display:block;font-size:20px;margin-top:5px;color:var(--fg)}}
    .btc-panel {{background:var(--panel);border:1px solid var(--border);border-radius:10px;padding:16px;margin-bottom:12px}}
    @media(max-width:760px) {{.btc-grid{{grid-template-columns:repeat(2,minmax(0,1fr))}} .stMainBlockContainer{{padding:10px}}}}
    {mobile}
    </style>''', unsafe_allow_html=True)

def header():
    import streamlit as st
    st.markdown('<div class="btc-header"><span style="color:#f59e0b;font-size:28px">₿</span><div><strong>BTCUSD TERMINAL</strong><br><span class="btc-muted">ML + DL · V3 Research</span></div></div>', unsafe_allow_html=True)

def fields(values):
    import streamlit as st
    cards = ''.join(f'<div class="btc-field"><span class="btc-muted">{escape(str(k))}</span><b>{escape(str(v) if v is not None else "—")}</b></div>' for k,v in values.items())
    st.markdown(f'<div class="btc-grid">{cards}</div>', unsafe_allow_html=True)

def controls():
    import streamlit as st
    with st.sidebar:
        st.caption('WORKSPACE')
        page = st.radio('Workspace', PAGES, label_visibility='collapsed', key='btc_page')
        theme = st.selectbox('Theme', tuple(PALETTES), key='btc_theme')
        device = st.selectbox('Display mode', ('Auto','Desktop','Mobile'), key='btc_device')
    apply_theme(theme, device)
    header()
    return page, theme, device

def preview():
    import streamlit as st
    st.set_page_config(page_title='BTCUSD Terminal V3', page_icon='₿', layout='wide')
    page, theme, device = controls()
    st.caption('Theme preview · Backend not connected')
    if page == 'Trading Setup':
        st.title('BTCUSD.P')
        st.caption('Bitcoin perpetual · Delta Exchange')
        with st.container(border=True):
            st.subheader('MARKET INPUT')
            files = st.file_uploader('Upload screenshots', type=['png','jpg','jpeg','webp'], accept_multiple_files=True, help='Select 15M, 1H and 4H charts together')
            st.caption(f'{len(files)}/3 files · OCR pending')
            fields({tf:'Not verified' for tf in TIMEFRAMES})
            with st.expander('OCR & data verification'):
                st.caption('Shared analysis date & time: Not detected')
                for tf in TIMEFRAMES:
                    st.markdown(f'**{tf} · Not verified**')
                    fields(dict.fromkeys(('Symbol','Timeframe','Timestamp','Open','High','Low','Close','Volume','Candle status')))
            st.button('Analyze market', type='primary', disabled=True)
        cols = st.columns([2,1]) if device!='Mobile' else [st.container(),st.container()]
        with cols[0]:
            with st.container(border=True):
                st.subheader('Market chart')
                st.radio('Timeframe', TIMEFRAMES, horizontal=True)
                st.info('Awaiting verified market data')
                st.checkbox('Show trade levels', value=True)
        with cols[1]:
            with st.container(border=True):
                st.caption('OFFICIAL TRADING SETUP')
                st.subheader('Awaiting analysis')
                st.caption('Strategy: —')
                fields(dict.fromkeys(('Entry zone','Stop-loss','Target','Cover trigger','Cover stop','Risk–reward')))
                st.caption('Model confidence: —')
                st.button('Save to journal', disabled=True)
        for title, labels in [('4H · Market regime',('Trend','ADX','DI bias')),('1H · Market structure',('Support','Resistance','ATR')),('15M · Entry execution',('Momentum','Volume','Wick risk'))]:
            with st.container(border=True):
                st.markdown(f'**{title}**'); fields(dict.fromkeys(labels))
        for title, labels in [('Market structure & strategy',('Trend','Selected strategy','Support / resistance')),('ML + DL intelligence',('Direction reasoning','Sequence analysis','Entry optimization')),('Risk management & invalidation',('Wick risk','Invalidation','Move quality')),('Historical verification',('Comparable setups','Outcomes','Net performance'))]:
            with st.expander(title): fields(dict.fromkeys(labels))
    elif page == 'Trade Journal':
        st.title(page)
        fields(dict.fromkeys(('Net P&L','Total trades','Win rate','Profit factor','Active trades','Max drawdown')))
        st.subheader('Cumulative net performance'); st.caption('No recorded trades')
        st.subheader('Trade records'); st.radio('Status',('All','Pending','Active','Closed','Cancelled'),horizontal=True); st.caption('No trades recorded')
        for title, labels in [('Five-strategy performance',('Original wick','Continuation','Pullback','Reversal','Impulse pullback')),('Trade outcome verification',('Entry','Target / SL','Cover','Costs')),('Losing trade analysis',('Direction','Entry','Stop-loss','Target')),('Monthly performance',('Gross points','Net points','Execution count')),('Archived trades',('Records',))]:
            with st.expander(title): fields(dict.fromkeys(labels))
    else:
        st.title('Settings'); st.subheader('Application information')
        st.write('Market: BTCUSD Perpetual'); st.write('Timeframes: 15M / 1H / 4H'); st.write('Timezone: IST / UTC'); st.write('Execution: Analyzer only'); st.write('Backend: Not connected')
    st.caption('Research terminal · No automated execution')

if __name__ == '__main__':
    preview()
