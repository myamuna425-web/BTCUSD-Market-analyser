"""BTCUSD research journal. Manual recorded fills only; no order execution.
SQLite local persistence. Prices/quantity/costs use Decimal; USD linear P&L.
"""
import sqlite3
import json
from pathlib import Path
from decimal import Decimal
from datetime import datetime, timezone
from contextlib import contextmanager
import tempfile

VERSION = '3.0.0'
STRATEGIES = ('ORIGINAL_WICK','CONTINUATION','PULLBACK','REVERSAL','IMPULSE_PULLBACK')
STATUSES = ('PENDING','ACTIVE','CLOSED','CANCELLED')

def number(value, positive=False):
    if isinstance(value, bool):
        raise ValueError('Boolean is not a number')
    d = Decimal(str(value))
    if not d.is_finite() or (positive and d <= 0):
        raise ValueError('Invalid numeric value')
    return d

def stamp(value):
    d = datetime.fromisoformat(str(value).replace('Z','+00:00'))
    if d.tzinfo is None:
        raise ValueError('Timezone required')
    return d.astimezone(timezone.utc).isoformat(timespec='microseconds')

def now():
    return datetime.now(timezone.utc).isoformat(timespec='microseconds')

class ResearchJournal:
    def __init__(self, path='research_journal.sqlite3'):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._db() as db:
            db.execute('''CREATE TABLE IF NOT EXISTS trades (
                signal_id TEXT PRIMARY KEY, decision_time TEXT NOT NULL,
                strategy TEXT NOT NULL, direction TEXT NOT NULL,
                entry TEXT NOT NULL, stop_loss TEXT NOT NULL, target TEXT NOT NULL,
                cover_trigger TEXT, cover_stop TEXT, status TEXT NOT NULL,
                snapshot TEXT NOT NULL, fill_time TEXT, fill_price TEXT,
                quantity_btc TEXT, exit_time TEXT, exit_price TEXT,
                fees_usd TEXT, funding_cost_usd TEXT, gross_usd TEXT, net_usd TEXT,
                outcome TEXT, archived INTEGER NOT NULL DEFAULT 0)''')
            db.execute('''CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY, signal_id TEXT NOT NULL REFERENCES trades(signal_id),
                recorded_at TEXT NOT NULL, action TEXT NOT NULL, payload TEXT NOT NULL)''')

    @contextmanager
    def _db(self):
        db = sqlite3.connect(self.path, timeout=15)
        db.row_factory = sqlite3.Row
        db.execute('PRAGMA foreign_keys=ON')
        try:
            db.execute('BEGIN IMMEDIATE')
            yield db
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    def _event(self, db, key, action, payload):
        db.execute('INSERT INTO events(signal_id,recorded_at,action,payload) VALUES(?,?,?,?)',
                   (key, now(), action, json.dumps(payload, default=str, allow_nan=False)))

    def _get(self, db, key):
        row = db.execute('SELECT * FROM trades WHERE signal_id=?',(key,)).fetchone()
        if row is None: raise KeyError(key)
        return dict(row)

    def save_setup(self, setup):
        """Accept explicit mapping from application adapter; only approved setups."""
        if setup.get('production_ready') is not True or setup.get('diagnostic_only') is not False:
            raise ValueError('Unapproved or diagnostic setup')
        key = str(setup['signal_id']).strip()
        if not key: raise ValueError('Signal ID required')
        strategy, side = setup['strategy'], setup['direction']
        if strategy not in STRATEGIES or side not in ('BUY','SELL'):
            raise ValueError('Invalid strategy or direction')
        e,s,t = [number(setup[k],True) for k in ('entry','stop_loss','target')]
        if not (s<e<t if side=='BUY' else t<e<s): raise ValueError('Invalid setup geometry')
        trigger, cover = [None if setup.get(k) is None else number(setup[k],True) for k in ('cover_trigger','cover_stop')]
        if (trigger is None) != (cover is None): raise ValueError('Incomplete cover levels')
        if trigger is not None and not (s<cover<trigger<=t and e<trigger if side=='BUY' else t<=trigger<cover<s and trigger<e):
            raise ValueError('Invalid cover geometry')
        snapshot = json.dumps(dict(setup),default=str,sort_keys=True,allow_nan=False)
        with self._db() as db:
            db.execute('''INSERT INTO trades(signal_id,decision_time,strategy,direction,entry,stop_loss,target,cover_trigger,cover_stop,status,snapshot)
                VALUES(?,?,?,?,?,?,?,?,?,?,?)''',(key,stamp(setup['decision_time']),strategy,side,str(e),str(s),str(t),None if trigger is None else str(trigger),None if cover is None else str(cover),'PENDING',snapshot))
            self._event(db,key,'SAVE',setup)
        return key

    def record_fill(self, key, price, quantity_btc, fill_time):
        p,q,ts = number(price,True),number(quantity_btc,True),stamp(fill_time)
        with self._db() as db:
            r=self._get(db,key)
            if r['status']!='PENDING' or ts<r['decision_time']: raise ValueError('Invalid fill transition/time')
            db.execute('UPDATE trades SET status=?,fill_price=?,quantity_btc=?,fill_time=? WHERE signal_id=?',('ACTIVE',str(p),str(q),ts,key))
            self._event(db,key,'FILL',{'price':p,'quantity_btc':q,'time':ts})

    def close_trade(self,key,price,exit_time,fees_usd,funding_cost_usd,outcome):
        p,ts,fees,funding=number(price,True),stamp(exit_time),number(fees_usd),number(funding_cost_usd)
        if fees<0: raise ValueError('Fees must be nonnegative')
        if outcome not in ('TARGET','STOP','COVER','MANUAL','TIMEOUT'): raise ValueError('Unknown outcome')
        with self._db() as db:
            r=self._get(db,key)
            if r['status']!='ACTIVE' or ts<r['fill_time']: raise ValueError('Invalid close transition/time')
            gross=(p-number(r['fill_price']))*number(r['quantity_btc'])*(1 if r['direction']=='BUY' else -1)
            net=gross-fees-funding
            db.execute('''UPDATE trades SET status=?,exit_price=?,exit_time=?,fees_usd=?,funding_cost_usd=?,gross_usd=?,net_usd=?,outcome=? WHERE signal_id=?''',('CLOSED',str(p),ts,str(fees),str(funding),str(gross),str(net),outcome,key))
            self._event(db,key,'CLOSE',{'price':p,'time':ts,'fees':fees,'funding_cost':funding,'outcome':outcome})
        return net

    def cancel_trade(self,key,reason):
        if not str(reason).strip(): raise ValueError('Reason required')
        with self._db() as db:
            if self._get(db,key)['status']!='PENDING': raise ValueError('Only pending trades may be cancelled')
            db.execute("UPDATE trades SET status='CANCELLED' WHERE signal_id=?",(key,))
            self._event(db,key,'CANCEL',{'reason':reason})

    def archive_trade(self,key,archived=True):
        with self._db() as db:
            if self._get(db,key)['status'] not in ('CLOSED','CANCELLED'): raise ValueError('Only terminal records may be archived')
            db.execute('UPDATE trades SET archived=? WHERE signal_id=?',(int(bool(archived)),key))
            self._event(db,key,'ARCHIVE' if archived else 'RESTORE',{})

    def list_trades(self,status='ALL',include_archived=False):
        status=status.upper()
        if status not in ('ALL',)+STATUSES: raise ValueError('Unknown status')
        sql='SELECT * FROM trades WHERE 1=1'; args=[]
        if status!='ALL': sql+=' AND status=?'; args.append(status)
        if not include_archived: sql+=' AND archived=0'
        with self._db() as db:
            return [dict(r) for r in db.execute(sql+' ORDER BY decision_time,signal_id',args)]

    def events(self,key):
        with self._db() as db:
            return [dict(r) for r in db.execute('SELECT * FROM events WHERE signal_id=? ORDER BY id',(key,))]

    @staticmethod
    def _metrics(rows):
        closed=sorted((r for r in rows if r['status']=='CLOSED'),key=lambda r:(r['exit_time'],r['signal_id']))
        values=[number(r['net_usd']) for r in closed]
        wins=sum(v>0 for v in values); losses=sum(v<0 for v in values)
        gain=sum((v for v in values if v>0),Decimal(0)); loss=-sum((v for v in values if v<0),Decimal(0))
        equity=peak=drawdown=Decimal(0); curve=[]
        # Aggregate simultaneous exits to avoid artificial ordering drawdown.
        from itertools import groupby
        for ts, group in groupby(closed,key=lambda r:r['exit_time']):
            equity+=sum((number(r['net_usd']) for r in group),Decimal(0))
            peak=max(peak,equity); drawdown=max(drawdown,peak-equity)
            curve.append({'time':ts,'cumulative_net_usd':float(equity)})
        return {'net_pnl_usd':float(equity),'total_trades':len(closed),'wins':wins,'losses':losses,'breakeven':len(closed)-wins-losses,'win_rate_pct':100*wins/len(closed) if closed else None,'profit_factor':float(gain/loss) if loss else None,'profit_factor_status':'FINITE' if loss else ('INFINITE' if gain else 'UNDEFINED'),'active_trades':sum(r['status']=='ACTIVE' for r in rows),'pending_trades':sum(r['status']=='PENDING' for r in rows),'max_drawdown_usd':float(drawdown),'equity_curve':curve}

    def metrics(self):
        return self._metrics(self.list_trades(include_archived=True))

    def strategy_performance(self):
        rows=self.list_trades(include_archived=True)
        return {s:self._metrics([r for r in rows if r['strategy']==s]) for s in STRATEGIES}

    def monthly_performance(self):
        rows=self.list_trades('CLOSED',True)
        return {m:self._metrics([r for r in rows if r['exit_time'][:7]==m]) for m in sorted({r['exit_time'][:7] for r in rows})}

    def losing_trades(self):
        return [r for r in self.list_trades('CLOSED',True) if number(r['net_usd'])<0]


def self_test():
    with tempfile.TemporaryDirectory() as tmp:
        j=ResearchJournal(Path(tmp)/'test.sqlite3')
        ts='2026-01-01T00:00:00+00:00'
        base=dict(signal_id='a',decision_time=ts,strategy='ORIGINAL_WICK',direction='BUY',entry=100,stop_loss=90,target=120,production_ready=True,diagnostic_only=False)
        assert j.metrics()['total_trades']==0
        j.save_setup(base); assert j.metrics()['pending_trades']==1
        j.record_fill('a',100,2,ts); assert j.metrics()['active_trades']==1
        assert j.close_trade('a',120,'2026-01-01T01:00:00+00:00',2,1,'TARGET')==37
        j.save_setup(dict(base,signal_id='b',direction='SELL',stop_loss=110,target=80))
        j.record_fill('b',100,1,ts)
        assert j.close_trade('b',110,'2026-01-01T02:00:00+00:00',1,-1,'STOP')==-10
        assert j.metrics()['net_pnl_usd']==27
        assert j.metrics()['max_drawdown_usd']==10
        assert j.metrics()['profit_factor']==3.7
        j.archive_trade('a'); assert len(j.list_trades())==1 and j.metrics()['total_trades']==2
        assert len(j.losing_trades())==1 and len(j.events('a'))==4
        assert j.monthly_performance()['2026-01']['total_trades']==2
        j.save_setup(dict(base,signal_id='c')); j.cancel_trade('c','Manual cancellation')
        for invalid in (dict(base,signal_id='d',production_ready=False),dict(base,signal_id='e',stop_loss=130)):
            try: j.save_setup(invalid)
            except ValueError: pass
            else: raise AssertionError('Invalid setup accepted')
        try: j.record_fill('c',100,1,ts)
        except ValueError: pass
        else: raise AssertionError('Cancelled fill accepted')
        assert ResearchJournal(j.path).metrics()['net_pnl_usd']==27
    print('FILE 08 — JOURNAL SELF-TEST: PASS')
    print('Synthetic lifecycle, P&L, persistence, archive and rejection checks passed.')
    print('Live execution: disabled; application integration: pending.')

if __name__=='__main__':
    self_test()
