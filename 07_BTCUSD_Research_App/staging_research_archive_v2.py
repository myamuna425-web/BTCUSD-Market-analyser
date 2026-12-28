"""Separate historical research storage; never writes to the trade database."""
import sqlite3, json, hashlib
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from staging_trade_presentation import present_trade

class ResearchArchive:
    def __init__(self, path):
        self.path = Path(path)
        if self.path.name != 'historical_research.sqlite3':
            raise ValueError('Separate research database required')
        with self._db() as db:
            db.execute('CREATE TABLE IF NOT EXISTS research_records (id TEXT PRIMARY KEY, decision_time TEXT NOT NULL, direction TEXT NOT NULL, saved_at TEXT NOT NULL, snapshot TEXT NOT NULL)')

            columns = {r[1] for r in db.execute('PRAGMA table_info(research_records)')}
            for name, default in [('trade_taken','Pending'),('trade_result','Pending')]:
                if name not in columns:
                    db.execute(f"ALTER TABLE research_records ADD COLUMN {name} TEXT NOT NULL DEFAULT '{default}'")

    def update_verification(self, key, taken, result):
        allowed = {'Pending': ('Pending',), 'No': ('Not applicable',),
                   'Yes': ('Pending','Profitable','Loss','Break-even')}
        if taken not in allowed or result not in allowed[taken]:
            raise ValueError('Invalid trade verification combination')
        with self._db() as db:
            cur = db.execute('UPDATE research_records SET trade_taken=?, trade_result=? WHERE id=?', (taken,result,key))
            if cur.rowcount != 1:
                raise KeyError(key)

    @contextmanager
    def _db(self):
        db = sqlite3.connect(self.path)
        try:
            with db:
                yield db
        finally:
            db.close()

    def save(self, card, registration):
        presentation = present_trade(card)
        d = datetime.fromisoformat(card['decision_time'])
        start = datetime.fromisoformat(registration['start'])
        if not d.tzinfo or not start.tzinfo or d >= start or card['symbol'] != 'BTCUSD':
            raise ValueError('Historical reference required')
        if card['decision'] not in ('BUY','SELL') or not presentation['management']:
            raise ValueError('Active historical research setup required')
        snapshot = json.dumps({'card':card,'presentation':presentation}, sort_keys=True, allow_nan=False)
        key = hashlib.sha256(json.dumps([card['symbol'],d.astimezone(timezone.utc).isoformat(),card['decision'],card['trade_setup']['signal_id']],sort_keys=True).encode()).hexdigest()
        with self._db() as db:
            cur = db.execute('INSERT OR IGNORE INTO research_records (id,decision_time,direction,saved_at,snapshot) VALUES (?,?,?,?,?)',(key,d.isoformat(),card['decision'],datetime.now(timezone.utc).isoformat(),snapshot))
            return cur.rowcount == 1

    def list_records(self):
        with self._db() as db:
            db.row_factory = sqlite3.Row
            return [dict(r) for r in db.execute('SELECT * FROM research_records ORDER BY decision_time DESC,id')]
