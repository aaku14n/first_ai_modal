"""Persistent readable attempt names, separate from immutable run identities."""
import json
from datetime import datetime
from pathlib import Path
import sqlite3
from zoneinfo import ZoneInfo


def reserve_label(root, identity, now=None):
    path = Path(root) / 'run-names.sqlite3'
    path.parent.mkdir(parents=True, exist_ok=True)
    day = (now or datetime.now(ZoneInfo('Asia/Kolkata'))).astimezone(ZoneInfo('Asia/Kolkata')).date().isoformat()
    key = json.dumps(identity, sort_keys=True)
    with sqlite3.connect(path, timeout=10) as db:
        db.execute('CREATE TABLE IF NOT EXISTS names(identity TEXT PRIMARY KEY, day TEXT, attempt INTEGER, label TEXT, UNIQUE(day,attempt))')
        db.execute('BEGIN IMMEDIATE')
        old = db.execute('SELECT label FROM names WHERE identity=?', (key,)).fetchone()
        if old: return old[0]
        number = db.execute('SELECT COALESCE(MAX(attempt),0)+1 FROM names WHERE day=?', (day,)).fetchone()[0]
        label = f'Hindi TTS · {day} · Try {number:02d}'
        db.execute('INSERT INTO names VALUES(?,?,?,?)', (key, day, number, label))
        return label
