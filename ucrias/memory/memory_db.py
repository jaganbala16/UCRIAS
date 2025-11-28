# memory/memory_db.py
import sqlite3
import json
from pathlib import Path

class MemoryDB:
    def __init__(self, db_path: str = "./ucrias_outputs/memory.db"):
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self._init_tables()

    def _init_tables(self):
        c = self.conn.cursor()
        c.execute('''CREATE TABLE IF NOT EXISTS longterm (id TEXT PRIMARY KEY, created TEXT, agent TEXT, key TEXT, value TEXT)''')
        c.execute('''CREATE TABLE IF NOT EXISTS sessions (session_id TEXT, created TEXT, content TEXT)''')
        self.conn.commit()

    def write_longterm(self, agent: str, key: str, value: dict):
        import uuid, datetime
        idv = str(uuid.uuid4())
        c = self.conn.cursor()
        c.execute('INSERT INTO longterm VALUES (?,?,?,?,?)', (idv, datetime.datetime.utcnow().isoformat()+'Z', agent, key, json.dumps(value)))
        self.conn.commit()

    def read_longterm(self, key: str = None):
        c = self.conn.cursor()
        if key:
            c.execute('SELECT agent,key,value,created FROM longterm WHERE key=?', (key,))
        else:
            c.execute('SELECT agent,key,value,created FROM longterm')
        rows = c.fetchall()
        out = []
        for r in rows:
            try:
                val = json.loads(r[2])
            except Exception:
                val = r[2]
            out.append({'agent': r[0], 'key': r[1], 'value': val, 'created': r[3]})
        return out

    def write_session(self, session_id: str, content: dict):
        import datetime
        c = self.conn.cursor()
        c.execute('INSERT INTO sessions VALUES (?,?,?)', (session_id, datetime.datetime.utcnow().isoformat()+'Z', json.dumps(content)))
        self.conn.commit()

    def read_sessions(self, session_id: str = None):
        c = self.conn.cursor()
        if session_id:
            c.execute('SELECT session_id,created,content FROM sessions WHERE session_id=?', (session_id,))
        else:
            c.execute('SELECT session_id,created,content FROM sessions')
        return [{'session_id':r[0],'created':r[1],'content': json.loads(r[2])} for r in c.fetchall()]
