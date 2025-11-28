# dashboard_connector.py
from pathlib import Path
import json
import sqlite3

OUTPUT = Path("./ucrias_outputs")
TRACES = OUTPUT / "traces_metrics.json"
DB = OUTPUT / "memory.db"

def load_traces():
    if TRACES.exists():
        return json.loads(open(TRACES).read())
    return {"traces": [], "metrics": {}}

def load_memory():
    if not DB.exists():
        return []
    conn = sqlite3.connect(str(DB))
    c = conn.cursor()
    try:
        c.execute("SELECT agent,key,value,created FROM longterm")
        rows = c.fetchall()
    except:
        rows = []
    conn.close()
    out = []
    for r in rows:
        try:
            val = json.loads(r[2])
        except:
            val = r[2]
        out.append({"agent":r[0],"key":r[1],"value":val,"created":r[3]})
    return out
