from pathlib import Path
import sqlite3
import pandas as pd
DB_PATH=Path(__file__).resolve().parents[1]/'aerosense.db'
def _connect():
    conn=sqlite3.connect(DB_PATH); conn.execute('PRAGMA journal_mode=WAL'); return conn
def init_db():
    with _connect() as c:
        c.execute("CREATE TABLE IF NOT EXISTS observations (id INTEGER PRIMARY KEY AUTOINCREMENT, engine_id INTEGER, cycle INTEGER, anomaly INTEGER, anomaly_score REAL, deviation_index REAL, created_at TEXT DEFAULT CURRENT_TIMESTAMP)")
def save_observations(df):
    if df is None or df.empty:return
    rows=df[['engine_id','cycle','anomaly','anomaly_score','deviation_index']].copy()
    rows['anomaly']=rows.anomaly.astype(int)
    with _connect() as c: rows.to_sql('observations',c,if_exists='append',index=False)
def load_history(limit=200):
    with _connect() as c:return pd.read_sql_query('SELECT * FROM observations ORDER BY id DESC LIMIT ?',c,params=(int(limit),))
def load_alerts(limit=200):
    with _connect() as c:return pd.read_sql_query('SELECT * FROM observations WHERE anomaly=1 ORDER BY id DESC LIMIT ?',c,params=(int(limit),))
