import sqlite3
import time

SCHEMA = """
CREATE TABLE IF NOT EXISTS requests (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ts REAL, route TEXT, provider TEXT, model TEXT,
  cache_hit INTEGER, fallback_used INTEGER, attempts INTEGER,
  router_score REAL, latency_ms REAL,
  prompt_tokens INTEGER, completion_tokens INTEGER,
  cost_usd REAL, status TEXT
)
"""


class RequestStore:
    def __init__(self, path: str):
        self.path = path
        if path != ":memory:":
            import os
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.execute(SCHEMA)
        self.conn.commit()

    def log(self, **r):
        self.conn.execute(
            "INSERT INTO requests (ts,route,provider,model,cache_hit,fallback_used,attempts,"
            "router_score,latency_ms,prompt_tokens,completion_tokens,cost_usd,status) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (time.time(), r.get("route"), r.get("provider"), r.get("model"),
             int(r.get("cache_hit", False)), int(r.get("fallback_used", False)),
             r.get("attempts", 1), r.get("router_score"), r.get("latency_ms"),
             r.get("prompt_tokens", 0), r.get("completion_tokens", 0),
             r.get("cost_usd", 0.0), r.get("status", "ok")))
        self.conn.commit()

    def summary(self) -> dict:
        row = self.conn.execute(
            "SELECT COUNT(*), COALESCE(SUM(cost_usd),0), COALESCE(AVG(latency_ms),0), "
            "COALESCE(AVG(cache_hit),0), COALESCE(AVG(fallback_used),0) FROM requests").fetchone()
        return {"requests": row[0], "total_cost_usd": round(row[1], 6),
                "avg_latency_ms": round(row[2], 1), "cache_hit_rate": round(row[3], 3),
                "fallback_rate": round(row[4], 3)}

    def to_dataframe(self):
        import pandas as pd
        return pd.read_sql_query("SELECT * FROM requests", self.conn)
