"""Run: python tests/test_api.py   (needs fastapi + httpx)"""
import sys; sys.path.insert(0, ".")
from fastapi.testclient import TestClient
from backend.main import app

c = TestClient(app)
assert c.get("/api/health").json()["status"] == "ok"
s = c.get("/api/summary").json()
assert s["n_test_channels"] == 61 and s["n_test_events"] == 81 and len(s["metrics"]) == 8
v = {m["key"]: m["verdict"]["kind"] for m in s["metrics"]}
assert v["precision"] == "better" and v["recall"] == "worse" and v["false_alarms"] == "better" and v["F0.5"] == "none"
assert len(c.get("/api/seeds").json()) == 3
ch = c.get("/api/channels").json(); assert len(ch) == 19 and {x["set"] for x in ch} == {"test", "validation"} and ch[0]["chan_id"] == "A-5"
st = c.get("/api/strengths").json(); assert st["nasa"]["false_alarms"] == 17 and st["false_alarm_reduction_pct"] > 50
d = c.get("/api/channel/" + c.get("/api/health").json()["demo_channel"]).json()
assert len(d["x"]) == len(d["y"]) <= 1500 and d["true"] and len(d["table"]) == len(d["true"])
assert c.get("/api/channel/ZZ-9").status_code == 404 and c.get("/api/channel/A-1?seed=9").status_code == 404
assert c.get("/").status_code == 200 and c.get("/vendor/chart.umd.js").status_code == 200
print("api tests passed")
