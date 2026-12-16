"""Experiment A: does a long-lived (cached) client stall after the connection sits idle?
cached = one OpenAI instance reused for every call (what lru_cache gives the pipeline).
fresh  = a brand-new client per call (new connection). Both made back to back after each idle gap."""
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [REPO + "/src", HERE]
os.chdir(REPO)
import trace_llm as T
from openai import OpenAI
from verirag.config import settings
GAPS = [int(x) for x in os.environ.get("GAPS", "10,60,120,240,420,600").split(",")]
import tempfile
OUT = os.environ.get("PROBE_OUT", os.path.join(tempfile.gettempdir(), "verirag_probe_idle.jsonl"))
def mk(): return OpenAI(api_key=settings.deepseek_api_key, base_url=settings.deepseek_base_url, timeout=60, max_retries=0)
def call(client):
    t = time.time()
    try:
        r = T._orig_create(client.chat.completions, model=settings.deepseek_chat_model,
                           messages=[{"role": "user", "content": "Reply with one word: ok"}], max_tokens=3)
        return dict(outcome="ok", secs=round(time.time() - t, 2))
    except Exception as e:
        return dict(outcome=type(e).__name__, secs=round(time.time() - t, 2), detail=str(e)[:80])
def socks(): return [f"{s['local']}:{s['state']}" for s in T.sockets() if s["remote"].endswith(":443")]
def rec(**kw):
    kw["wall"] = time.strftime("%H:%M:%S")
    open(OUT, "a").write(json.dumps(kw) + "\n"); print(json.dumps(kw), flush=True)
cached = mk()
rec(step="warm", **call(cached), socks=socks())
for i in range(5): rec(step="back_to_back_cached", **call(cached))
for i in range(5): rec(step="back_to_back_fresh", **call(mk()))
for gap in GAPS:
    time.sleep(gap)
    before = socks()
    c = call(cached); after_c = socks()
    f = call(mk())
    rec(step="after_idle", gap_s=gap, socks_before=before, cached=c, socks_after_cached=after_c, fresh=f)
rec(step="DONE")
