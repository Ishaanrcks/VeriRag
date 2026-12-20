"""Experiment B: where does a real query's time go? Unmodified pipeline, default (600 s) LLM client."""
import os, sys, time, threading
import tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
PERF = os.environ.get("PERF_OUT", os.path.join(tempfile.gettempdir(), "verirag_perf")); os.makedirs(PERF, exist_ok=True)
os.chdir(REPO); sys.path[:0] = [REPO + "/src", REPO + "/space", HERE]
os.environ.setdefault("TRACE_OUT", PERF + "/events_B.jsonl"); os.environ.setdefault("STALL_S", "150")
import trace_llm as T; T.install()
import demo_helpers as H
from verirag.generation.generator import AnswerFormat
def say(*a): print(*a, flush=True)
MAX_Q = 1500
def watchdog(name):
    def run():
        t = time.time()
        while time.time() - t < MAX_Q:
            if T.STAGE["name"] != name: return
            time.sleep(5)
        T.log("WATCHDOG_ABORT", stage=name, after_s=MAX_Q); say(f"WATCHDOG: {name} exceeded {MAX_Q}s; exiting"); os._exit(2)
    threading.Thread(target=run, daemon=True).start()
T.stage("startup"); watchdog("startup"); t = time.time(); H.startup(); say(f"startup {time.time()-t:.0f}s")
sid = H.new_session_id()
IDLE = [int(x) for x in os.environ.get("IDLE_GAPS", "0,0,300,600").split(",")]   # idle seconds before each query
PLAN = [(0, "What rules apply to semantic versioning pre-release identifiers: which characters are allowed, can they be empty, and can numeric ones have leading zeroes?"),
        (0, "In semantic versioning, what are the three numeric parts of a version number called?"),
        (300, "What does the White Rabbit take out of its waistcoat-pocket in Alice's Adventures in Wonderland?"),
        (600, "How is a pre-release version denoted, and how does it compare in precedence to the associated normal version?")]
for i, ((_, q), idle) in enumerate(zip(PLAN, IDLE), 1):
    if idle: T.stage(f"idle {idle}s before Q{i}"); say(f"idle {idle}s ..."); time.sleep(idle)
    name = f"Q{i}"; T.stage(name); watchdog(name); t = time.time(); result = None
    for kind, payload in H.stream_query(q, AnswerFormat.CONCISE, True, sid, None):
        if kind == "__result__": result = payload
    say(f"{name} {time.time()-t:6.1f}s outcome={getattr(result,'outcome',None)} | idle_before={idle}s | {q[:60]}")
T.stage("done"); say("B DONE"); T.log("B_DONE")
