import json, sys, collections
import os, tempfile
P = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.environ.get("PERF_OUT", os.path.join(tempfile.gettempdir(), "verirag_perf")), "events_B.jsonl")
ev = [json.loads(l) for l in open(P) if l.strip()]
stages = [(e["t"], e["name"]) for e in ev if e["kind"] == "stage"]
end_t = ev[-1]["t"]
print(f"{'stage':28} {'wall s':>7} {'LLM calls':>9} {'LLM wait s':>10} {'LLM cpu s':>9} {'longest':>8} {'proc CPU s':>10} {'page-ins':>9} {'RSS MB (min-max)':>17}  states")
for i, (t0, name) in enumerate(stages):
    t1 = stages[i + 1][0] if i + 1 < len(stages) else end_t
    calls = [e for e in ev if e["kind"] == "call_end" and e["stage"] == name and t0 <= e["t"] <= t1 + 1]
    samples = [e for e in ev if e["kind"] == "sample" and t0 <= e["t"] < t1]
    wall = t1 - t0
    llm = sum(c["secs"] for c in calls); cpu = sum(c["cpu_s"] for c in calls)
    rss = [s["rss_mb"] for s in samples if s.get("rss_mb")]
    st = collections.Counter(s["state"][:1] for s in samples if s.get("state"))
    print(f"{name[:28]:28} {wall:7.0f} {len(calls):9d} {llm:10.1f} {cpu:9.2f} {max([c['secs'] for c in calls], default=0):8.1f} "
          f"{sum(s['cpu_s'] for s in samples):10.1f} {sum(s['pageins'] for s in samples):9d} {(f'{min(rss):.0f}-{max(rss):.0f}' if rss else '-'):>17}  {dict(st)}")
snaps = [e for e in ev if e["kind"] == "STALL_SNAPSHOT"]
print(f"\nSTALL SNAPSHOTS (LLM call in flight > 150 s): {len(snaps)}")
for s in snaps:
    print(json.dumps({k: s[k] for k in ("t", "stage", "call_age_s", "process", "independent_request")}))
    print("  sockets:", [(x["local"], x["remote"][-22:], x["state"]) for x in s["sockets"]])
    print("  vm:", {k: s["vm"][k] for k in ("pageins", "pageouts", "swap") if k in s["vm"]})
print("aborts:", [e for e in ev if e["kind"] == "WATCHDOG_ABORT"])
print("slowest 6 LLM calls:", sorted([(c["secs"], c["stage"], c["outcome"]) for c in ev if c["kind"] == "call_end"], reverse=True)[:6])
print("calls with outcome != ok:", [(c["stage"], c["outcome"], c["secs"]) for c in ev if c["kind"] == "call_end" and c["outcome"] != "ok"])
