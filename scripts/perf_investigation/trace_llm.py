"""Scratch-only tracer (NOT part of the repo). Records, with wall-clock timestamps:
  - every OpenAI-SDK chat call: start, end, duration, thread CPU used, outcome
  - a 5 s sampler: process RSS/state/CPU, major faults, system page-ins/outs, swap, in-flight calls
  - a STALL SNAPSHOT when a call has been in flight > STALL_S: the process's TCP sockets and their
    states, ps/vm_stat, AND an independent request on a brand-new connection at that same moment.
"""
import itertools, json, os, re, resource, subprocess, sys, threading, time
OUT = os.environ.get("TRACE_OUT", os.path.join(os.environ.get("PERF_OUT", "/tmp/verirag_perf"), "events.jsonl"))
os.makedirs(os.path.dirname(OUT), exist_ok=True)
STALL_S = float(os.environ.get("STALL_S", "150"))
T0 = time.time(); PID = os.getpid(); _lock = threading.Lock(); _ids = itertools.count(1)
INFLIGHT = {}; STAGE = {"name": "init", "t0": T0}; _snap_done = set()

def log(kind, **kw):
    rec = dict(t=round(time.time() - T0, 2), kind=kind, **kw)
    with _lock:
        with open(OUT, "a") as f: f.write(json.dumps(rec, default=str) + "\n")
    return rec

def sh(cmd, timeout=15):
    try: return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout).stdout
    except Exception as e: return f"ERR {e}"

def sockets():
    out = []
    for line in sh(f"lsof -nP -a -p {PID} -iTCP 2>/dev/null").splitlines()[1:]:
        m = re.search(r"TCP (\S+?)->(\S+) \((\w+)\)", line)
        if m: out.append(dict(local=m.group(1).rsplit(":", 1)[-1], remote=m.group(2), state=m.group(3)))
    return out

def vm():
    d = {}
    for line in sh("vm_stat").splitlines():
        m = re.match(r"(Pageins|Pageouts|Swapins|Swapouts|Pages free|Pages active|Pages wired down|Pages occupied by compressor):\s+(\d+)", line)
        if m: d[m.group(1).lower().replace(" ", "_")] = int(m.group(2))
    d["swap"] = sh("sysctl -n vm.swapusage").strip()
    return d

def ps():
    f = sh(f"ps -o rss=,state=,pcpu= -p {PID}").split()
    return dict(rss_mb=round(int(f[0]) / 1024, 1) if f else None, state=f[1] if len(f) > 1 else None, pcpu=float(f[2]) if len(f) > 2 else None)

def stage(name):
    STAGE.update(name=name, t0=time.time()); log("stage", name=name)

def independent_request():
    """A request on a brand-new client/connection, made while another call is stuck."""
    from openai import OpenAI
    from verirag.config import settings
    t = time.time()
    try:
        c = OpenAI(api_key=settings.deepseek_api_key, base_url=settings.deepseek_base_url, timeout=30, max_retries=0)
        r = _orig_create(c.chat.completions, model=settings.deepseek_chat_model,
                         messages=[{"role": "user", "content": "Reply: ok"}], max_tokens=3)
        return dict(ok=True, secs=round(time.time() - t, 2), text=r.choices[0].message.content)
    except Exception as e:
        return dict(ok=False, secs=round(time.time() - t, 2), error=f"{type(e).__name__}: {str(e)[:100]}")

from openai.resources.chat.completions import Completions
_orig_create = Completions.create

def _create(self, *a, **k):
    cid = next(_ids); t0 = time.time(); c0 = time.thread_time()
    socks_before = sockets() if os.environ.get("TRACE_SOCKETS_PER_CALL") else None
    with _lock: INFLIGHT[cid] = dict(t0=t0, stage=STAGE["name"], max_tokens=k.get("max_tokens"))
    log("call_start", cid=cid, stage=STAGE["name"], inflight=len(INFLIGHT), max_tokens=k.get("max_tokens"))
    outcome = "ok"
    try: return _orig_create(self, *a, **k)
    except BaseException as e: outcome = type(e).__name__; raise
    finally:
        dur = time.time() - t0
        with _lock: INFLIGHT.pop(cid, None)
        log("call_end", cid=cid, secs=round(dur, 2), cpu_s=round(time.thread_time() - c0, 3), outcome=outcome, stage=STAGE["name"])

def _sampler():
    last_vm = vm(); last_ru = resource.getrusage(resource.RUSAGE_SELF); n = 0
    while True:
        time.sleep(5); n += 1
        ru = resource.getrusage(resource.RUSAGE_SELF); v = vm()
        with _lock: ages = [time.time() - c["t0"] for c in INFLIGHT.values()]
        rec = dict(stage=STAGE["name"], inflight=len(ages), oldest_call_s=round(max(ages), 1) if ages else 0,
                   cpu_s=round((ru.ru_utime + ru.ru_stime) - (last_ru.ru_utime + last_ru.ru_stime), 2),
                   majflt=ru.ru_majflt - last_ru.ru_majflt, pageins=v.get("pageins", 0) - last_vm.get("pageins", 0),
                   pageouts=v.get("pageouts", 0) - last_vm.get("pageouts", 0), **ps())
        if n % 4 == 0: rec["sockets"] = sockets()
        log("sample", **rec); last_vm, last_ru = v, ru
        for cid, age in [(c, time.time() - i["t0"]) for c, i in list(INFLIGHT.items())]:
            if age > STALL_S and cid not in _snap_done:
                _snap_done.add(cid)
                log("STALL_SNAPSHOT", cid=cid, call_age_s=round(age, 1), stage=STAGE["name"], process=ps(), vm=vm(),
                    sockets=sockets(), independent_request=independent_request())

def install():
    Completions.create = _create
    threading.Thread(target=_sampler, daemon=True).start()
    log("installed", pid=PID, stall_s=STALL_S)
