"""One fresh process = one measurement of the LOCAL model-loading part of startup."""
import json, os, re, subprocess, sys, time
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")); os.chdir(REPO); sys.path[:0] = [REPO + "/src"]
label = sys.argv[1]; T0 = time.time(); out = dict(label=label, offline=os.environ.get("HF_HUB_OFFLINE", "0"))
def lap(name, t): out[name] = round(time.time() - t, 2)
t = time.time(); import torch, sentence_transformers; from verirag.config import settings; lap("import_s", t)
hf = dict(n=0, secs=0.0, hosts=set())
def wrap(cls):
    orig = cls.send
    def send(self, request, *a, **k):
        t = time.time()
        try: return orig(self, request, *a, **k)
        finally:
            u = str(getattr(request, "url", ""))
            if "huggingface.co" in u or "hf.co" in u: hf["n"] += 1; hf["secs"] += time.time() - t
    cls.send = send
try:
    import httpx; wrap(httpx.Client)
except Exception: pass
try:
    import requests; wrap(requests.Session)
except Exception: pass
from verirag.embeddings.embedder import get_embedder
from verirag.retrieval.reranker import get_reranker
from verirag.critic.nli import get_nli_model
t = time.time(); emb = get_embedder(); lap("load_embedder_s", t)
t = time.time(); rr = get_reranker(); lap("load_reranker_s", t)
t = time.time(); nl = get_nli_model(); lap("load_nli_s", t)
out["load_total_s"] = round(out["load_embedder_s"] + out["load_reranker_s"] + out["load_nli_s"], 2)
out["hf_http_requests"] = hf["n"]; out["hf_http_secs"] = round(hf["secs"], 2)
t = time.time(); emb.encode(["Pre-release identifiers must not be empty."]); rr.predict([("q", "a passage of text")]); nl.predict([("A premise.", "A hypothesis.")]); lap("one_inference_each_s", t)
fp = subprocess.run(["footprint", str(os.getpid())], capture_output=True, text=True).stdout
m = re.search(r"Footprint:\s+([\d.]+)\s*(\w+)", fp); out["footprint"] = f"{m.group(1)} {m.group(2)}" if m else fp[:100]
out["swap"] = subprocess.run("sysctl -n vm.swapusage", shell=True, capture_output=True, text=True).stdout.strip()
out["total_s"] = round(time.time() - T0, 1)
print("RESULT " + json.dumps(out), flush=True)
