"""Pipeline integration for the VeriRAG Gradio demo (Hugging Face Space).

Deployment wrapper ONLY — nothing here changes the ``verirag`` package or the
frozen final-c2 config. It drives the shipping entrypoints exactly as they ship
(visual verification on, two-gate critic) and keeps all UI in ``app.py``.

Store model (why it is a single shared store, not a temp dir per session):
the pipeline reads ONE Chroma store, so a pre-loaded demo corpus and a per-visitor
index cannot be two separate dirs. Instead there is one process-local store:

  * the demo corpus (demo_corpus/) is ingested once at startup under the SHARED
    session id — read-only, common to everyone;
  * each visitor's uploads are ingested into the SAME store tagged with their own
    session id;
  * retrieval is session-scoped (SHARED + this session), so a visitor only ever
    sees the demo corpus plus their own uploads, never another visitor's;
  * every non-shared session's chunks are swept at startup, so nothing a visitor
    uploaded survives a restart, and ``cleanup_session`` removes a session on demand.

This matches the Streamlit UI's model. "Ephemeral per session" is achieved by
session-scoping + deletion, which is the only thing that works alongside a shared
demo corpus through a single-store pipeline.

Key handling: generation and both critic stages honor the core's
``set_session_api_key`` ContextVar. Ingest-time figure captioning reads
``settings.deepseek_api_key`` directly, so on the bring-your-own-key path that
setting is also swapped in-memory under a lock and restored in ``finally``. The
key is never written to disk or logged.
"""

from __future__ import annotations

import contextlib
import ipaddress
import json
import logging
import re
import socket
import sys
import tempfile
import threading
import time
import uuid
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urljoin, urlparse

logger = logging.getLogger("verirag.demo")

# --- make the verirag package importable from the Space ---------------------
_REPO_ROOT = Path(__file__).resolve().parent.parent
for _cand in (_REPO_ROOT / "src", Path.cwd() / "src"):
    if _cand.exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

import pymupdf  # noqa: E402
import requests  # noqa: E402

from verirag.config import SHARED_SESSION_ID, settings  # noqa: E402
from verirag.eval.harness import configure_store  # noqa: E402

# One process-local store for the whole app (see module docstring). A fresh temp
# dir each process start => nothing persists across a restart except what we
# re-ingest (the demo corpus).
_BASE_STORE = Path(tempfile.mkdtemp(prefix="verirag_demo_store_"))
configure_store(_BASE_STORE)

_DEMO_CORPUS = _REPO_ROOT / "demo_corpus"
# Exposed for the app's allowed_paths / PDF page links. Demo files live under
# DEMO_CORPUS_DIR; Gradio stores uploads under the system temp dir.
DEMO_CORPUS_DIR = _DEMO_CORPUS
UPLOAD_TEMP_DIR = Path(tempfile.gettempdir())
# Every query serializes behind this lock: it is the window in which the backend
# key may be swapped for a visitor's key, so two must not overlap.
_REQUEST_LOCK = threading.Lock()


class DemoError(Exception):
    """A visitor-facing error whose message is safe to show verbatim."""


# ---------------------------------------------------------------------------
# startup: preload the demo corpus, sweep any stale visitor uploads
# ---------------------------------------------------------------------------
def startup() -> list[str]:
    """Ingest demo_corpus/ under the shared id (idempotent) and drop every
    non-shared session's chunks. Returns the demo document names."""
    from verirag.ingest import ingest_file
    from verirag.retrieval import vector_store

    # fresh slate: remove anything that is not the shared demo corpus
    with contextlib.suppress(Exception):
        col = vector_store.get_collection()
        got = col.get(include=["metadatas"])
        stale = {m.get("session_id") for m in got["metadatas"]
                 if m.get("session_id") not in (None, SHARED_SESSION_ID)}
        for sid in stale:
            vector_store.delete_by_session(sid)

    names: list[str] = []
    if _DEMO_CORPUS.is_dir():
        # Skip the corpus's own metadata files (README.md, LICENSES.md); they are
        # not demo content and should not be answerable.
        _SKIP = {"readme.md", "licenses.md"}
        for entry in sorted(_DEMO_CORPUS.iterdir()):
            if entry.suffix.lower() not in (".pdf", ".txt", ".md", ".docx", ".pptx"):
                continue
            if entry.name.lower() in _SKIP:
                continue
            try:
                ingest_file(entry, session_id=SHARED_SESSION_ID)
                names.append(entry.name)
            except Exception as exc:  # noqa: BLE001 - a bad demo file must not kill boot
                logger.warning("demo preload failed for %s: %s", entry.name, exc)
    return names


def new_session_id() -> str:
    return f"demo-{uuid.uuid4().hex[:16]}"


# ---------------------------------------------------------------------------
# input guards
# ---------------------------------------------------------------------------
def validate_upload(path: str, max_mb: float, max_pages: int) -> None:
    p = Path(path)
    if not p.exists():
        raise DemoError("No file was received. Please upload a document and try again.")
    size_mb = p.stat().st_size / (1024 * 1024)
    if size_mb > max_mb:
        raise DemoError(f"'{p.name}' is {size_mb:.1f} MB; the demo limit is {max_mb:.0f} MB.")
    if p.suffix.lower() == ".pdf":
        try:
            with pymupdf.open(path) as doc:
                if doc.is_encrypted:
                    raise DemoError(f"'{p.name}' is password-protected; the demo cannot open it.")
                pages = doc.page_count
        except DemoError:
            raise
        except Exception:
            raise DemoError(f"'{p.name}' could not be read as a PDF.")
        if pages > max_pages:
            raise DemoError(f"'{p.name}' has {pages} pages; the demo limit is {max_pages}.")


def validate_question(question: str, max_len: int) -> str:
    q = (question or "").strip()
    if not q:
        raise DemoError("Please type a question.")
    if len(q) > max_len:
        raise DemoError(f"That question is {len(q)} characters; the demo limit is {max_len}.")
    return q


# ---------------------------------------------------------------------------
# ingest / corpus listing / stats / cleanup
# ---------------------------------------------------------------------------
def ingest_upload(path: str, session_id: str):
    """Ingest one uploaded file into this visitor's session. Returns IngestResult."""
    from verirag.ingest import ingest_file
    with _REQUEST_LOCK:
        return ingest_file(path, session_id=session_id)


# ---------------------------------------------------------------------------
# add a document by URL (arXiv abstract page, direct PDF link, or a page linking one)
# ---------------------------------------------------------------------------
# Generic on purpose: no email or other personal identifier in any request header.
_URL_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; VeriRAG-Demo/1.0)"}
_URL_TIMEOUT_S = 30
_MAX_REDIRECTS = 5
_MAX_PAGE_BYTES = 2 * 1024 * 1024
# /abs/, /pdf/ or /html/ + an id (new "1706.03762" or old "hep-th/9901001", optional
# vN suffix), optional trailing ".pdf" or "/". The id keeps its version.
_ARXIV_PATH_RE = re.compile(r"^/(?:abs|pdf|html)/(.+?)(?:\.pdf)?/?$", re.IGNORECASE)
_PDF_HREF_RE = re.compile(
    r"""href\s*=\s*["']([^"'<>\s]+?\.pdf(?:\?[^"'<>\s]*)?)["']""", re.IGNORECASE)


@contextlib.contextmanager
def _network_errors():
    """Map transport failures to visitor-facing messages."""
    try:
        yield
    except DemoError:
        raise
    except requests.Timeout:
        raise DemoError("That URL took too long.") from None
    except requests.RequestException:
        raise DemoError("Could not reach that URL.") from None


def _require_public_host(url: str) -> None:
    """Refuse non-http(s) URLs and hosts that resolve to a private, loopback or
    link-local address: this server fetches visitor-supplied URLs, so it must not
    be steerable at its own network. Checked on every redirect hop."""
    parts = urlparse(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise DemoError("Could not reach that URL.")
    try:
        addrs = socket.getaddrinfo(parts.hostname, parts.port or 443, proto=socket.IPPROTO_TCP)
    except socket.gaierror:
        raise DemoError("Could not reach that URL.") from None
    for *_, sockaddr in addrs:
        ip = ipaddress.ip_address(sockaddr[0].split("%")[0])
        if (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved
                or ip.is_multicast or ip.is_unspecified):
            raise DemoError("That URL is not allowed.")


def _http_get(url: str) -> requests.Response:
    """Streaming GET that follows redirects itself so each hop is host-checked."""
    for _ in range(_MAX_REDIRECTS + 1):
        _require_public_host(url)
        resp = requests.get(url, headers=_URL_HEADERS, timeout=_URL_TIMEOUT_S,
                            stream=True, allow_redirects=False)
        location = resp.headers.get("Location")
        if resp.status_code in (301, 302, 303, 307, 308) and location:
            resp.close()
            url = urljoin(url, location)
            continue
        return resp
    raise DemoError("That URL redirected too many times.")


def resolve_pdf_url(url: str) -> str:
    """arXiv abstract -> its PDF; a .pdf URL unchanged; otherwise the first PDF
    link found on the page."""
    parts = urlparse(url)
    host = (parts.hostname or "").lower()
    if host in ("arxiv.org", "www.arxiv.org"):
        match = _ARXIV_PATH_RE.match(parts.path)
        if match:
            return f"https://arxiv.org/pdf/{match.group(1)}"
    if parts.path.lower().endswith(".pdf"):
        return url

    with _network_errors():
        resp = _http_get(url)
        try:
            if "pdf" in resp.headers.get("Content-Type", "").lower():
                return url  # the URL itself serves a PDF (e.g. /download?id=3)
            body = b""
            for chunk in resp.iter_content(64 * 1024):
                body += chunk
                if len(body) >= _MAX_PAGE_BYTES:
                    break
            page = body.decode(resp.encoding or "utf-8", errors="ignore")
        finally:
            resp.close()
    link = _PDF_HREF_RE.search(page)
    if not link:
        raise DemoError("No PDF found at that URL. Paste a direct link to a PDF.")
    return urljoin(url, link.group(1).replace("&amp;", "&"))


def download_pdf(url: str, max_mb: float, name_hint: str = "") -> Path:
    """Stream ``url`` to a temp .pdf and return its path. The temp file is deleted
    on every failure path; the caller owns (and deletes) it on success."""
    limit = int(max_mb * 1024 * 1024)
    prefix = (re.sub(r"[^A-Za-z0-9._-]+", "_", name_hint).strip("._-")[:60] or "url") + "_"
    tmp = tempfile.NamedTemporaryFile(prefix=prefix, suffix=".pdf", delete=False)
    path = Path(tmp.name)
    ok = False
    try:
        with tmp, _network_errors():
            resp = _http_get(url)
            try:
                if resp.status_code >= 400:
                    raise DemoError("Could not reach that URL.")
                declared = resp.headers.get("Content-Length")
                if declared and declared.isdigit() and int(declared) > limit:
                    raise DemoError(f"That file is larger than {max_mb:g} MB.")
                is_pdf_type = "pdf" in resp.headers.get("Content-Type", "").lower()
                total = 0
                first = True
                for chunk in resp.iter_content(64 * 1024):
                    if not chunk:
                        continue
                    if first:
                        first = False
                        if not (is_pdf_type or chunk.startswith(b"%PDF-")):
                            raise DemoError("That URL did not return a PDF.")
                    total += len(chunk)
                    if total > limit:
                        raise DemoError(f"That file is larger than {max_mb:g} MB.")
                    tmp.write(chunk)
                if total == 0:
                    raise DemoError("That URL did not return a PDF.")
            finally:
                resp.close()
        ok = True
        return path
    finally:
        if not ok:
            path.unlink(missing_ok=True)


def ingest_from_url(url: str, session_id: str, max_mb: float, max_pages: int) -> str:
    """Fetch a PDF by URL and ingest it into this visitor's session through the
    same validation and ingest path as an upload. Returns the document name as it
    appears in the corpus list."""
    url = (url or "").strip()
    if not re.match(r"^https?://", url, re.IGNORECASE):
        url = "https://" + url
    pdf_url = resolve_pdf_url(url)
    last = urlparse(pdf_url).path.rstrip("/").rsplit("/", 1)[-1]
    path = download_pdf(pdf_url, max_mb, name_hint=re.sub(r"\.pdf$", "", last, flags=re.IGNORECASE))
    try:
        validate_upload(str(path), max_mb, max_pages)
        ingest_upload(str(path), session_id)  # takes _REQUEST_LOCK itself
        return path.name
    finally:
        path.unlink(missing_ok=True)


def list_corpus(session_id: str) -> list[dict]:
    """Shared demo docs plus this session's uploads."""
    from verirag.retrieval.vector_store import list_ingested_documents
    try:
        rows = list_ingested_documents() or []
    except Exception as exc:  # noqa: BLE001
        logger.warning("corpus list failed: %s", exc)
        return []
    out = []
    for r in rows:
        sid = r.get("session_id")
        if sid in (None, SHARED_SESSION_ID) or sid == session_id:
            out.append(r)
    return out


def system_stats() -> dict | str:
    """Aggregate metrics, or a message string when unavailable/empty."""
    try:
        from verirag.observability.metrics import summarize_metrics
        s = summarize_metrics()
    except Exception as exc:  # noqa: BLE001
        return f"Metrics unavailable: {exc}"
    if not s.total_queries:
        return "No queries logged yet. Ask something and these fill in."
    return dict(
        total=s.total_queries, abstention_rate=s.abstention_rate,
        loop_trigger_rate=s.loop_trigger_rate, avg_cost=s.avg_cost_per_query_usd,
        p95=sorted(s.p95_latency_by_node.items(), key=lambda kv: kv[1], reverse=True)[:6],
    )


def cleanup_session(session_id: str) -> None:
    from verirag.retrieval import vector_store
    if session_id and session_id != SHARED_SESSION_ID:
        with contextlib.suppress(Exception):
            vector_store.delete_by_session(session_id)


# ---------------------------------------------------------------------------
# streaming query
# ---------------------------------------------------------------------------
@contextlib.contextmanager
def _key_context(user_key: str | None):
    from verirag.llm.client import set_session_api_key, set_surface_quota
    prev = settings.deepseek_api_key
    try:
        set_surface_quota(True)
        if user_key:
            set_session_api_key(user_key)
            settings.deepseek_api_key = user_key   # vision captioning reads this directly
        yield
    finally:
        set_session_api_key(None)
        set_surface_quota(False)
        settings.deepseek_api_key = prev


def stream_query(query: str, answer_format, corpus_only: bool, session_id: str,
                 user_key: str | None):
    """Yield friendly step strings as the pipeline runs; the final item is the
    VeriRAGResult wrapped as ('__result__', result) or ('__quota__', own_key)."""
    from verirag.graph.build import run_query_streaming
    from verirag.llm.client import QuotaExceededError

    with _REQUEST_LOCK:
        with _key_context(user_key):
            try:
                gen = run_query_streaming(query, answer_format,
                                          corpus_only=corpus_only, session_id=session_id)
                while True:
                    try:
                        _, summary = next(gen)
                        yield ("step", friendly_step(summary))
                    except StopIteration as stop:
                        yield ("__result__", stop.value)
                        return
            except QuotaExceededError:
                yield ("__quota__", bool(user_key))
            except Exception as exc:  # noqa: BLE001
                logger.exception("query failed")
                yield ("__error__", _friendly(exc))


# ---------------------------------------------------------------------------
# citation media + friendly phrasing (ported from the Streamlit UI)
# ---------------------------------------------------------------------------
_VIEWER_CONTENT_TYPES = {"table", "figure_caption"}


def media_by_chunk_id(citations) -> dict:
    """``{chunk_id: {content_type, text, page, image_path}}`` for table/figure
    chunks behind these citations. Read straight from the store, like the
    Streamlit UI does, because the aggregated Citation carries neither a table's
    markdown nor a figure's image path. Never raises."""
    from verirag.retrieval.vector_store import get_collection
    ids: list[str] = []
    for c in citations:
        for cid in getattr(c, "contributing_chunk_ids", []) or []:
            if cid not in ids:
                ids.append(cid)
    if not ids:
        return {}
    try:
        got = get_collection().get(ids=ids, include=["documents", "metadatas"])
    except Exception:  # noqa: BLE001
        return {}
    out = {}
    for cid, text, meta in zip(got.get("ids") or [], got.get("documents") or [],
                               got.get("metadatas") or []):
        if meta.get("content_type") in _VIEWER_CONTENT_TYPES:
            out[cid] = dict(content_type=meta.get("content_type"), text=text,
                            page=meta.get("page"), image_path=meta.get("image_path"))
    return out


def image_path_is_safe(image_path: str) -> bool:
    """Only render images the pipeline itself wrote, under IMAGES_DIR."""
    try:
        from verirag.loaders.pdf import IMAGES_DIR
        return Path(image_path).resolve().is_relative_to(Path(IMAGES_DIR).resolve())
    except Exception:  # noqa: BLE001
        return False


def friendly_step(technical: str) -> str:
    """Plain-language phrasing of a node's technical trace line (ported from
    src/verirag/ui/app.py so the Space has no dependency on the Streamlit module)."""
    t = technical or ""
    low = t.lower()
    if low.startswith("retrieve"):
        return "Searching your documents for relevant passages"
    if low.startswith("gate1") or "coverage" in low:
        return "Checking whether the passages cover the question"
    if low.startswith("generate") or low.startswith("regenerate"):
        return "Drafting an answer from the retrieved passages"
    if low.startswith("gate2") or "grounded" in low:
        return "Verifying every claim against the sources"
    if low.startswith("finalize_partial") or "partial" in low:
        return "Keeping only the verified statements"
    if low.startswith("abstain"):
        return "Declining — the sources do not support an answer"
    if low.startswith("finalize") or low.startswith("answer"):
        return "Finalizing the verified answer"
    if t.startswith("summarize"):
        return "Summarizing the document"
    if t.startswith("fetch_external:"):
        return "Looking for supporting material beyond your documents"
    return t


def _friendly(exc: Exception) -> str:
    text = str(exc).lower()
    if any(w in text for w in ("api key", "unauthorized", "401", "authentication")):
        return "The language-model key was rejected. Check the key and try again."
    if any(w in text for w in ("rate", "quota", "429", "insufficient balance", "payment")):
        return "The language model is rate-limited or out of credit right now. Try again shortly."
    if "timeout" in text or "timed out" in text:
        return "The request timed out. Try a shorter document or question."
    return "Something went wrong. Please try again with a different document or question."


# ---------------------------------------------------------------------------
# what a result could not verify, and what the documents lack
# ---------------------------------------------------------------------------
# Display and data extraction only: this reads the result the pipeline already
# produced (result.gate2_verdict.claims, result.outcome, result.abstention_reason,
# result.verified_facts) and changes nothing about how verification works.
#
# Gate 2 verdict labels, by the pipeline's own bucketing (pipeline_log.claim_verdict_bucket):
#   grounded    supported_single, supported_combination, supported_presence,
#               supported_numeric, visually_verified, visual_counted
#   ungrounded  not_supported, external_unsupported, caption_only_uncertified,
#               false_hedge                      (all block grounding)
#   excluded    meta_excluded (commentary about the passages), absence_unverified
#               (a hedge such as "the passages do not state X" that the evidence did
#               not contradict -- non-blocking)
# "Asserted but not grounded" is exactly the ungrounded bucket. absence_unverified is
# NOT a failed assertion; it is the answer saying what the documents lack, so it feeds
# missing_info instead.
_ABSENCE_LABEL = "absence_unverified"
_MAX_MISSING = 5
_MAX_PHRASE_WORDS = 14
_HEDGE_TAIL_RE = re.compile(
    r"\b(?:do(?:es)?\s*n[o']t|never|(?:is|are|was|were)\s+not|fails?\s+to|lacks?)\s+"
    r"(?:(?:explicitly|specifically|directly|clearly)\s+)?"
    r"(?:state|mention|discuss|address|cover|describe|contain|provide|specify|say|include|"
    r"report|define|list|give|establish|indicate|identify|discussed|mentioned|addressed|"
    r"covered|stated|described|specified|provided|included|found|defined)\b\s*"
    r"(?:(?:that|whether|of|about|on|any)\s+)*",
    re.IGNORECASE,
)

_HEDGE_NO_RE = re.compile(
    r"\b(?:no|lacks?\s+(?:any\s+)?)\s*(?:information|mention|discussion|reference|detail|details|data)"
    r"\s+(?:(?:about|on|regarding|of|concerning)\s+)+",
    re.IGNORECASE,
)

_MISSING_INFO_PROMPT = """\
A question was asked of a set of documents, and the system could not fully verify \
an answer. List what the documents appear to LACK that would be needed to answer it.

Question: {question}

What was found and verified:
{found}

What could not be verified, or why it declined:
{failed}

Reply with ONLY a JSON array of 1 to 5 short noun phrases (at most 6 words each), \
each naming one specific piece of information the documents lack. Do not restate \
the question, do not invent details, and do not include anything the documents did \
provide. No markdown, no commentary."""


@dataclass
class MissingFacts:
    unverified_claims: list[str] = field(default_factory=list)  # asserted, not grounded
    missing_info: list[str] = field(default_factory=list)       # what the documents lack
    is_complete: bool = True                                    # nothing missing
    # True only for a genuine coverage gap: Gate 1 found nothing relevant to the
    # question (see extract_missing_facts). Gate 2 failures never set it.
    coverage_gap: bool = False
    question: str = ""                                          # the question asked


def _absence_phrase(claim_text: str) -> str | None:
    """The denied subject of a hedge ("do not state X" -> "X"), or None when it
    cannot be cut out cleanly."""
    match = _HEDGE_TAIL_RE.search(claim_text or "") or _HEDGE_NO_RE.search(claim_text or "")
    if not match:
        return None
    tail = re.sub(r"\s+", " ", claim_text[match.end():]).strip(" .,:;\"'()[]")
    if not tail or len(tail.split()) > _MAX_PHRASE_WORDS:
        return None
    return tail


def _dedupe(items) -> list[str]:
    seen, out = set(), []
    for item in items:
        text = re.sub(r"\s+", " ", str(item or "")).strip()
        if text and text.lower() not in seen:
            seen.add(text.lower())
            out.append(text)
    return out


def _gate1_detail(reason: str | None) -> str:
    """The question-specific sentence of an insufficient-coverage abstention, or a
    generic phrase when the reason is only the stock template."""
    text = (reason or "").strip()
    text = re.sub(r"^Insufficient coverage to answer this question[.:]?\s*", "", text)
    text = re.sub(r"\s*External sources were not consulted.*$|\s*An external search was.*$",
                  "", text, flags=re.DOTALL)
    if not text or text.lower().startswith("the available documents do not contain"):
        return "Information relevant to this question"
    return text[:160].rstrip()


def _llm_missing_phrases(question: str, found: list[str], failed: list[str],
                         user_key: str | None) -> list[str] | None:
    """One DeepSeek call -> up to 5 short noun phrases, or None on any failure.
    Runs under the request lock and the visitor's key context like a query."""
    from verirag.llm.client import chat_completion
    prompt = _MISSING_INFO_PROMPT.format(
        question=question or "(not recorded)",
        found="\n".join(f"- {t[:200]}" for t in found[:6]) or "(nothing verified)",
        failed="\n".join(f"- {t[:300]}" for t in failed[:8]) or "(no detail recorded)",
    )
    try:
        with _REQUEST_LOCK, _key_context(user_key):
            raw = chat_completion(messages=[{"role": "user", "content": prompt}],
                                  temperature=0.0, max_tokens=200)
    except Exception as exc:  # noqa: BLE001 - quota, network: fall back, never break the UI
        logger.warning("missing-info call failed: %s", exc)
        return None
    if not raw:
        return None
    start, end = raw.find("["), raw.rfind("]")
    if start == -1 or end <= start:
        return None
    try:
        items = json.loads(raw[start:end + 1])
    except json.JSONDecodeError:
        return None
    phrases = _dedupe(i for i in items if isinstance(i, str) and 2 <= len(i.strip()) <= 80
                      ) if isinstance(items, list) else []
    return phrases[:_MAX_MISSING] or None


def extract_missing_facts(result, question: str = "", user_key: str | None = None,
                          allow_llm: bool = False) -> MissingFacts:
    """What this result asserted without grounding, and what the documents lack.

    A fully verified answer returns an empty, complete MissingFacts and never calls
    the model. Otherwise missing_info is taken, in order, from: the answer's own
    "the passages do not state X" hedges (no model call); one cached DeepSeek call
    when ``allow_llm`` (the caller has already checked the budget / key); a plain
    derivation from the abstention reason. The result is cached on ``result``.
    """
    cached = getattr(result, "_missing_facts", None)
    if isinstance(cached, MissingFacts):
        return cached

    from verirag.pipeline_log import claim_verdict_bucket
    claims = list(getattr(getattr(result, "gate2_verdict", None), "claims", None) or [])
    unverified = _dedupe(c.claim_text for c in claims
                         if claim_verdict_bucket(c.verdict) == "ungrounded")
    fully_verified = (getattr(result, "outcome", "verified") == "verified"
                      and not getattr(result, "abstained", False))

    if fully_verified and not unverified:
        facts = MissingFacts([], [], True, question=question)
    else:
        absence = [c.claim_text for c in claims if c.verdict == _ABSENCE_LABEL]
        phrases = _dedupe(p for p in (_absence_phrase(t) for t in absence) if p)[:_MAX_MISSING]
        if not phrases and allow_llm:
            found = [getattr(f, "text", str(f)) for f in getattr(result, "verified_facts", []) or []]
            failed = unverified + ([getattr(result, "abstention_reason", "") or ""]
                                   if getattr(result, "abstained", False) else [])
            phrases = _llm_missing_phrases(question, found, failed, user_key) or []
        if not phrases and getattr(result, "abstained", False):
            phrases = [_gate1_detail(getattr(result, "abstention_reason", None))
                       if getattr(result, "outcome", "") == "abstained_insufficient"
                       else "Support for the claims listed above"]
        # A genuine coverage gap is Gate 1 declining because NOTHING relevant was
        # retrieved (decision_path "threshold_low"). Everything else is not one:
        # abstained_ungrounded / partial are Gate 2 failing to ground content that WAS
        # retrieved, and a Gate 1 "llm_escalation" decline is the borderline judge,
        # which has been measured wrongly declining answerable questions.
        gate1 = getattr(result, "gate1_verdict", None)
        gap = (getattr(result, "outcome", "") == "abstained_insufficient"
               and getattr(gate1, "decision_path", None) == "threshold_low")
        facts = MissingFacts(unverified, phrases[:_MAX_MISSING], False,
                             coverage_gap=gap, question=question)

    with contextlib.suppress(Exception):
        result._missing_facts = facts
    return facts


# ---------------------------------------------------------------------------
# ArXiv suggestions for a genuine coverage gap
# ---------------------------------------------------------------------------
# Uses the ArXiv Atom API through requests rather than the `arxiv` package: the package
# sets no request timeout and sleeps between pages, so a stalled call could hang the
# suggestion step. Separate from, and not a replacement for, the pipeline's
# fetch_external web-search path.
_ARXIV_API = "https://export.arxiv.org/api/query"
_ARXIV_TIMEOUT_S = 15
_ARXIV_MIN_INTERVAL_S = 3.0          # ArXiv asks for at most one request per 3 seconds
_arxiv_lock = threading.Lock()
_arxiv_last_call = [0.0]
_ATOM = {"a": "http://www.w3.org/2005/Atom"}

_SEARCH_STRING_PROMPT = """\
A question could not be answered because the documents lack some information.

Question: {question}

Information the documents lack:
{missing}

Write ONE ArXiv search query of 3 to 8 words that would find papers containing that \
information. Use specific technical terms only: no quotes, no operators, no author \
names. Reply with the query on a single line and nothing else."""

_PAPER_REASON_PROMPT = """\
A question could not be answered because the documents lack some information. \
Below are candidate ArXiv papers.

Question: {question}

Information the documents lack:
{missing}

Candidate papers:
{papers}

For each paper whose abstract clearly indicates it contains information for at least \
one of the gaps above, write one sentence (at most 25 words) naming WHICH specific gap \
it fills. Omit every paper that fills none. Reply with ONLY a JSON array of objects \
shaped like {{"paper": <number>, "reason": "<sentence>"}}, or [] if none qualify. \
No markdown, no commentary."""


@dataclass
class PaperSuggestion:
    title: str
    authors: str
    year: str
    abstract_snippet: str
    arxiv_url: str
    pdf_url: str
    reason: str


def _deepseek_text(prompt: str, max_tokens: int, user_key: str | None) -> str | None:
    """One DeepSeek call under the request lock and the visitor's key context."""
    from verirag.llm.client import chat_completion
    with _REQUEST_LOCK, _key_context(user_key):
        return chat_completion(messages=[{"role": "user", "content": prompt}],
                               temperature=0.0, max_tokens=max_tokens)


def _clean_search_string(raw: str | None) -> str | None:
    """First line of the model reply as 3-8 plain words, or None."""
    if not raw:
        return None
    line = next((l for l in raw.strip().splitlines() if l.strip()), "")
    line = re.sub(r"^(?:arxiv\s*)?(?:search\s*)?(?:query)?\s*:\s*", "", line.strip(), flags=re.IGNORECASE)
    words = re.findall(r"[A-Za-z0-9][A-Za-z0-9\-]*", line)[:8]
    return " ".join(words) if len(words) >= 2 else None


def _arxiv_request(search_query: str, max_results: int) -> list[dict]:
    """One polite, time-limited ArXiv Atom query, relevance-sorted."""
    with _arxiv_lock:
        wait = _ARXIV_MIN_INTERVAL_S - (time.monotonic() - _arxiv_last_call[0])
        if wait > 0:
            time.sleep(wait)
        try:
            resp = requests.get(
                _ARXIV_API, headers=_URL_HEADERS, timeout=_ARXIV_TIMEOUT_S,
                params={"search_query": search_query, "start": 0, "max_results": max_results,
                        "sortBy": "relevance", "sortOrder": "descending"})
        finally:
            _arxiv_last_call[0] = time.monotonic()
    if resp.status_code != 200:
        raise RuntimeError(f"ArXiv API returned HTTP {resp.status_code}")
    out = []
    for entry in ET.fromstring(resp.content).findall("a:entry", _ATOM):
        abs_url = (entry.findtext("a:id", "", _ATOM) or "").strip().replace("http://", "https://")
        arxiv_id = abs_url.split("/abs/", 1)[-1] if "/abs/" in abs_url else ""
        title = re.sub(r"\s+", " ", entry.findtext("a:title", "", _ATOM) or "").strip()
        if not arxiv_id or not title:
            continue
        names = [re.sub(r"\s+", " ", a.findtext("a:name", "", _ATOM) or "").strip()
                 for a in entry.findall("a:author", _ATOM)]
        names = [n for n in names if n]
        out.append(dict(
            title=title,
            authors=", ".join(names[:3]) + (" et al." if len(names) > 3 else ""),
            year=(entry.findtext("a:published", "", _ATOM) or "")[:4],
            abstract=re.sub(r"\s+", " ", entry.findtext("a:summary", "", _ATOM) or "").strip(),
            arxiv_url=abs_url, pdf_url=f"https://arxiv.org/pdf/{arxiv_id}",
        ))
    return out


def _arxiv_search(words: str, max_results: int) -> list[dict]:
    """Terms ANDed first (most precise). If that yields fewer candidates than asked
    for -- an AND over 5-6 terms often matches one or two odd papers -- top up from an
    ORed query. AND hits stay first; the caller's reason step drops irrelevant ones."""
    terms = words.split()
    found = _arxiv_request(" AND ".join(f"all:{t}" for t in terms), max_results)
    if len(found) < max_results and len(terms) > 2:
        seen = {c["arxiv_url"] for c in found}
        for c in _arxiv_request(" OR ".join(f"all:{t}" for t in terms[:6]), max_results):
            if c["arxiv_url"] not in seen:
                seen.add(c["arxiv_url"])
                found.append(c)
        found = found[:max_results]
    return found


def _snippet(text: str, limit: int = 220) -> str:
    if len(text) <= limit:
        return text.rstrip(" .")
    return text[:limit].rsplit(" ", 1)[0].rstrip(" ,;:.")


def _parse_reasons(raw: str | None, n_candidates: int) -> dict[int, str]:
    """{1-based paper number: one-sentence reason} from the model's JSON reply."""
    if not raw:
        return {}
    start, end = raw.find("["), raw.rfind("]")
    if start == -1 or end <= start:
        return {}
    try:
        items = json.loads(raw[start:end + 1])
    except json.JSONDecodeError:
        return {}
    out: dict[int, str] = {}
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict):
            continue
        num, reason = item.get("paper"), str(item.get("reason") or "").strip()
        if isinstance(num, int) and 1 <= num <= n_candidates and reason and num not in out:
            out[num] = reason
    return out


def suggest_papers(missing: MissingFacts, question: str = "", user_key: str | None = None,
                   max_results: int = 5) -> list[PaperSuggestion]:
    """Real ArXiv papers that would fill a genuine coverage gap, each with a reason.

    Returns [] for a complete answer, for anything that is not a genuine coverage gap
    (Gate 2 failing to ground retrieved content, or a borderline Gate 1 judge call --
    the information may already be in the corpus), and on ANY failure. Costs two
    DeepSeek calls (search string, then one batched reason call); the caller applies
    the budget.
    """
    if missing is None or missing.is_complete:
        return []
    if not (missing.coverage_gap and missing.missing_info):
        return []
    question = question or missing.question
    gaps = "\n".join(f"- {g}" for g in missing.missing_info)
    try:
        query = _clean_search_string(_deepseek_text(
            _SEARCH_STRING_PROMPT.format(question=question or "(not recorded)", missing=gaps),
            40, user_key))
        if not query:
            return []
        candidates = _arxiv_search(query, 2 * max_results)
        if not candidates:
            return []
        listing = "\n".join(f"[{i}] {c['title']}\n    {c['abstract'][:600]}"
                            for i, c in enumerate(candidates, 1))
        reasons = _parse_reasons(_deepseek_text(
            _PAPER_REASON_PROMPT.format(question=question or "(not recorded)", missing=gaps,
                                        papers=listing), 600, user_key), len(candidates))
    except Exception as exc:  # noqa: BLE001 - ArXiv, network or quota: show nothing, never crash
        logger.warning("paper suggestion failed: %s", exc)
        return []
    suggestions = [
        PaperSuggestion(title=c["title"], authors=c["authors"], year=c["year"],
                        abstract_snippet=_snippet(c["abstract"]), arxiv_url=c["arxiv_url"],
                        pdf_url=c["pdf_url"], reason=reasons[i])
        for i, c in enumerate(candidates, 1) if i in reasons
    ]
    return suggestions[:max_results]
