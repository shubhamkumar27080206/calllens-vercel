"""CallLens on Vercel (stateless FastAPI).
POST /api/transcribe : raw audio/webm body  -> Groq Whisper -> {"text": ...}
POST /api/answer     : {question, transcript, keys[]} -> NDJSON stream from the FASTEST agent
Keys come from the dashboard (browser localStorage) per request and are never stored here.
Optional env fallbacks: GROQ_KEYS, GEMINI_KEYS, OPENROUTER_KEYS, ANTHROPIC_KEYS, APP_TOKEN.
"""
import os, re, json, time, asyncio
import httpx
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse, JSONResponse

app = FastAPI()
http = httpx.AsyncClient(timeout=httpx.Timeout(30, connect=8))
COOL = {}  # key-id -> timestamp until which a failing key is skipped (best effort on warm instances)

PROVIDERS = {
    "groq": ("oai", "https://api.groq.com/openai/v1", "llama-3.3-70b-versatile"),
    "gemini": ("oai", "https://generativelanguage.googleapis.com/v1beta/openai", "gemini-2.0-flash"),
    "openrouter": ("oai", "https://openrouter.ai/api/v1", "meta-llama/llama-3.3-70b-instruct:free"),
    "anthropic": ("anthropic", "", "claude-haiku-5-5"),
}


class Agent:
    def __init__(self, provider, key, n):
        self.kind, self.url, dm = PROVIDERS[provider]
        self.model = os.getenv(provider.upper() + "_MODEL", dm)
        self.key, self.name, self.id = key, f"{provider}-{n}", provider + key[-6:]

    async def stream(self, system, user, max_tokens):
        if self.kind == "anthropic":
            req = dict(url="https://api.anthropic.com/v1/messages",
                       headers={"x-api-key": self.key, "anthropic-version": "2023-06-01"},
                       json={"model": self.model, "max_tokens": max_tokens, "stream": True, "system": system,
                             "messages": [{"role": "user", "content": user}]})
        else:
            req = dict(url=f"{self.url}/chat/completions", headers={"Authorization": f"Bearer {self.key}"},
                       json={"model": self.model, "stream": True, "temperature": 0.2, "max_tokens": max_tokens,
                             "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
        async with http.stream("POST", **req) as r:
            if r.status_code != 200:
                await r.aread()
                raise RuntimeError(f"{self.name}: HTTP {r.status_code}")
            async for line in r.aiter_lines():
                if not line.startswith("data:"):
                    continue
                d = line[5:].strip()
                if d == "[DONE]":
                    break
                try:
                    j = json.loads(d)
                    t = (j.get("delta") or {}).get("text") if self.kind == "anthropic" \
                        else j["choices"][0]["delta"].get("content")
                except Exception:
                    continue
                if t:
                    yield t


def build_agents(keys):
    items = [(k.get("provider"), (k.get("key") or "").strip()) for k in keys]
    items = [(p, k) for p, k in items if p in PROVIDERS and len(k) > 8]
    if not items:  # fall back to server env keys
        for p in PROVIDERS:
            items += [(p, k.strip()) for k in os.getenv(p.upper() + "_KEYS", "").split(",") if len(k.strip()) > 8]
    count, out = {}, []
    for p, k in items:
        count[p] = count.get(p, 0) + 1
        out.append(Agent(p, k, count[p]))
    return out


async def race(agents, system, user, max_tokens):
    """Run every healthy agent at once; the first one to emit a token wins, others are cancelled."""
    live = [a for a in agents if COOL.get(a.id, 0) < time.time()] or agents
    gens = {a: a.stream(system, user, max_tokens) for a in live}
    tasks = {asyncio.create_task(g.__anext__()): a for a, g in gens.items()}
    pending = set(tasks)
    try:
        while pending:
            done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
            for t in done:
                a = tasks[t]
                try:
                    first = t.result()
                except Exception:
                    COOL[a.id] = time.time() + 60
                    continue
                for p in pending:
                    p.cancel()
                for o, g in gens.items():
                    if o is not a:
                        asyncio.create_task(g.aclose())
                yield a.name, first
                async for c in gens[a]:
                    yield a.name, c
                return
        raise RuntimeError("All agents failed or are rate-limited. Check keys / wait a minute.")
    finally:
        for p in pending:
            p.cancel()


# ---- question analysis: pick the fastest suitable strategy before calling any model ----
FMT = ("Line 1 must start with 'ANSWER: ' and give the direct answer in at most 18 words. "
       "Then at most {n} short bullets starting with '• '. No preamble, no markdown, no bold. "
       "Reply in the same language as the question.")
SUMMARY = re.compile(r"summar|recap|action item|key points|decisions|minutes|next steps|सारांश", re.I)
CALL = re.compile(r"\b(in|from|during) (the|this) (call|meeting|discussion)|\b(we|they|he|she|someone|who)\b.*"
                  r"\b(said|decid|discuss|agree|mention|promis|assign|suggest)|\bso far\b|\bearlier\b|\bdeadline\b|"
                  r"\bowner\b|मीटिंग|कॉल", re.I)
EXPLAIN = re.compile(r"^(how|why|explain|compare|difference|steps|walk me|कैसे|क्यों)|\bdifference between\b|\bstep[- ]by[- ]step\b", re.I)


def plan(q, has_transcript):
    if SUMMARY.search(q) and has_transcript:
        return ("summary", "You analyze call transcripts. Plain text. Headings exactly: SUMMARY, KEY POINTS, DECISIONS, "
                "ACTION ITEMS, OPEN QUESTIONS. Use '• ' bullets, max 200 words, 'None' if empty. Same language as transcript.",
                450, True)
    if CALL.search(q) and has_transcript:
        return ("call", "You are a live call copilot. Answer ONLY from the transcript; if it is not said, write "
                "'ANSWER: Not mentioned in the call.' " + FMT.format(n=4), 300, True)
    if EXPLAIN.search(q.strip()):
        return ("explain", "You are a sharp expert assistant. " + FMT.format(n=5), 380, False)
    return ("fact", "You are a fast expert assistant. Be extremely brief. " + FMT.format(n=3), 170, False)


def denied(req):
    t = os.getenv("APP_TOKEN", "")
    if t and req.headers.get("x-app-token") != t:
        return JSONResponse({"error": "Wrong or missing access token (Settings)."}, 401)


def nd(o):
    return json.dumps(o, ensure_ascii=False) + "\n"


@app.post("/api/answer")
async def answer(req: Request):
    if (d := denied(req)):
        return d
    b = await req.json()
    q = (b.get("question") or "").strip()[:1500]
    transcript = (b.get("transcript") or "").strip()
    if not q:
        return JSONResponse({"error": "Empty question."}, 400)
    agents = build_agents(b.get("keys") or [])
    if not agents:
        return JSONResponse({"error": "Add at least one API key in Settings (gear icon)."}, 400)
    kind, system, max_tokens, ctx = plan(q, bool(transcript))
    user = (f"TRANSCRIPT:\n{transcript[-5000:]}\n\n" if ctx else "") + (f"QUESTION: {q}" if kind != "summary" else "Analyze the call now.")

    async def gen():
        t0, started = time.time(), False
        yield nd({"t": "plan", "kind": kind, "agents": len(agents)})
        try:
            async for name, chunk in race(agents, system, user, max_tokens):
                if not started:
                    started = True
                    yield nd({"t": "meta", "agent": name, "ttft": int((time.time() - t0) * 1000)})
                yield nd({"t": "d", "x": chunk})
            yield nd({"t": "end"})
        except Exception as e:
            yield nd({"t": "err", "m": str(e)})

    return StreamingResponse(gen(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"})


HALLU = {"thank you.", "thanks for watching.", "you", "bye.", "thank you", "."}


@app.post("/api/transcribe")
async def transcribe(req: Request):
    if (d := denied(req)):
        return d
    audio = await req.body()
    ks = [k.strip() for k in req.headers.get("x-stt-keys", "").split(",") if len(k.strip()) > 8] or \
         [k.strip() for k in os.getenv("GROQ_KEYS", "").split(",") if k.strip()]
    if not ks:
        return JSONResponse({"error": "Add a Groq key in Settings (used for speech-to-text)."}, 400)
    if len(audio) < 3000:
        return {"text": ""}
    data = {"model": os.getenv("STT_MODEL", "whisper-large-v3-turbo"), "response_format": "json", "temperature": "0"}
    lang = req.headers.get("x-stt-lang", "")
    if lang:
        data["language"] = lang
    start = int(time.time()) % len(ks)
    for i in range(len(ks)):
        r = await http.post("https://api.groq.com/openai/v1/audio/transcriptions",
                            headers={"Authorization": f"Bearer {ks[(start + i) % len(ks)]}"},
                            files={"file": ("a.webm", audio, "audio/webm")}, data=data)
        if r.status_code == 200:
            t = r.json().get("text", "").strip()
            return {"text": "" if t.lower() in HALLU or len(t) < 2 else t}
    return JSONResponse({"error": "Speech-to-text failed (check Groq key / rate limit)."}, 502)
