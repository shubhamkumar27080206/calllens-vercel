# CallLens on Vercel

Static dashboard (`public/`) + stateless FastAPI (`api/index.py`). No WebSockets, so it runs on Vercel's free tier.

## Deploy
```bash
npm i -g vercel
cd calllens-vercel
vercel          # first deploy (preview)
vercel --prod   # production URL
```
Or push this folder to GitHub and "Import Project" in Vercel. No env vars are required.

## Use
1. Open your Vercel URL. Settings opens automatically: add API keys (Groq gives speech-to-text + fast Llama; also Gemini, OpenRouter, Anthropic). More keys = more racing agents = faster first answer and more free quota.
2. Join the meeting on teams.microsoft.com (Chrome/Edge). In CallLens choose "Teams tab audio", press Start, pick the Teams tab, tick **Share tab audio**.
3. When someone speaks it is transcribed; questions are analysed (quick fact / explain / from the call / summary) and answered by the fastest agent. "Analyze call" fills the Summary panel.

## Optional env vars (Vercel dashboard)
- `APP_TOKEN` — require this token (set it in Settings) so strangers cannot use your deployment.
- `GROQ_KEYS`, `GEMINI_KEYS`, `OPENROUTER_KEYS`, `ANTHROPIC_KEYS` — server-side fallback keys (comma separated) used when the browser sends none.
- `*_MODEL` overrides, e.g. `GROQ_MODEL`, `STT_MODEL`.

## Notes
- Keys are kept in browser localStorage and sent per request over HTTPS; the server never stores them. Use keys with spending limits.
- Tell call participants that the call is transcribed.
