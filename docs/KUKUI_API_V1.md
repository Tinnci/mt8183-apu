# Kukui Local API v1 (`kukui.api/1`)

Standardized local HTTP/1.1 + tmpfs contract across Kukui voice, ASR, display arbiter, NPU presence daemons, `ha-shell`, and `llm-gateway`.

## Services & Base URLs

| Service | Default Base URL | Env Override(s) | Keep-Alive |
|---|---|---|---|
| `kukui-display-agent` | `http://127.0.0.1:10710` | `KUKUI_AGENT_URL`, `AGENT_BASE_URL` | HTTP/1.1 (up to 64 req/conn) |
| `doubao-asr` (diagnostics HTTP) | `http://127.0.0.1:10301` | `--metrics-uri` | HTTP/1.0/1.1 (`Connection: close`) |

- Canonical path prefix: `/api/v1/*`.
- Legacy unprefixed paths (`/health`, `/voice/event`, `/display/state`, `/metrics`, ...) remain supported as transparent aliases.

## Common Headers

- **Request:**
  - `X-Kukui-Client`: caller identifier (`wyoming-satellite`, `doubao-asr`, `vp6-proximity`, `ha-shell`, `llm-gateway`)
  - `X-Correlation-Id`: 8–32 char turn/request correlation token
  - `Content-Type: application/json` (required on `/api/v1/dashboard/action`; recommended on all POSTs)
  - Browser `Origin` header is forbidden (`403 browser_origin_forbidden`) on all mutating POST routes.
- **Response:**
  - `X-Kukui-Api-Version: 1`
  - `X-Correlation-Id`: echoed when provided
  - `Cache-Control: no-store`

## Standard Response & Error Envelopes

Every JSON response includes `"ok": bool` and `"api_version": 1`. Errors follow:

```json
{
  "ok": false,
  "api_version": 1,
  "error_code": "invalid_json | payload_too_large | browser_origin_forbidden | ...",
  "error": "human-readable message"
}
```

- Max POST JSON body size: `16384` bytes (`413 payload_too_large` above limit).
- Machine-readable discovery: `GET /api/v1/schema` on both `:10710` and `:10301`.

## Live ASR Transcript & Assistant Response Contract (`voice/event` & `status.json`)

Callers (`doubao-asr` on interim/final results, `wyoming-satellite/voice-event.py` on final transcript/synthesize/tts-played, `snd-command-wrapper.sh` on playback start/finish) `POST /api/v1/voice/event`:

```json
{
  "source": "doubao_asr",
  "phase": "listening",
  "status": "ok",
  "summary": "请用一句",
  "transcript": "请用一句",
  "is_final": false,
  "corr_id": "a1b2c3d4",
  "emitted_ns": "123456789000"
}
```

When Wyoming receives the TTS answer (`synthesize`), `voice-event.py synthesize` posts `phase: "speaking"` with `"response"` (up to 240 chars); `kukui-display-agent` carries both `transcript` (user query) and `response` (assistant reply) across `speaking -> playback_finished` with a 3000 ms terminal hold and timer-driven cleanup at `expires_ms`.

Projected into tmpfs `/run/user/<uid>/kukui-display/status.json` under `voice_activity`:
- `phase`: `idle | listening | stt | thinking | speaking | paused | resume | error | no_input | playback_finished`
- `source`, `summary`, `detail`, `transcript`, `response`, `is_final` (`bool`), `corr_id`, `expires_ms`, `motion`

### Privacy & Ordering Invariants
- Live/final `transcript` and assistant `response` strings live **only in RAM/tmpfs** (`voice_activity` for the active turn) and **must never** be written to `voice_events` history ring buffers, `journald`, or container logs.
- All local callers (`voice-event.py`, `snd-command-wrapper.sh`, Python/container publishers) emit monotonic nanoseconds (`time.monotonic_ns()`). `_set_voice_event` enforces `emitted_ns` monotonic ordering strictly within the same `(source, clock_scale)` so cross-source transitions (`doubao_asr` / `satellite` / `snd-command`) are never dropped.
