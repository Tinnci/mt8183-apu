# Kukui Local API v1 (`kukui.api/1`)

Standardized local HTTP/1.1 + tmpfs contract across Kukui voice, ASR, display arbiter, NPU presence daemons, `ha-shell`, and `llm-gateway`.

## Services & Base URLs

| Service | Default Endpoint(s) | Env Override(s) | Keep-Alive |
|---|---|---|---|
| `kukui-display-agent` | `unix://$XDG_RUNTIME_DIR/kukui-display/agent.sock` (`0600`, host local) + `http://127.0.0.1:10710` (Docker/TCP) | `KUKUI_AGENT_SOCKET`, `KUKUI_AGENT_URL`, `AGENT_BASE_URL` | HTTP/1.1 (up to 64 req/conn) |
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

Projected into tmpfs `/run/user/<uid>/kukui-display/status.json` under `voice_activity` (legacy `status.ini` has been retired):
- `phase`: `idle | listening | stt | thinking | searching | executing | clarifying | confirming | speaking | paused | resume | error | no_input | playback_finished`
- `source`, `summary`, `detail`, `transcript`, `response`, `is_final` (`bool`), `corr_id`, `expires_ms`, `motion`

### Real-Time Push & Unified Control Endpoints
- `GET /api/v1/events/stream`: Server-Sent Events (`text/event-stream`) over UDS/TCP streaming:
  - `event: status`: includes inline `voice_activity` snapshot when active (`ha-shell` triggers full sync + model update).
  - `event: voice_delta`: inline partial ASR `voice_activity` updates delivered directly to `ha-shell` in RAM without rewriting or re-reading `status.json`.
  - `event: dashboard`: triggers `ha_layer_dashboard_refresh()` in `ha-shell`.
  - `event: ui_card`: pushes a declarative GenUI card payload (`{"title", "subtitle", "blocks", "actions", "ttl_s", "pin", ...}` or `{"dismiss": true}`) to `ha-shell` (`HA_OVERLAY_MODE_UI_CARD`).
  (`GFileMonitor` on `status.json` and `dashboard.json` remains active as automatic fallback.)
- Declarative GenUI Card Routes (`kukui-display-agent` <-> `llm-gateway` <-> `ha-shell`):
  - `GET /api/v1/ui/card`: returns the active non-expired UI card (`{"ok": true, "card": {...}|null}`).
  - `POST /api/v1/ui/card`: sets the active card (`title`, `subtitle`, `kind`, `blocks` supporting `stat_row` / `checklist` / `keyvalue` / `timeline` / `table` / `callout`, `actions`, `ttl_s` `5..600`, `pin`), updates expiration, and fans out `event: ui_card` over SSE.
  - `POST /api/v1/ui/card/dismiss`: clears the active card and emits `event: ui_card` with `{"dismiss": true}`.
  - `POST /api/v1/ui/card/action`: dispatches an interactive card or checklist action (`ha_service` with `service`/`domain`+`data`, `prompt` with `text`, or `dismiss`) to Home Assistant.
- `GET /api/v1/faults`: returns bounded JSONL crash snapshots captured via systemd `OnFailure=kukui-fault-capture@%n.service` (filterable by `?unit=...&limit=...`). Also inspectable via `kukui_logctl.py faults`. Optional off-device `>=WARNING` / fault forwarding can be configured via `~/.config/kukui-display/remote-log.env` (`KUKUI_REMOTE_SYSLOG_HOST` UDP RFC 5424 or `KUKUI_REMOTE_LOG_URL`).
- `POST /api/v1/display/power-key`: Unified Tier-5 `PHYSICAL` handler for `{"action": "single" | "double"}` (`single` toggles `ACTIVE <-> STANDBY`; `double` switches to `OFF`), replacing duplicate `evdev` handling inside `ha-shell`. `kukui-display-agent` uses persistent `dbus_next` session D-Bus control (`DisplayHardwareController`) with `gdbus` fallback; dead `gsd-color` `gsettings` calls were removed and HTTP routing/voice state live in modular `http_router.py` and `voice_state_machine.py`.
- **In-Process Satellite, Playback & Disconnect Grace:** `wyoming_log_wrapper.py` handles `voice-event.py` / `wake-display.sh` callbacks (`inproc_hooks: true`), in-process streaming-only capture RMS (`/run/user/<uid>/kukui-capture-level` unlinked while idle; standalone `audio-level.py` subprocess removed), 250 ms post-wake pre-roll flush, instant `<2 ms` wake-word barge-in abort (`POST /api/v1/voice/barge-in`), and a `5.0 s` local no-speech `AudioStop` guard (`KUKUI_NO_SPEECH_TIMEOUT_S`). When `vp6-vad-proxy` runs in `native_mww` mode (`/run/user/<uid>/vp6-vad.json`), `_apply_wakeword_config` skips Docker `wakeword` container recreation (`skipped: "native_mww"`). `snd-command-wrapper.sh` streams 24 kHz TTS playback (`--snd-command-rate 24000`, `KUKUI_SPEAKER_MAX_VOLUME=0.85` / `KUKUI_TTS_MAX_VOLUME=0.85` peak caps) + 80 ms PCM RMS updates (`inproc_snd: true`, `WYOMING_INPROC_SND=1`) over UDS keep-alive while stopping active earcons/fillers on `playback_started`; `mic-command-wrapper.sh` captures natively from `kukui_aec_source` on a lockstep 10 ms PipeWire/ALSA clock (`480` quantum @ `48000 Hz`, ALSA `period-size = 480`, `webrtc.gain_control = true` + `+14 dB` F32 capture gain + `mic_volume_multiplier = 1.5`, default sink `kukui_voice_sink`), and `voice-error.sh disconnected` waits for `KUKUI_DISCONNECT_GRACE_SECONDS` (default `5.0 s`) so transient HA restarts cancel cleanly without noisy alert audio.
- **Streaming LLM -> Edge TTS & Offline Fallback (`llm-gateway`, `hass-edge-tts`):** Final tool-free answers from `llm-gateway` stream directly into HA `ChatLog.async_add_delta_content_stream()`, feeding `hass-edge-tts` `_process_tts_stream()` with CJK clause-paced chunking (`(8, 18, 32)` chars). Short confirmation phrases (`<= 32` chars) are cached in a bounded 64-entry RAM LRU; on `NoAudioReceived` or WAN timeout/network error, semantic fallback clips from `/config/tts_fallback/` (`EDGE_TTS_FALLBACK_DIR`) are served with `fallback_used: true` in `DATA_LAST_SYNTHESIS_TRACE`.

### Opt-In Redacted Turn Evaluation Traces
- Opted in via `KUKUI_EVAL_TRACES=1` and `KUKUI_EVAL_MODE=all` in `/home/user/.config/kukui-display/agent.env` (tmpfs `/run/user/<uid>/kukui-display/eval-traces.jsonl`, 200-entry ring, `slow_e2e_ms: 6000`). No raw speech or LLM replies are written to `journald` or eMMC.
- `GET /api/v1/eval/traces?include_text=1&limit=50`: inspect RAM-buffered traces (scrubbed of phone numbers, emails, and bearer/API tokens; annotated with stage timings and anomalies `slow_e2e`, `retry_15s`, `barge_in`, `dropped_event`, `truncated_response`).
- `POST /api/v1/eval/traces/config`: toggle `{"enabled": true|false, "mode": "anomalies"|"all"}` at runtime; analyze offline with `tools/analyze_voice_traces.py`.
- `POST /api/v1/eval/traces/forget-last`: pop the newest trace from `eval_traces` and atomically rewrite `eval-traces.jsonl` in tmpfs (triggered automatically by `"忘掉刚才那句"` alongside `VoiceMemory` and `TraceStore` scrub).

### Spatiotemporal Household Harness & Capabilities (`llm-gateway`, `ha-shell`, `mt8183-apu`)
- **Turn-Scoped Revertible Effects & LIFO Cleanup (`runtime.py`, `conversation.py`, `household_mode.py`):** Per-satellite/room `TurnController` tracks turn tokens and LIFO disposers (`async_finish` rolls back transient turn effects such as `media_player` ducking during voice turns even on cancellation/error). `HouseholdModeManager` composes `awake | quiet | sleep | movie | away | guest` scene baselines with revertible entity snapshots.
- **Reactive Coeffect Registry (`coeffect_registry.py`, `tools_registry.py`):** Declarative `CapabilityPlugin` definitions dynamically activate/deactivate tool schemas and fast paths (`local_todo`, `timer`, `intercom`, `household_mode`, `genui`, `roommind`) based on live entity availability and turn policy.
- **Temporal Awareness (`TimeContextContributor` in `context.py`):** Injects localized `Asia/Shanghai` time & elapsed interval headers with a 10 min KV-cache throttle; turns with `allowed_tools == ()` omit bulk HA exposed-entity inventory for lower TTFT.

### RoomMind <-> Voice Loop Integration (`llm-gateway`, `roommind`, `kukui-display-agent`)
- **Implicit Satellite Spatial Context:** `llm-gateway` resolves `assist_satellite.*` -> HA `area_id` (`wo_shi`) as `default_area_id` in `TurnLoopContext`, so commands without an explicit room apply to the current room while explicit room names or `全屋`/`全局` override cleanly.
- **Policy-First Coexistence & Holdout:** While `switch.roommind_<area>_climate_control` is `on`, AC setpoint intents route to `roommind.set_override` (default timed hold `4.0 h` unless `永久`/`一直` or explicit duration is given), AC turn-off pauses RoomMind first so the 30 s MPC tick does not revert user intent, and manual fan turn-off engages a 60 min `manual_override_holdout` in `AirflowControlManager`.
- **Hands-Free Climate & Sleep Fast Paths / LLM Tools:** Supports relative delta (`调高一度`), subjective comfort (`我有点冷`), preset overrides (`eco`/`boost`), schedule restore (`取消覆盖`/`恢复日程`), and `roommind.sleep_action` (`pre_warm`, `sleep_now`, `skip_tonight`, `clear`). Exposed HA tools `roommind_get_status` and `roommind_control` allow conversational diagnostics and control alongside `custom_components.roommind: info` logging.
- **Sleep-Safe VP6 Occupancy & Lock-Screen Projection:** `binary_sensor.kukui_mt8183_vp6_npu_kukui_vp6_visual_presence` and `..._voice_activity` feed RoomMind `wo_shi` occupancy eco (60 min delay), suppressed during active sleep phase/blanket heating/quiet hours. `room_environment.py` projects `温控已暂停`, `手动 X °C (<dur>)`, honest `推测制热`/`推测制冷` (`estimated_hvac_action` when `observation_status == "unknown"`), and `预热被窝`/`睡眠模式` badges.

### Privacy & Ordering Invariants
- Live/final `transcript` and assistant `response` strings live **only in RAM/tmpfs** (`voice_activity` for the active turn) and **must never** be written to `voice_events` history ring buffers, `journald`, or container logs.
- All local callers (`voice-event.py`, `snd-command-wrapper.sh`, Python/container publishers) emit monotonic nanoseconds (`time.monotonic_ns()`). `_set_voice_event` enforces `emitted_ns` monotonic ordering strictly within the same `(source, clock_scale)` so cross-source transitions (`doubao_asr` / `satellite` / `snd-command`) are never dropped.

## Diagnostic Logging & Runtime Log-Level Control

All components emit logs into RAM `journald` (structured JSON `{"svc","lvl","event","msg","corr_id","fields"}` for host daemons/`ha-shell`, or container logs normalized by `kukui_logctl.py`) and are queryable uniformly via `python3 /opt/mtk-apu/kukui_logctl.py` or `GET /api/v1/logs/recent`.

| Component | Startup Env / Config | CLI / Live Control | Key Diagnostic Events |
|---|---|---|---|
| `vp6-vad-proxy` | `VP6_LOG_LEVEL` or `KUKUI_LOG_LEVEL` (`~/.config/kukui-display/vp6-vad.env`) | `--debug`, `kill -USR2` | `startup`, `log_level_changed`, native wake detection + `vp6` ms, Wyoming client connect/disconnect |
| `wakeword` (Docker, retired in `native_mww`) | `wyoming-openwakeword` cmd (`journald` driver, tag `wakeword`); only required in fallback hot-standby mode (`:10400` omitted when `vp6-vad-proxy` runs `native_mww`) | Container cmd `--debug` | `Ready`, wake-word detections |
| `wyoming-satellite` | `WYOMING_LOG_LEVEL` or `KUKUI_LOG_LEVEL` (`~/.config/kukui-display/satellite.env`) | `--debug`, `kill -USR2` | `startup`, `log_level_changed`, `voice_hook`, `voice_event_post_failed`, `wake_display_failed`, `voice_error_triggered`, `snd_playback_started`, `snd_playback_finished`, `snd_playback_failed`, `snd_event_post_failed` |
| `doubao-asr` (Docker) | `/home/user/homeassistant/doubao-asr-data/options.json` (`"debug_logging": true`) | `--log-level INFO\|DEBUG`, `GET :10301/api/v1/metrics` | `Doubao ASR streaming request started/completed` (latencies, frame & char counts; no raw transcript) |
| `homeassistant` (Docker) | `/home/user/homeassistant/config/configuration.yaml` (`logger.logs`: `custom_components.llm_gateway: info`, `custom_components.edge_tts: info`, `homeassistant.components.assist_pipeline: info`) | `POST http://127.0.0.1:8123/api/services/logger/set_level` | Assist pipeline runs, `llm_gateway` model route/iteration/tool calls, `Edge TTS synthesized` (`voice`, `chars`, `bytes`, `elapsed_ms`) |
| `kukui-display-agent` | `KUKUI_LOG_LEVEL` (`~/.config/kukui-display/agent.env`) | `GET /api/v1/logs/level`, `POST /api/v1/logs/level` (`DEBUG\|INFO\|WARNING\|ERROR\|toggle`), `kill -USR2` | `startup`, `log_level_changed`, `voice_phase_transition`, `voice_interim_update`, `voice_event_dropped` (`drop_reason`), `voice_event_expired`, `http_error`, `ha_ws_connected`, `ha_ws_disconnected` |
| `ha-shell` | `HA_SHELL_LOG_LEVEL` (`~/.config/ha-shell/env` sourced by `ha-shell-session`) | `--debug`, `--log-level=<level>`, `gapplication action io.github.tinnci.HaShell set-log-level "'debug'"` | `startup`, `log_level_changed`, `status_watch_attached`, `status_file_event`, `dashboard_watch_attached`, `dashboard_state_changed`, `dashboard_refresh_failed`, `voice_state_changed`, `overlay_mode_changed`, `voice_auto_dismiss` |

- `GET /api/v1/logs/level` -> `{"ok": true, "api_version": 1, "level": "INFO", "debug": false}`.
- `POST /api/v1/logs/level` with `{"level": "DEBUG"|"INFO"|"WARNING"|"ERROR"|"toggle"}` -> returns updated level or `400 invalid_log_level`.
- `GET /api/v1/voice/events` includes `"corr_id"` and, when an event is ignored or rejected, `"dropped": true` and `"drop_reason"` (e.g., `playback_id_mismatch`, `clock_order_dropped`, `invalid_emitted_ns`, `doubao_asr_late`, `wake_detector_ready_ignored`, `cue_only`) without storing raw transcript or response text.
