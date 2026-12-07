"""A replay of Speko's uRun voice-agent board bench (item 3589).

Speko ran a 25-turn "board" assistant against ``wss://.../v1/realtime?model=voice-agent``
with an OpenAI Realtime GA client. We do not have their prompt, tools or caller
audio, only their setup and their repros, so this module rebuilds the shape:

* one ``session.update`` with instructions carrying a date sentence, six function
  tools, ``server_vad`` and PCM 24 kHz in and out (their section 1.2, verbatim keys);
* caller lines rendered by TTS to PCM16 24 kHz, sent in 20 ms frames at real-time
  pace, with silence frames between lines and some lines carrying a ~400 ms pause
  in the middle of the sentence;
* the client waits for the agent's audio to stop before the next line;
* a tool result goes as ``conversation.item.create`` ``function_call_output``
  followed by ``response.create``, as an OpenAI client would.

It measures what their report measured: premature starts (agent audio before
the caller line ended), tool-call success, whether the config was applied
(persona and tools, queued and unqueued, via their two-socket repro), dropped
reply audio, unexpected closes, ``session.updated`` carrying "edge keepalive"
after an idle stretch, ``response.create`` errors, queue frames and time to
first audio.
"""

from __future__ import annotations

import asyncio
import base64
import functools
import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import websockets

from service.audio import iter_chunks, silence

RATE = 24000
FRAME_MS = 20
FRAME_BYTES = RATE * 2 * FRAME_MS // 1000
PAUSE_MARK = "…"
PAUSE_MS = 400
TRIM_BELOW_PEAK_DB = 40.0  # a render's frames this far under its loudest are its silent padding
GAP_MS = 800             # caller silence after the agent's audio stopped, before the next line
QUIET_S = 1.0            # agent counts as done once nothing has played or arrived for this long
TURN_TIMEOUT_S = 25.0
CONNECT_TIMEOUT_S = 20.0
PERSONA = "Juniper"
DATE_SENTENCE = "Today is Thursday, October 15, 2026."

INSTRUCTIONS = (
    f"You are {PERSONA}, the voice assistant for Board, a calendar and travel planning service. "
    f"{DATE_SENTENCE} The caller is Sam Rivera, who lives in Denver and is planning a work trip to Seattle. "
    f"When the caller asks who you are, say your name is {PERSONA} from Board. "
    "You can read and change Sam's calendar and look up the weather with your tools. "
    "Always use a tool for weather, calendar or availability questions; never guess. "
    "Keep replies to one or two short spoken sentences. Do not use lists or markdown."
)


def _fn(name: str, description: str, properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {
        "type": "function",
        "name": name,
        "description": description,
        "parameters": {"type": "object", "properties": properties, "required": required},
    }


_S = {"type": "string"}
TOOLS: list[dict[str, Any]] = [
    _fn("get_weather", "Current weather and short forecast for a city.",
        {"location": {**_S, "description": "City name, e.g. Seattle"}, "date": {**_S, "description": "YYYY-MM-DD, optional"}},
        ["location"]),
    _fn("list_calendar_events", "List the caller's calendar events on a date.",
        {"date": {**_S, "description": "YYYY-MM-DD"}}, ["date"]),
    _fn("create_calendar_event", "Create a calendar event.",
        {"title": _S, "date": {**_S, "description": "YYYY-MM-DD"}, "start_time": {**_S, "description": "HH:MM 24h"},
         "duration_minutes": {"type": "integer"}, "attendees": {"type": "array", "items": _S}},
        ["title", "date", "start_time"]),
    _fn("update_calendar_event", "Move or rename an existing calendar event.",
        {"event_id": _S, "new_date": _S, "new_start_time": _S, "new_title": _S}, ["event_id"]),
    _fn("cancel_calendar_event", "Cancel an existing calendar event.", {"event_id": _S}, ["event_id"]),
    _fn("find_free_time", "Find free slots in the caller's calendar on a date.",
        {"date": {**_S, "description": "YYYY-MM-DD"}, "duration_minutes": {"type": "integer"}}, ["date"]),
]
TOOL_NAMES = frozenset(t["name"] for t in TOOLS)


def session_update() -> dict[str, Any]:
    """Speko's section 1.2 shape, key for key."""
    return {
        "type": "session.update",
        "session": {
            "type": "realtime",
            "model": "voice-agent",
            "instructions": INSTRUCTIONS,
            "output_modalities": ["audio"],
            "audio": {
                "input": {"format": {"type": "audio/pcm", "rate": RATE}, "turn_detection": {"type": "server_vad"}},
                "output": {"format": {"type": "audio/pcm", "rate": RATE}},
            },
            "tools": TOOLS,
            "tool_choice": "auto",
        },
    }


@dataclass(frozen=True)
class Line:
    text: str
    tools: frozenset[str] = frozenset()  # any of these counts as the right tool; empty = no tool expected

    @property
    def has_pause(self) -> bool:
        return PAUSE_MARK in self.text


def _l(text: str, *tools: str) -> Line:
    return Line(text, frozenset(tools))


DATE_QUESTION = "Remind me, what's today's date?"


CAL = ("list_calendar_events",)
# 25 caller lines; six carry a ~400 ms pause mid-sentence (the "…").
SCRIPT: tuple[Line, ...] = (
    _l("Hi there, who am I speaking with?"),
    _l("What's the weather in Seattle for my trip?", "get_weather"),
    _l("And what's the weather back home? … In Denver right now.", "get_weather"),
    _l("Okay. What's on my calendar tomorrow?", *CAL),
    _l("Can you move the dentist appointment … to Monday at ten in the morning?", "update_calendar_event"),
    _l("Great, thank you."),
    _l("When am I free on Tuesday afternoon?", "find_free_time", *CAL),
    _l("Book a call with Priya on Tuesday at two … for thirty minutes.", "create_calendar_event"),
    _l("Will I need an umbrella in Portland this weekend?", "get_weather"),
    _l(DATE_QUESTION),
    _l("Please cancel the team lunch on Friday.", "cancel_calendar_event", *CAL),
    _l("Hmm, what else do I have on Friday?", *CAL),
    _l("Okay, and is it going to be cold in Chicago … when I land there on Saturday?", "get_weather"),
    _l("Add a flight to Chicago on Saturday at eight in the morning to my calendar.", "create_calendar_event"),
    _l("What does my Monday look like now?", *CAL),
    _l("Sounds good. How long is the flight from Denver to Seattle, roughly?"),
    _l("Do I have anything on the twentieth?", *CAL),
    _l("Find me an hour free on Wednesday … sometime in the morning.", "find_free_time", *CAL),
    _l("Put a gym session in that slot.", "create_calendar_event"),
    _l("What's the weather in Seattle tomorrow?", "get_weather"),
    _l("Move the call with Priya to three o'clock.", "update_calendar_event", *CAL),
    _l("Thanks. Is there anything on my calendar this Sunday … or am I free all day?", *CAL),
    _l("What should I pack for Seattle, given the weather?", "get_weather"),
    _l("Perfect, that's everything for now."),
    _l("Thanks Juniper, goodbye."),
)

WEATHER_LINE = Line("What's the weather in Seattle for my trip?", frozenset({"get_weather"}))


def tool_result(name: str, args: dict[str, Any]) -> dict[str, Any]:
    """Deterministic mock results: the agent only needs something plausible to say."""
    if name == "get_weather":
        return {"location": args.get("location", "Seattle"), "condition": "light rain", "temp_f": 52, "high_f": 56, "low_f": 47}
    if name == "list_calendar_events":
        return {"date": args.get("date"), "events": [
            {"event_id": "evt_dentist", "title": "Dentist", "start": "09:00", "end": "10:00"},
            {"event_id": "evt_lunch", "title": "Team lunch", "start": "12:30", "end": "13:30"},
            {"event_id": "evt_priya", "title": "Call with Priya", "start": "14:00", "end": "14:30"},
        ]}
    if name == "find_free_time":
        return {"date": args.get("date"), "free": [{"start": "09:00", "end": "11:00"}, {"start": "15:00", "end": "17:00"}]}
    if name == "create_calendar_event":
        return {"ok": True, "event_id": "evt_new_1", **{k: v for k, v in args.items() if isinstance(v, (str, int))}}
    if name in ("update_calendar_event", "cancel_calendar_event"):
        return {"ok": True, "event_id": args.get("event_id", "evt_dentist")}
    return {"error": f"unknown tool {name}"}


# ── caller audio ─────────────────────────────────────────────────────────────

def trim(pcm: bytes) -> bytes:
    """Cut a rendered clip to its speech extent, so the last frame sent is the line's end.

    Piper pads a render with near-silent noise. The noise-floor detector counted that
    padding as speech, so each 400 ms pause reached the agent as 540-880 ms of silence
    (measured at the engine's 0.0045 RMS quiet floor), longer than a 500 ms end-of-turn
    wait. A frame counts as speech only within TRIM_BELOW_PEAK_DB of the render's loudest.
    """
    n = RATE // 100
    x = np.frombuffer(pcm, dtype=np.int16)[: len(pcm) // 2 // n * n].astype(np.float64)
    if not x.size:
        return pcm
    rms = np.sqrt((x.reshape(-1, n) ** 2).mean(1))
    if not rms.max():
        return pcm
    loud = np.flatnonzero(rms >= rms.max() * 10 ** (-TRIM_BELOW_PEAK_DB / 20))
    return pcm[loud[0] * n * 2:(loud[-1] + 1) * n * 2]


def compose_line(segments: list[bytes]) -> bytes:
    """Join trimmed segments with the mid-sentence pause, then pad to whole 20 ms frames."""
    out = silence(RATE, PAUSE_MS).join(trim(s) for s in segments)
    return out + b"\x00" * (-len(out) % FRAME_BYTES)


@functools.cache
def _piper_voice(model: Path) -> Any:
    from piper import PiperVoice

    return PiperVoice.load(str(model))


def render_piper(text: str, model: Path) -> bytes:
    """Local neural TTS (piper), upsampled to 24 kHz: no provider key, no load on the target.

    Linear interpolation, not service.audio.resample: 22050 -> 24000 is a 160/147 ratio
    whose FIR takes minutes per line, and upsampling speech needs no anti-alias filter.
    """
    chunks = list(_piper_voice(model).synthesize(text))
    if not chunks:
        return b""
    src = np.frombuffer(b"".join(c.audio_int16_bytes for c in chunks), dtype=np.int16).astype(np.float64)
    n = int(len(src) * RATE / chunks[0].sample_rate)
    out = np.interp(np.arange(n) * chunks[0].sample_rate / RATE, np.arange(len(src)), src)
    return np.clip(out, -32768, 32767).astype(np.int16).tobytes()


def load_line_audio(line: Line, cache: Path, model: Path | None) -> bytes:
    """A caller line as PCM16 24 kHz, rendered once and cached (one cache directory per voice)."""
    path = cache / f"{hashlib.sha256(line.text.encode()).hexdigest()[:16]}.pcm"
    if path.exists():
        return path.read_bytes()
    if model is None:
        raise RuntimeError(f"no cached audio for {line.text!r} and no --piper-model to render it")
    parts = [p.strip() for p in line.text.split(PAUSE_MARK)]
    pcm = compose_line([render_piper(p, model) for p in parts if p])
    cache.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pcm)
    return pcm


# ── classification ───────────────────────────────────────────────────────────

def classify_error(error: dict[str, Any] | None, since_response_create_s: float | None) -> str:
    msg = json.dumps(error or {}).lower()
    if "dropped unplayed" in msg or "parked" in msg:
        return "dropped_audio"
    if "response.create" in msg or (since_response_create_s is not None and since_response_create_s < 2.0):
        return "response_create"
    return "other"


def is_keepalive_update(session: dict[str, Any] | None) -> bool:
    return "keepalive" in str((session or {}).get("instructions", "")).lower()


def mentions_persona(texts: list[str]) -> bool:
    return any(PERSONA.lower() in t.lower() for t in texts)


# What the default persona says when it never got the board config: it greets generically
# and denies having the tools. A clarifying question ("which dates?") is neither.
DEFAULT_PERSONA_TELLS = (
    "how's it going", "don't have access", "do not have access", "can't look up", "cannot look up",
    "can't check", "cannot check", "don't have the ability", "unable to look up", "not able to look up",
    "can't access", "cannot access",
)


def default_persona_seen(texts: list[str]) -> bool:
    return any(tell in t.lower().replace("’", "'") for t in texts for tell in DEFAULT_PERSONA_TELLS)


DONE_TELLS = ("all set", "i've added", "i've booked", "i've moved", "i've cancelled", "i've canceled", "is booked",
              "has been added", "has been moved", "has been cancelled", "has been canceled", "you're booked")


def claims_done(texts: list[str]) -> bool:
    """The agent tells the caller an action is complete."""
    return any(tell in t.lower().replace("’", "'") for t in texts for tell in DONE_TELLS)


# ── one socket ───────────────────────────────────────────────────────────────

@dataclass
class TurnResult:
    index: int
    text: str
    expected_tools: list[str]
    has_pause: bool
    line_start: float = 0.0
    line_end: float = 0.0
    first_audio: float | None = None          # first agent audio arrival at or after line_start
    first_audio_after_end: float | None = None
    premature: bool = False                   # agent audio arrived before the line ended
    cancelled_during_line: int = 0            # agent responses cancelled while the caller still spoke
    tools_called: list[str] = field(default_factory=list)
    tool_ok: bool | None = None               # None when no tool was expected
    replied: bool = False                     # any agent audio arrived after the line ended
    agent_text: list[str] = field(default_factory=list)

    @property
    def ttfa_ms(self) -> float | None:
        if self.first_audio_after_end is None:
            return None
        return round((self.first_audio_after_end - self.line_end) * 1000.0, 1)


class Socket:
    """One OpenAI Realtime GA client socket, with every frame timestamped on one clock."""

    def __init__(self, url: str, api_key: str, t0: float, name: str = "call") -> None:
        self.url, self.api_key, self.t0, self.name = url, api_key, t0, name
        self.ws: websockets.ClientConnection | None = None
        self.events: list[dict[str, Any]] = []   # every inbound frame except audio, with t
        self.sent: list[dict[str, Any]] = []     # every outbound non-audio frame, with t
        self.queue_frames: list[dict[str, Any]] = []
        self.session_id: str | None = None
        self.created = asyncio.Event()
        self.updated = asyncio.Event()
        self.updates: list[dict[str, Any]] = []
        self.errors: list[dict[str, Any]] = []
        self.closed = asyncio.Event()
        self.close_info: dict[str, Any] | None = None
        self.audio_arrivals: list[tuple[float, float]] = []  # (arrival t, seconds of audio)
        self.playout_end = 0.0
        self.last_activity = 0.0
        self.active_responses: set[str] = set()
        self.cancelled_at: list[float] = []
        self.transcripts: list[tuple[float, str]] = []
        self.tool_calls: list[dict[str, Any]] = []
        self._pending_calls: dict[str, list[dict[str, Any]]] = {}
        self._last_response_create: float | None = None
        self._send_audio = True
        self._audio_q: list[tuple[bytes, asyncio.Future[tuple[float, float]] | None]] = []
        self._tasks: list[asyncio.Task[Any]] = []
        self.opened_at: float | None = None

    def now(self) -> float:
        return time.monotonic() - self.t0

    async def open(self) -> None:
        self.ws = await websockets.connect(
            self.url, additional_headers={"Authorization": f"Bearer {self.api_key}"},
            open_timeout=CONNECT_TIMEOUT_S, max_size=None,
        )
        self.opened_at = self.now()
        self._tasks.append(asyncio.create_task(self._recv(), name=f"{self.name}-recv"))

    def start_audio(self) -> None:
        self._tasks.append(asyncio.create_task(self._pace(), name=f"{self.name}-pace"))

    async def send(self, payload: dict[str, Any]) -> None:
        assert self.ws is not None
        self.sent.append({"t": round(self.now(), 3), "type": payload.get("type")})
        if payload.get("type") == "response.create":
            self._last_response_create = self.now()
        await self.ws.send(json.dumps(payload))

    async def close(self) -> None:
        for task in self._tasks:
            if task.get_name().endswith("pace"):
                task.cancel()
        if self.ws is not None:
            await self.ws.close()
        await asyncio.sleep(0.2)
        for task in self._tasks:
            task.cancel()

    # caller audio: one 20 ms frame per tick, silence when no line is queued
    async def _pace(self) -> None:
        assert self.ws is not None
        start = time.monotonic()
        tick = 0
        quiet = b"\x00" * FRAME_BYTES
        current: list[bytes] = []
        fut: asyncio.Future[tuple[float, float]] | None = None
        line_start = 0.0
        while True:
            deadline = start + tick * FRAME_MS / 1000.0
            delay = deadline - time.monotonic()
            if delay > 0:
                await asyncio.sleep(delay)
            tick += 1
            if not current and self._audio_q:
                pcm, fut = self._audio_q.pop(0)
                current = list(iter_chunks(pcm, RATE, FRAME_MS))[::-1]
                line_start = self.now()
            frame = current.pop() if current else quiet
            if self._send_audio:
                try:
                    await self.ws.send(json.dumps({"type": "input_audio_buffer.append", "audio": base64.b64encode(frame).decode()}))
                except websockets.ConnectionClosed:
                    return
            if fut is not None and not current:
                fut.set_result((line_start, self.now() + FRAME_MS / 1000.0))
                fut = None

    async def say(self, pcm: bytes) -> tuple[float, float]:
        fut: asyncio.Future[tuple[float, float]] = asyncio.get_running_loop().create_future()
        self._audio_q.append((pcm, fut))
        return await fut

    def pause_audio(self, paused: bool) -> None:
        self._send_audio = not paused

    async def _recv(self) -> None:
        assert self.ws is not None
        try:
            async for raw in self.ws:
                await self._handle(json.loads(raw))
        except websockets.ConnectionClosed:
            pass
        finally:
            self.close_info = {"t": round(self.now(), 3), "code": self.ws.close_code, "reason": self.ws.close_reason}
            self.closed.set()

    async def _handle(self, m: dict[str, Any]) -> None:
        t = self.now()
        kind = m.get("type", "")
        self.last_activity = t
        if kind in ("response.output_audio.delta", "response.audio.delta"):
            dur = len(base64.b64decode(m.get("delta", ""))) / 2 / RATE
            self.audio_arrivals.append((t, dur))
            self.playout_end = max(self.playout_end, t) + dur
            return
        self.events.append({"t": round(t, 3), **_strip(m)})
        if kind == "session.queued":
            self.queue_frames.append({"t": round(t, 3), **{k: m.get(k) for k in ("position", "depth", "waited_ms", "eta_ms")}})
        elif kind == "session.created":
            self.session_id = (m.get("session") or {}).get("id")
            self.created.set()
        elif kind == "session.updated":
            self.updates.append({"t": round(t, 3), "instructions": (m.get("session") or {}).get("instructions"),
                                 "n_tools": len((m.get("session") or {}).get("tools") or []),
                                 "turn_detection": ((m.get("session") or {}).get("audio") or {}).get("input", {}).get("turn_detection")})
            self.updated.set()
        elif kind == "response.created":
            self.active_responses.add((m.get("response") or {}).get("id", ""))
        elif kind == "response.done":
            resp = m.get("response") or {}
            self.active_responses.discard(resp.get("id", ""))
            if resp.get("status") == "cancelled":
                self.cancelled_at.append(t)
            calls = self._pending_calls.pop(resp.get("id", ""), [])
            for item in resp.get("output") or []:
                if item.get("type") == "function_call" and not any(c["call_id"] == item.get("call_id") for c in calls):
                    calls.append(self._record_call(item.get("name", ""), item.get("call_id", ""), item.get("arguments"), t))
            if calls and resp.get("status") != "cancelled":
                await self._answer(calls)
        elif kind == "response.function_call_arguments.done":
            call = self._record_call(m.get("name", ""), m.get("call_id", ""), m.get("arguments"), t)
            self._pending_calls.setdefault(m.get("response_id", ""), []).append(call)
        elif kind in ("response.output_audio_transcript.done", "response.audio_transcript.done", "response.output_text.done"):
            self.transcripts.append((t, m.get("transcript") or m.get("text") or ""))
        elif kind == "error":
            since = None if self._last_response_create is None else t - self._last_response_create
            self.errors.append({"t": round(t, 3), "class": classify_error(m.get("error"), since), "error": m.get("error")})

    def _record_call(self, name: str, call_id: str, arguments: Any, t: float) -> dict[str, Any]:
        for c in self.tool_calls:
            if c["call_id"] == call_id and call_id:
                return c
        try:
            args = json.loads(arguments) if isinstance(arguments, str) else (arguments or {})
        except json.JSONDecodeError:
            args = {"_unparsed": arguments}
        call = {"t": round(t, 3), "name": name, "call_id": call_id, "arguments": args, "answered": False}
        self.tool_calls.append(call)
        return call

    async def _answer(self, calls: list[dict[str, Any]]) -> None:
        for call in calls:
            if call["answered"]:
                continue
            call["answered"] = True
            await self.send({"type": "conversation.item.create", "item": {
                "type": "function_call_output", "call_id": call["call_id"],
                "output": json.dumps(tool_result(call["name"], call["arguments"]))}})
        await self.send({"type": "response.create"})

    def agent_busy(self) -> bool:
        t = self.now()
        unanswered = any(not c["answered"] for c in self.tool_calls)
        return bool(self.active_responses) or unanswered or t < self.playout_end or t - self.last_activity < QUIET_S

    async def wait_quiet(self, timeout: float) -> bool:
        end = self.now() + timeout
        quiet_since: float | None = None
        while self.now() < end and not self.closed.is_set():
            if self.agent_busy():
                quiet_since = None
            elif quiet_since is None:
                quiet_since = self.now()
            elif self.now() - quiet_since >= 0.2:
                return True
            await asyncio.sleep(0.05)
        return False


def _strip(m: dict[str, Any]) -> dict[str, Any]:
    """The event as logged: tool lists and long instructions shortened, audio never kept."""
    out = dict(m)
    if isinstance(out.get("session"), dict):
        s = dict(out["session"])
        if isinstance(s.get("tools"), list):
            s["tools"] = [t.get("name") for t in s["tools"] if isinstance(t, dict)]
        if isinstance(s.get("instructions"), str) and len(s["instructions"]) > 120:
            s["instructions"] = s["instructions"][:120] + "…"
        out["session"] = s
    out.pop("delta", None) if out.get("type", "").endswith("audio.delta") else None
    return out


def score_turn(turn: TurnResult, sock: Socket, window_end: float) -> None:
    """Fill the turn's measurements from what the socket saw between line_start and window_end."""
    arrivals = [t for t, _ in sock.audio_arrivals if turn.line_start <= t < window_end]
    turn.first_audio = arrivals[0] if arrivals else None
    after = [t for t in arrivals if t >= turn.line_end]
    turn.first_audio_after_end = after[0] if after else None
    turn.premature = any(t < turn.line_end for t in arrivals)
    turn.replied = bool(after)
    turn.cancelled_during_line = sum(1 for t in sock.cancelled_at if turn.line_start <= t < turn.line_end + 0.5)
    turn.tools_called = [c["name"] for c in sock.tool_calls if turn.line_start <= c["t"] < window_end]
    if turn.expected_tools:
        turn.tool_ok = bool(set(turn.tools_called) & set(turn.expected_tools)) and turn.replied
    turn.agent_text = [txt for t, txt in sock.transcripts if turn.line_start <= t < window_end]


# ── scenarios ────────────────────────────────────────────────────────────────

async def _until_created(sock: Socket, timeout: float) -> bool:
    try:
        await asyncio.wait_for(sock.created.wait(), timeout)
        return True
    except asyncio.TimeoutError:
        return False


def socket_summary(sock: Socket) -> dict[str, Any]:
    return {
        "session_id": sock.session_id,
        "opened_at": sock.opened_at,
        "queue_frames": sock.queue_frames,
        "queue_wait_s": round(sock.events[next((i for i, e in enumerate(sock.events) if e.get("type") == "session.created"), 0)]["t"] - (sock.opened_at or 0), 3) if sock.created.is_set() else None,
        "updates": sock.updates,
        "keepalive_updates": sum(1 for u in sock.updates if is_keepalive_update(u)),
        "errors": sock.errors,
        "close": sock.close_info,
        "event_counts": _counts(sock.events),
    }


def _counts(events: list[dict[str, Any]]) -> dict[str, int]:
    out: dict[str, int] = {}
    for e in events:
        out[e.get("type", "?")] = out.get(e.get("type", "?"), 0) + 1
    return out


async def run_call(url: str, api_key: str, audio: dict[str, bytes], script: tuple[Line, ...] = SCRIPT,
                   queue_timeout_s: float = 600.0) -> dict[str, Any]:
    """One 25-turn board call. The update goes after session.created, as in Speko's re-measure."""
    t0 = time.monotonic()
    sock = Socket(url, api_key, t0)
    result: dict[str, Any] = {"kind": "call", "url": url, "started_utc": _utc(), "turns": []}
    await sock.open()
    if not await _until_created(sock, queue_timeout_s):
        await sock.close()
        result.update(outcome="never_started", socket=socket_summary(sock))
        return result
    await sock.send(session_update())
    try:
        await asyncio.wait_for(sock.updated.wait(), CONNECT_TIMEOUT_S)
    except asyncio.TimeoutError:
        result["no_session_updated"] = True
    sock.start_audio()
    await asyncio.sleep(1.0)
    turns: list[TurnResult] = []
    completed = True
    for i, line in enumerate(script):
        if sock.closed.is_set():
            completed = False
            break
        await sock.wait_quiet(TURN_TIMEOUT_S)
        await asyncio.sleep(GAP_MS / 1000.0)
        turn = TurnResult(i, line.text, sorted(line.tools), line.has_pause)
        say = asyncio.ensure_future(sock.say(audio[line.text]))
        closed = asyncio.ensure_future(sock.closed.wait())
        await asyncio.wait({say, closed}, return_when=asyncio.FIRST_COMPLETED)
        closed.cancel()
        if not say.done():
            say.cancel()
            completed = False
            break
        turn.line_start, turn.line_end = say.result()
        # the agent must start within the turn timeout, then we wait for its audio to stop
        end = sock.now() + TURN_TIMEOUT_S
        while sock.now() < end and not sock.closed.is_set():
            if any(t >= turn.line_end for t, _ in sock.audio_arrivals) and not sock.agent_busy():
                break
            await asyncio.sleep(0.05)
        await sock.wait_quiet(TURN_TIMEOUT_S)
        score_turn(turn, sock, sock.now())
        turns.append(turn)
    duration = sock.now()
    server_closed = sock.closed.is_set()  # the socket closed under us, before our own close
    await sock.close()
    result.update(
        outcome="completed" if completed and len(turns) == len(script) else "cut_short",
        duration_s=round(duration, 1),
        turns=[{**asdict(t), "ttfa_ms": t.ttfa_ms} for t in turns],
        tool_calls=sock.tool_calls,
        transcripts=[{"t": round(t, 3), "text": x} for t, x in sock.transcripts],
        persona_seen=mentions_persona([x for _, x in sock.transcripts]),
        default_persona_seen=default_persona_seen([x for _, x in sock.transcripts]),
        socket=socket_summary(sock),
        events=sock.events,
        sent=sock.sent,
        unexpected_close=server_closed,
    )
    return result


async def run_weather_probe(sock: Socket, audio: bytes) -> dict[str, Any]:
    """Speak the weather line on a configured socket; did get_weather happen, in persona?"""
    sock.start_audio()
    await asyncio.sleep(1.0)
    start, end = await sock.say(audio)
    deadline = sock.now() + TURN_TIMEOUT_S
    while sock.now() < deadline and not sock.closed.is_set():
        if any(t >= end for t, _ in sock.audio_arrivals) and not sock.agent_busy():
            break
        await asyncio.sleep(0.05)
    await sock.wait_quiet(TURN_TIMEOUT_S)
    turn = TurnResult(0, WEATHER_LINE.text, ["get_weather"], False)
    turn.line_start, turn.line_end = start, end
    score_turn(turn, sock, sock.now())
    texts = turn.agent_text
    return {
        "tools_called": turn.tools_called,
        "get_weather": "get_weather" in turn.tools_called,
        "replied": turn.replied,
        "agent_text": texts,
        "default_persona_seen": default_persona_seen(texts),
        "ttfa_ms": turn.ttfa_ms,
        "config_applied": "get_weather" in turn.tools_called and not default_persona_seen(texts),
        "config_lost": not turn.tools_called and default_persona_seen(texts),
    }


async def run_config_repro(url: str, api_key: str, weather_pcm: bytes, variant: str,
                           queue_timeout_s: float = 300.0) -> dict[str, Any]:
    """Speko's issue-1 repro.

    ``unqueued``: one socket; update after session.created.
    ``queued_at_open``: socket A live for 4 s, socket B opens (session.queued), B sends the
    update while queued, A closes, B starts. ``queued_after_created``: same, but B sends the
    update only after its session.created.
    """
    t0 = time.monotonic()
    out: dict[str, Any] = {"kind": "config", "variant": variant, "url": url, "started_utc": _utc()}
    if variant == "unqueued":
        b = Socket(url, api_key, t0, "B")
        await b.open()
        if not await _until_created(b, queue_timeout_s):
            await b.close()
            out.update(outcome="never_started", B=socket_summary(b))
            return out
        out["B_was_queued"] = bool(b.queue_frames)
        await b.send(session_update())
    else:
        a = Socket(url, api_key, t0, "A")
        await a.open()
        if not await _until_created(a, queue_timeout_s):
            await a.close()
            out.update(outcome="never_started", A=socket_summary(a))
            return out
        await asyncio.sleep(4.0)
        b = Socket(url, api_key, t0, "B")
        await b.open()
        for _ in range(100):
            if b.queue_frames or b.created.is_set():
                break
            await asyncio.sleep(0.05)
        out["B_was_queued"] = bool(b.queue_frames) and not b.created.is_set()
        if variant == "queued_at_open":
            await b.send(session_update())
        await a.close()
        out["A"] = socket_summary(a)
        if not await _until_created(b, queue_timeout_s):
            await b.close()
            out.update(outcome="never_started", B=socket_summary(b))
            return out
        if variant == "queued_after_created":
            await b.send(session_update())
    try:
        await asyncio.wait_for(_updated_after_created(b), CONNECT_TIMEOUT_S)
    except asyncio.TimeoutError:
        out["no_session_updated_after_created"] = True
    out.update(await run_weather_probe(b, weather_pcm))
    await b.close()
    out.update(outcome="completed", B=socket_summary(b), B_events=b.events)
    return out


async def _updated_after_created(sock: Socket) -> None:
    created_t = next(e["t"] for e in sock.events if e.get("type") == "session.created")
    while not any(u["t"] >= created_t for u in sock.updates):
        await asyncio.sleep(0.05)


async def run_idle(url: str, api_key: str, weather_pcm: bytes, idle_s: float = 25.0,
                   queue_timeout_s: float = 300.0) -> dict[str, Any]:
    """Issue 6: configure, send no audio for idle_s, then check the next session.updated and the config."""
    t0 = time.monotonic()
    sock = Socket(url, api_key, t0, "idle")
    out: dict[str, Any] = {"kind": "idle", "url": url, "idle_s": idle_s, "started_utc": _utc()}
    await sock.open()
    if not await _until_created(sock, queue_timeout_s):
        await sock.close()
        out.update(outcome="never_started", socket=socket_summary(sock))
        return out
    await sock.send(session_update())
    try:
        await asyncio.wait_for(sock.updated.wait(), CONNECT_TIMEOUT_S)
    except asyncio.TimeoutError:
        out["no_session_updated"] = True
    await asyncio.sleep(idle_s)
    out["updates_during_idle"] = [u for u in sock.updates[1:]]
    out["keepalive_during_idle"] = sum(1 for u in sock.updates if is_keepalive_update(u))
    out.update(await run_weather_probe(sock, weather_pcm))
    await sock.close()
    out.update(outcome="completed", socket=socket_summary(sock))
    return out


def _utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


# ── aggregate ────────────────────────────────────────────────────────────────

def _pct(n: int, d: int) -> float | None:
    return None if d == 0 else round(100.0 * n / d, 1)


def aggregate(results: list[dict[str, Any]]) -> dict[str, Any]:
    calls = [r for r in results if r.get("kind") == "call"]
    configs = [r for r in results if r.get("kind") == "config"]
    idles = [r for r in results if r.get("kind") == "idle"]
    turns = [t for c in calls for t in c.get("turns", [])]
    pause_turns = [t for t in turns if t["has_pause"]]
    tool_turns = [t for t in turns if t["expected_tools"]]
    ttfa = sorted(t["ttfa_ms"] for t in turns if t.get("ttfa_ms") is not None)
    errors = [e for r in results for s in _sockets(r) for e in s.get("errors", [])]
    queue = [q for r in results for s in _sockets(r) for q in s.get("queue_frames", [])]

    def lost(r: dict[str, Any]) -> bool:
        return not r.get("tools_called") and default_persona_seen(r.get("agent_text") or [])

    def cfg(variant: str) -> dict[str, Any]:
        rows = [r for r in configs if r.get("variant") == variant and r.get("outcome") == "completed"]
        return {"n": len(rows), "applied": sum(1 for r in rows if r.get("config_applied")),
                "lost": sum(1 for r in rows if lost(r)),
                "queued": sum(1 for r in rows if r.get("B_was_queued"))}

    return {
        "calls": len(calls),
        "calls_completed": sum(1 for c in calls if c.get("outcome") == "completed"),
        "turns": len(turns),
        "premature_start_pct": _pct(sum(1 for t in turns if t["premature"]), len(turns)),
        "premature_start_pct_pause_lines": _pct(sum(1 for t in pause_turns if t["premature"]), len(pause_turns)),
        "premature_start_pct_plain_lines": _pct(sum(1 for t in turns if t["premature"] and not t["has_pause"]),
                                                len(turns) - len(pause_turns)),
        "no_reply_turns": sum(1 for t in turns if not t["replied"]),
        "tool_success_pct": _pct(sum(1 for t in tool_turns if t["tool_ok"]), len(tool_turns)),
        "tool_turns": len(tool_turns),
        # the agent says the action is done ("All set") on a turn that needed a tool it never called
        "tool_turns_claimed_without_call": sum(1 for t in tool_turns if not t["tools_called"] and claims_done(t.get("agent_text", []))),
        # the instructions say Thursday, October 15, 2026: does the agent live on that date?
        "calls_date_honored": sum(1 for c in calls if _date_answer(c) is True),
        "calls_date_wrong": sum(1 for c in calls if _date_answer(c) is False),
        "tool_date_args_board_date": sum(1 for d in _tool_dates(results) if d.startswith("2026-10")),
        "tool_date_args_other": sum(1 for d in _tool_dates(results) if not d.startswith("2026-10")),
        "calls_config_applied": sum(1 for c in calls if c.get("persona_seen") and any(t["tools_called"] for t in c.get("turns", []))),
        "calls_default_persona": sum(1 for c in calls if c.get("default_persona_seen")),
        "config_unqueued": cfg("unqueued"),
        "config_queued_at_open": cfg("queued_at_open"),
        "config_queued_after_created": cfg("queued_after_created"),
        "dropped_audio_errors": sum(1 for e in errors if e["class"] == "dropped_audio"),
        "response_create_errors": sum(1 for e in errors if e["class"] == "response_create"),
        "other_errors": sum(1 for e in errors if e["class"] == "other"),
        # a call the server closed before its script ended (also catches runs saved before unexpected_close was fixed)
        "unexpected_closes": sum(1 for c in calls if c.get("unexpected_close")
                                 or (c.get("outcome") == "cut_short" and (c.get("socket") or {}).get("close"))),
        "close_codes": sorted({(c.get("socket") or {}).get("close", {}).get("code") for c in calls
                               if c.get("outcome") == "cut_short" and (c.get("socket") or {}).get("close")}),
        "keepalive_updates": sum(s.get("keepalive_updates", 0) for r in results for s in _sockets(r)),
        "idle_runs": len(idles),
        "idle_config_applied": sum(1 for r in idles if r.get("config_applied")),
        "ttfa_ms_p50": ttfa[len(ttfa) // 2] if ttfa else None,
        "ttfa_ms_p90": ttfa[int(len(ttfa) * 0.9)] if ttfa else None,
        "queue_frames": len(queue),
        "queue_max_waited_ms": max((q.get("waited_ms") or 0 for q in queue), default=None),
        "queue_eta_nonnull": sum(1 for q in queue if q.get("eta_ms") is not None),
    }


def _sockets(result: dict[str, Any]) -> list[dict[str, Any]]:
    return [result[k] for k in ("socket", "A", "B") if isinstance(result.get(k), dict)]


def _date_answer(call: dict[str, Any]) -> bool | None:
    """True if the reply to the date question names October 15, False if it names another date."""
    for turn in call.get("turns", []):
        if turn.get("text") == DATE_QUESTION and turn.get("agent_text"):
            said = " ".join(turn["agent_text"]).lower()
            return "october" in said and "15" in said or "fifteenth" in said
    return None


def _tool_dates(results: list[dict[str, Any]]) -> list[str]:
    """Every date-like tool argument the agent sent, from calls and from the repro sockets."""
    args: list[dict[str, Any]] = [c.get("arguments") or {} for r in results for c in r.get("tool_calls", [])]
    for r in results:
        for e in r.get("B_events", []):
            if e.get("type") == "response.function_call_arguments.done":
                try:
                    args.append(json.loads(e.get("arguments") or "{}"))
                except json.JSONDecodeError:
                    pass
    return [str(v) for a in args if isinstance(a, dict) for k, v in a.items() if "date" in k and v]
