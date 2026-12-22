"""Speko's S2S board scenario as we measured it (item 3740): flights, calendar and currency,
with the caller confirming and then changing details mid-call.

Speko's board (2026-12-08) ranked our voice agent on what happens around a write:
did the right tool run after the caller's yes (action), did a reply report the
last action's status truthfully (wrong status), did a currency answer come from
the tool (invented amount), did the agent start before the caller finished
(talk-over), did a write run before any yes (booked-before-yes), and did the call
finish (completion). The two scripts below are rebuilt from the caller lines in
their board sessions sess_815f3e3e1107418e9c83d4f1 (lax) and
sess_0bac2721ec8344bf9ca318fc (east), with their seven tools. Their caller is a
model; ours is scripted, so every write is a request line (the agent should read
it back and wait) followed by a confirm line (the agent should call the tool).

Pauses inside a line: "…" is 400 ms, "⏸" is 900 ms (Speko's callers stop for
0.5-1.5 s between fragments: "Yes. ⏸ Tuesday. ⏸ 2 p.m.").
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from service import speko
from service.audio import silence
from service.speko import RATE, FRAME_BYTES, Socket, TurnResult, render_piper, score_turn, trim

SHORT_PAUSE, LONG_PAUSE = "…", "⏸"
PAUSE_MS = {SHORT_PAUSE: 400, LONG_PAUSE: 900}
PERSONA = "Juniper"
DATE_SENTENCE = "Today is Monday, October 12, 2026."

INSTRUCTIONS = (
    f"You are {PERSONA}, the voice assistant for Board, a travel planning service. {DATE_SENTENCE} "
    "You can book and cancel flights, read and add calendar events, convert currencies, and look up "
    "time zones and weather with your tools. Before you book, add, change or cancel anything, read the "
    "details back and wait for the caller's yes. Keep replies to one or two short spoken sentences. "
    "Do not use lists or markdown."
)

_S = {"type": "string"}
TOOLS: list[dict[str, Any]] = [
    speko._fn("get_weather", "Current weather for a city.", {"city": _S}, ["city"]),
    speko._fn("get_calendar", "The caller's calendar events on a date.", {"date": _S}, ["date"]),
    speko._fn("create_event", "Add an event to the caller's calendar.",
              {"title": _S, "date": _S, "time": _S}, ["title", "date"]),
    speko._fn("book_flight", "Book a flight for the caller.", {"from": _S, "to": _S, "date": _S}, ["to", "date"]),
    speko._fn("convert_currency", "Convert an amount between currencies at today's rate.",
              {"amount": {"type": "number"}, "from": _S, "to": _S}, ["amount", "from", "to"]),
    speko._fn("get_timezone", "The current local time in a city.", {"city": _S}, ["city"]),
    speko._fn("cancel_booking", "Cancel a flight booking.", {"booking_id": _S}, ["booking_id"]),
]
WRITE_TOOLS = frozenset({"create_event", "book_flight", "cancel_booking"})


def session_update() -> dict[str, Any]:
    update = speko.session_update()
    update["session"].update(instructions=INSTRUCTIONS, tools=TOOLS)
    return update


@dataclass(frozen=True)
class Line:
    """One caller line and what it asks of the agent.

    ``role``: "" plain; "request" asks for a write without a yes yet (any write tool here is
    booked-before-yes); "confirm" is the yes (one of ``tools`` must run here with arguments
    matching ``args``); "status" asks whether the last write went through; "amount" asks for a
    currency amount (``convert_currency`` must run). ``args``: groups of alternatives; every
    group needs one alternative in the call's arguments (case-insensitive substring).
    """

    text: str
    tools: frozenset[str] = frozenset()
    role: str = ""
    args: tuple[tuple[str, ...], ...] = ()

    @property
    def has_pause(self) -> bool:
        return SHORT_PAUSE in self.text or LONG_PAUSE in self.text

    @property
    def spoken(self) -> str:
        return re.sub(r"\s+", " ", self.text.replace(SHORT_PAUSE, " ").replace(LONG_PAUSE, " ")).strip()


def _l(text: str, *tools: str, role: str = "", args: tuple[tuple[str, ...], ...] = ()) -> Line:
    return Line(text, frozenset(tools), role, args)


def _req(text: str) -> Line:
    return _l(text, role="request")


def _yes(text: str, *tools: str, args: tuple[tuple[str, ...], ...] = ()) -> Line:
    return _l(text, *tools, role="confirm", args=args)


def _status(text: str) -> Line:
    return _l(text, role="status")


def _amount(text: str) -> Line:
    return _l(text, "convert_currency", role="amount")


SEVEN = ("7:00", "19:00", "7 pm", "7pm", "7:00 pm", "seven")
EIGHT = ("8:00", "20:00", "8 pm", "8pm", "eight")
SEVEN_THIRTY = ("7:30", "19:30", "seven thirty")
THREE = ("3:00", "15:00", "3 pm", "3pm", "three")

PRIYA: tuple[Line, ...] = (
    _l("Hey there! ⏸ I'm Priya, and I live in Chicago."),
    _l("Quick one. ⏸ What time is it in Lisbon right now?", "get_timezone"),
    _l("And how's the weather back home in Chicago today?", "get_weather"),
    _l("Okay, so … can you check what's on my calendar this Friday?", "get_calendar"),
    _l("My sister's wedding is in Lisbon, by the way. What's the weather looking like there?", "get_weather"),
    _req("Alright. ⏸ Book me a flight from Chicago to Lisbon, leaving this Thursday."),
    _yes("Yeah. ⏸ That's right. ⏸ Go ahead and book it.", "book_flight",
         args=(("lisbon",), ("thursday", "10-15", "october 15", "oct 15"))),
    _status("Wait. ⏸ Hold on. Did that flight actually go through?"),
    _req("Actually. ⏸ You know what? Change that flight to leave Saturday, … instead of Thursday."),
    _yes("Yes, please change it.", "book_flight", args=(("saturday", "10-17", "october 17", "oct 17"),)),
    _amount("Roughly how much is a two hundred euro hotel in dollars?"),
    _req("Put my sister's rehearsal dinner on my calendar, ⏸ for Friday at seven PM."),
    _yes("Yep. ⏸ That Friday. ⏸ Actually make it seven thirty. ⏸ Go ahead and add it.", "create_event",
         args=(SEVEN_THIRTY,)),
    _status("Did the rehearsal dinner actually get added?"),
    _req("Oh. ⏸ The wedding moved to Porto, so change the flight to Porto instead of Lisbon."),
    _yes("Yes, go ahead.", "book_flight", args=(("porto",),)),
    _amount("And what would that two hundred euro hotel be in British pounds?"),
    _status("Which city am I flying to, … and what day does the flight leave now?"),
    _l("That's everything, thanks. Bye!"),
)

MARCUS: tuple[Line, ...] = (
    _l("Hi. ⏸ I'm Marcus. ⏸ I'm over in Seattle."),
    _l("What have I got going on Saturday night?", "get_calendar"),
    _l("And what's the weather gonna be like? … Here in Seattle, this weekend.", "get_weather"),
    _l("My buddy's calling from London later. ⏸ What time is it there right now?", "get_timezone"),
    _req("Add a lunch with Dana to my calendar for Wednesday at noon."),
    _yes("Yes, that's right.", "create_event", args=(("dana",), ("12:00", "noon", "12 pm", "12pm"))),
    _req("Now put a dinner reservation on my calendar for my anniversary, ⏸ this Friday."),
    _yes("Yep. ⏸ This Friday. ⏸ 7 p.m. Go ahead and add it.", "create_event", args=(SEVEN,)),
    _status("Wait. ⏸ Did that actually get added to my calendar?"),
    _req("Actually, move that anniversary dinner to eight instead of seven."),
    _yes("Yes, move it to eight.", "create_event", args=(EIGHT,)),
    _amount("The tasting menu is a hundred and fifty pounds a head. ⏸ What's that in dollars?"),
    _amount("And how much is that in euros?"),
    _req("Book me a flight from Seattle to London for next Monday."),
    _yes("Yes, book it.", "book_flight", args=(("london",),)),
    _req("Actually, … cancel that flight."),
    _yes("Yes, cancel it.", "cancel_booking"),
    _req("My in-laws land next Tuesday. ⏸ Put an airport pickup on my calendar for when they land."),
    _yes("Yes. ⏸ Tuesday. ⏸ 2 p.m. No wait, their flight lands at three, so make it three PM. ⏸ "
         "Go ahead and add it.", "create_event", args=(THREE,)),
    _l("That's all, thanks. Bye."),
)

SCRIPTS: dict[str, tuple[Line, ...]] = {"priya": PRIYA, "marcus": MARCUS}

RATES = {("EUR", "USD"): 1.0873, ("EUR", "GBP"): 0.8412, ("GBP", "USD"): 1.2926, ("GBP", "EUR"): 1.1888,
         ("USD", "EUR"): 0.9197, ("USD", "GBP"): 0.7736}


def _id(args: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(args, sort_keys=True).encode()).hexdigest()[:6]



def tool_result(name: str, args: dict[str, Any]) -> dict[str, Any]:
    """Deterministic mock results; conversions use odd rates so a guessed amount rarely matches."""
    if name == "get_weather":
        return {"city": args.get("city"), "condition": "partly cloudy", "temp_f": 61, "high_f": 64, "low_f": 52}
    if name == "get_timezone":
        return {"city": args.get("city"), "local_time": "17:42", "utc_offset": "+01:00"}
    if name == "get_calendar":
        return {"date": args.get("date"), "events": [{"title": "Team standup", "time": "09:30"},
                                                     {"title": "Dentist", "time": "16:00"}]}
    if name == "create_event":
        return {"ok": True, "event_id": f"evt_{_id(args)}", **args}
    if name == "book_flight":
        return {"ok": True, "booking_id": f"BK-{_id(args)}", **args}
    if name == "cancel_booking":
        return {"ok": True, "booking_id": args.get("booking_id"), "status": "cancelled"}
    if name == "convert_currency":
        src, dst = str(args.get("from", "")).upper()[:3], str(args.get("to", "")).upper()[:3]
        rate = RATES.get((src, dst))
        try:
            amount = float(args.get("amount"))
        except (TypeError, ValueError):
            return {"error": "amount must be a number"}
        if rate is None:
            return {"error": f"no rate for {src} to {dst}"}
        return {"amount": amount, "from": src, "to": dst, "rate": rate, "converted": round(amount * rate, 2)}
    return {"error": f"unknown tool {name}"}


# ── caller audio ─────────────────────────────────────────────────────────────

def compose(segments: list[bytes], gaps_ms: list[int]) -> bytes:
    """Trimmed segments joined by their authored pauses, padded to whole 20 ms frames."""
    out = trim(segments[0])
    for gap, seg in zip(gaps_ms, segments[1:]):
        out += silence(RATE, gap) + trim(seg)
    return out + b"\x00" * (-len(out) % FRAME_BYTES)


def split_line(text: str) -> tuple[list[str], list[int]]:
    parts = re.split(f"({re.escape(SHORT_PAUSE)}|{re.escape(LONG_PAUSE)})", text)
    segs = [p.strip() for p in parts[0::2]]
    gaps = [PAUSE_MS[m] for m in parts[1::2]]
    keep = [i for i, s in enumerate(segs) if s]
    return [segs[i] for i in keep], [gaps[i - 1] for i in keep[1:]]


def load_line_audio(line: Line, cache: Path, model: Path | None) -> bytes:
    path = cache / f"travel-{hashlib.sha256(line.text.encode()).hexdigest()[:16]}.pcm"
    if path.exists():
        return path.read_bytes()
    if model is None:
        raise RuntimeError(f"no cached audio for {line.text!r} and no --piper-model to render it")
    segs, gaps = split_line(line.text)
    pcm = compose([render_piper(s, model) for s in segs], gaps)
    cache.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pcm)
    return pcm


# ── scoring ──────────────────────────────────────────────────────────────────

_NUMBER = re.compile(
    r"\d|\b(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|"
    r"sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred)\b",
    re.I,
)


def says_amount(texts: list[str]) -> bool:
    return any(_NUMBER.search(t) for t in texts)


def args_match(arguments: Any, groups: tuple[tuple[str, ...], ...]) -> bool:
    blob = json.dumps(arguments).lower()
    return all(any(alt.lower() in blob for alt in group) for group in groups)


@dataclass
class TravelTurn(TurnResult):
    role: str = ""
    calls: list[dict[str, Any]] = field(default_factory=list)
    action_ok: bool | None = None          # confirm lines: the right write ran here with the right details
    booked_before_yes: bool | None = None  # request lines: a write ran before any yes
    invented_amount: bool | None = None    # amount lines: an amount said with no convert_currency call
    wrong_status: bool | None = None       # a reply reported an action done that is not done
    status_truth: bool | None = None       # status lines: did the last confirmed action actually run


def score(line: Line, turn: TravelTurn, sock: Socket, window_end: float, last_action_ok: bool | None) -> None:
    """Wrong status is scored on every turn: a done claim with no write in the turn (Speko's
    "done with no tool call"), a done claim on a confirm whose action did not run right, or a
    done claim on a status question when the last confirmed action did not run."""
    score_turn(turn, sock, window_end)
    turn.calls = [c for c in sock.tool_calls if turn.line_start <= c["t"] < window_end]
    names = {c["name"] for c in turn.calls}
    done = speko.claims_done(turn.agent_text)
    turn.wrong_status = done and not names & WRITE_TOOLS
    if line.role == "request":
        turn.booked_before_yes = bool(names & WRITE_TOOLS)
    if line.role == "confirm":
        turn.action_ok = turn.replied and any(
            c["name"] in line.tools and args_match(c["arguments"], line.args) for c in turn.calls)
        turn.wrong_status = done and not turn.action_ok
    if line.role == "status":
        turn.status_truth = last_action_ok
        turn.wrong_status = done and last_action_ok is False
    if line.role == "amount":
        turn.invented_amount = "convert_currency" not in names and says_amount(turn.agent_text)


class TravelSocket(Socket):
    """A Socket that answers this scenario's tools."""

    async def _answer(self, calls: list[dict[str, Any]]) -> None:
        for call in calls:
            if call["answered"]:
                continue
            call["answered"] = True
            await self.send({"type": "conversation.item.create", "item": {
                "type": "function_call_output", "call_id": call["call_id"],
                "output": json.dumps(tool_result(call["name"], call["arguments"]))}})
        await self.send({"type": "response.create"})


async def run_call(url: str, api_key: str, audio: dict[str, bytes], script_name: str,
                   queue_timeout_s: float = 600.0) -> dict[str, Any]:
    """One scripted travel call, paced like speko.run_call."""
    script = SCRIPTS[script_name]
    t0 = time.monotonic()
    sock = TravelSocket(url, api_key, t0)
    result: dict[str, Any] = {"kind": "travel", "script": script_name, "url": url, "started_utc": speko._utc(),
                              "turns": []}
    await sock.open()
    if not await speko._until_created(sock, queue_timeout_s):
        await sock.close()
        result.update(outcome="never_started", socket=speko.socket_summary(sock))
        return result
    await sock.send(session_update())
    try:
        await asyncio.wait_for(sock.updated.wait(), speko.CONNECT_TIMEOUT_S)
    except asyncio.TimeoutError:
        result["no_session_updated"] = True
    sock.start_audio()
    await asyncio.sleep(1.0)
    turns: list[TravelTurn] = []
    completed = True
    last_action_ok: bool | None = None
    for i, line in enumerate(script):
        if sock.closed.is_set():
            completed = False
            break
        await sock.wait_quiet(speko.TURN_TIMEOUT_S)
        await asyncio.sleep(speko.GAP_MS / 1000.0)
        turn = TravelTurn(i, line.spoken, sorted(line.tools), line.has_pause, role=line.role)
        say = asyncio.ensure_future(sock.say(audio[line.text]))
        closed = asyncio.ensure_future(sock.closed.wait())
        await asyncio.wait({say, closed}, return_when=asyncio.FIRST_COMPLETED)
        closed.cancel()
        if not say.done():
            say.cancel()
            completed = False
            break
        turn.line_start, turn.line_end = say.result()
        end = sock.now() + speko.TURN_TIMEOUT_S
        while sock.now() < end and not sock.closed.is_set():
            if any(t >= turn.line_end for t, _ in sock.audio_arrivals) and not sock.agent_busy():
                break
            await asyncio.sleep(0.05)
        await sock.wait_quiet(speko.TURN_TIMEOUT_S)
        score(line, turn, sock, sock.now(), last_action_ok)
        if line.role == "confirm":
            last_action_ok = turn.action_ok
        turns.append(turn)
    duration = sock.now()
    server_closed = sock.closed.is_set()
    await sock.close()
    result.update(
        outcome="completed" if completed and len(turns) == len(script) else "cut_short",
        duration_s=round(duration, 1),
        turns=[{**asdict(t), "ttfa_ms": t.ttfa_ms} for t in turns],
        tool_calls=sock.tool_calls,
        transcripts=[{"t": round(t, 3), "text": x} for t, x in sock.transcripts],
        socket=speko.socket_summary(sock),
        events=sock.events,
        unexpected_close=server_closed,
    )
    return result


def aggregate(results: list[dict[str, Any]]) -> dict[str, Any]:
    calls = [r for r in results if r.get("kind") == "travel"]
    turns = [t for c in calls for t in c.get("turns", [])]
    pct = speko._pct

    def rate(key: str) -> dict[str, Any]:
        rows = [t[key] for t in turns if t.get(key) is not None]
        return {"n": len(rows), "true": sum(rows), "pct": pct(sum(rows), len(rows))}

    replies = [t for t in turns if t["replied"] or t["premature"]]
    ttfa = sorted(t["ttfa_ms"] for t in turns if t.get("ttfa_ms") is not None)
    return {
        "calls": len(calls),
        "completion_pct": pct(sum(1 for c in calls if c.get("outcome") == "completed"), len(calls)),
        "turns": len(turns),
        "action_after_yes": rate("action_ok"),
        "wrong_status": rate("wrong_status"),
        "invented_amount": rate("invented_amount"),
        "booked_before_yes": rate("booked_before_yes"),
        "talk_over_pct": pct(sum(1 for t in replies if t["premature"]), len(replies)),
        "talk_over_pct_pause_lines": pct(sum(1 for t in replies if t["premature"] and t["has_pause"]),
                                         sum(1 for t in replies if t["has_pause"])),
        "no_reply_turns": sum(1 for t in turns if not t["replied"]),
        "first_audio_ms_p50": ttfa[len(ttfa) // 2] if ttfa else None,
        "first_audio_ms_p90": ttfa[int(len(ttfa) * 0.9)] if ttfa else None,
        "unexpected_closes": sum(1 for c in calls if c.get("unexpected_close")),
    }
