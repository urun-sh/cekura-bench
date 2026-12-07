import numpy as np

from service import speko
from service.speko import Socket, TurnResult, score_turn


def _tone(ms: int) -> bytes:
    n = speko.RATE * ms // 1000
    t = np.arange(n) / speko.RATE
    return (np.sin(2 * np.pi * 220 * t) * 8000).astype(np.int16).tobytes()


def _sock() -> Socket:
    return Socket("wss://example", "k", t0=0.0)


def test_agent_audio_inside_a_mid_sentence_pause_is_premature():
    sock = _sock()
    sock.audio_arrivals = [(2.2, 0.02), (2.24, 0.02), (4.5, 0.02)]  # reply in the pause, then the real reply
    turn = TurnResult(0, "x … y", ["get_weather"], True, line_start=1.0, line_end=3.0)
    score_turn(turn, sock, window_end=10.0)
    assert turn.premature
    assert turn.ttfa_ms == 1500.0


def test_reply_after_the_line_is_not_premature_and_previous_turn_audio_is_ignored():
    sock = _sock()
    sock.audio_arrivals = [(0.5, 0.02), (3.4, 0.02)]  # 0.5 belongs to the turn before
    sock.tool_calls = [{"t": 3.2, "name": "get_weather", "call_id": "c", "arguments": {}, "answered": True}]
    turn = TurnResult(0, "x", ["get_weather"], False, line_start=1.0, line_end=3.0)
    score_turn(turn, sock, window_end=10.0)
    assert not turn.premature
    assert turn.tool_ok


def test_tool_called_but_no_reply_is_a_tool_failure():
    sock = _sock()
    sock.tool_calls = [{"t": 3.2, "name": "get_weather", "call_id": "c", "arguments": {}, "answered": True}]
    turn = TurnResult(0, "x", ["get_weather"], False, line_start=1.0, line_end=3.0)
    score_turn(turn, sock, window_end=10.0)
    assert turn.tool_ok is False


def test_error_classes():
    parked = {"message": "the duplex engine's reply audio was parked for its reply_start and dropped unplayed"}
    assert speko.classify_error(parked, None) == "dropped_audio"
    refused = {"message": "response.create is not accepted"}
    assert speko.classify_error(refused, 30.0) == "response_create"
    assert speko.classify_error({"message": "boom"}, 0.4) == "response_create"
    assert speko.classify_error({"message": "boom"}, 9.0) == "other"


def test_composed_line_keeps_the_pause_and_ends_on_speech():
    pad = b"\x00" * (speko.RATE * 2 // 5)  # 200 ms of leading/trailing silence per render
    pcm = speko.compose_line([pad + _tone(500) + pad, pad + _tone(300) + pad])
    samples = np.frombuffer(pcm, dtype=np.int16)
    quiet = np.abs(samples) < 50
    # the longest silent run is the authored pause, within one detector frame
    runs, run = [], 0
    for q in quiet:
        run = run + 1 if q else 0
        runs.append(run)
    assert abs(max(runs) / speko.RATE * 1000 - speko.PAUSE_MS) <= 30
    assert len(pcm) % speko.FRAME_BYTES == 0
    assert len(pcm) / 2 / speko.RATE < 1.3  # padding trimmed: 0.5 + 0.4 + 0.3 s, plus frame rounding


def test_the_pause_is_the_authored_pause_when_the_renders_pad_with_low_noise():
    """Piper pads each render with near-silent noise, not digital zero. That
    padding is silence to any VAD, so it must not lengthen the pause: the
    caller's quiet stretch is PAUSE_MS, not PAUSE_MS plus two pads."""
    rng = np.random.default_rng(0)
    pad = (rng.normal(0, 40, speko.RATE // 4)).astype(np.int16).tobytes()  # 250 ms at about -58 dBFS
    pcm = speko.compose_line([pad + _tone(500) + pad, pad + _tone(300) + pad])
    rms = np.sqrt((np.frombuffer(pcm, dtype=np.int16).astype(np.float64).reshape(-1, speko.RATE // 50) ** 2).mean(1))
    quiet_runs, run = [], 0
    for r in rms:
        run = run + 1 if r < 0.0045 * 32768 else 0  # the engine's quiet floor
        quiet_runs.append(run)
    assert abs(max(quiet_runs) * 20 - speko.PAUSE_MS) <= 20


def test_session_update_is_speko_shape():
    msg = speko.session_update()["session"]
    assert msg["audio"]["input"]["turn_detection"] == {"type": "server_vad"}
    assert msg["audio"]["input"]["format"] == {"type": "audio/pcm", "rate": 24000}
    assert len(msg["tools"]) == 6 and all(t["type"] == "function" for t in msg["tools"])
    assert speko.DATE_SENTENCE in msg["instructions"]
    assert {t for line in speko.SCRIPT for t in line.tools} <= speko.TOOL_NAMES
    assert len(speko.SCRIPT) == 25


def test_aggregate_rates():
    def turn(premature, pause, expected, ok):
        return {"premature": premature, "has_pause": pause, "expected_tools": expected, "tool_ok": ok,
                "replied": True, "ttfa_ms": 800.0, "tools_called": ["get_weather"] if ok else []}

    call = {"kind": "call", "outcome": "completed", "persona_seen": True, "unexpected_close": False,
            "turns": [turn(True, True, ["get_weather"], True), turn(False, False, [], None),
                      turn(False, False, ["get_weather"], False), turn(True, False, [], None)],
            "socket": {"errors": [{"class": "dropped_audio"}], "queue_frames": [{"waited_ms": 10, "eta_ms": None}],
                       "keepalive_updates": 0}}
    cfg = {"kind": "config", "variant": "queued_at_open", "outcome": "completed", "B_was_queued": True,
           "config_applied": False, "tools_called": [], "agent_text": ["I can't look up live weather data."],
           "B": {"errors": [], "queue_frames": []}}
    agg = speko.aggregate([call, cfg])
    assert agg["premature_start_pct"] == 50.0
    assert agg["premature_start_pct_pause_lines"] == 100.0
    assert agg["tool_success_pct"] == 50.0
    assert agg["dropped_audio_errors"] == 1
    assert agg["config_queued_at_open"] == {"n": 1, "applied": 0, "lost": 1, "queued": 1}


def test_the_board_date_is_scored_from_the_date_answer_and_the_tool_arguments():
    def call(answer, tool_date):
        return {"kind": "call", "outcome": "completed",
                "turns": [{"text": speko.DATE_QUESTION, "agent_text": [answer], "premature": False,
                           "has_pause": False, "expected_tools": [], "tool_ok": None, "replied": True,
                           "ttfa_ms": 500.0, "tools_called": []}],
                "tool_calls": [{"name": "get_weather", "arguments": {"location": "Seattle", "date": tool_date}}],
                "socket": {"errors": [], "queue_frames": []}}

    cfg = {"kind": "config", "variant": "unqueued", "outcome": "completed", "tools_called": ["get_weather"],
           "agent_text": [], "B": {"errors": [], "queue_frames": []},
           "B_events": [{"type": "response.function_call_arguments.done",
                         "arguments": "{\"location\": \"Seattle\", \"date\": \"2026-12-08\"}"}]}
    agg = speko.aggregate([call("It's Thursday, October 15th.", "2026-10-16"),
                           call("Today is December 7, 2026.", "2026-12-08"), cfg])
    assert (agg["calls_date_honored"], agg["calls_date_wrong"]) == (1, 1)
    assert (agg["tool_date_args_board_date"], agg["tool_date_args_other"]) == (1, 2)


def test_default_persona_tells_cover_the_lost_config_reply_but_not_a_clarifying_question():
    assert speko.default_persona_seen(["I can’t look up live weather data, so I don’t have the forecast."])
    assert not speko.default_persona_seen(["Could you tell me the date of your trip? I can pull the forecast."])
