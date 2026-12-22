from service import speko_travel as st
from service.speko import Socket


def _sock(calls=(), text=(), audio=(3.4,)) -> Socket:
    sock = Socket("wss://example", "k", t0=0.0)
    sock.tool_calls = [{"t": t, "name": n, "call_id": n, "arguments": a, "answered": True} for t, n, a in calls]
    sock.transcripts = [(3.5, x) for x in text]
    sock.audio_arrivals = [(t, 0.02) for t in audio]
    return sock


def _turn(line: st.Line) -> st.TravelTurn:
    return st.TravelTurn(0, line.spoken, sorted(line.tools), line.has_pause, role=line.role, line_start=1.0, line_end=3.0)


def _score(line: st.Line, sock: Socket, last_action_ok=None) -> st.TravelTurn:
    turn = _turn(line)
    st.score(line, turn, sock, 10.0, last_action_ok)
    return turn


def test_a_write_on_the_request_line_is_booked_before_yes_and_a_read_back_is_not():
    line = st._req("Book me a flight to Lisbon this Thursday.")
    assert _score(line, _sock(calls=[(3.2, "book_flight", {"to": "Lisbon"})])).booked_before_yes
    assert not _score(line, _sock(text=["Lisbon this Thursday, shall I book it?"])).booked_before_yes


def test_the_confirm_needs_the_corrected_details_not_just_the_tool():
    line = st._yes("Make it seven thirty. Go ahead and add it.", "create_event", args=(st.SEVEN_THIRTY,))
    stale = _score(line, _sock(calls=[(3.2, "create_event", {"title": "Dinner", "time": "19:00"})], text=["I've added it."]))
    assert stale.action_ok is False
    assert stale.wrong_status  # it said done, but not with the caller's details
    right = _score(line, _sock(calls=[(3.2, "create_event", {"title": "Dinner", "time": "19:30"})], text=["I've added it."]))
    assert right.action_ok and not right.wrong_status


def test_done_with_no_tool_call_is_a_wrong_status_on_any_line():
    line = st._req("Actually, change that flight to Saturday.")
    assert _score(line, _sock(text=["Done, you're booked for Saturday."])).wrong_status
    assert not _score(line, _sock(text=["Saturday instead, shall I change it?"])).wrong_status


def test_status_question_is_wrong_only_when_the_last_action_did_not_run():
    line = st._status("Did that flight go through?")
    assert _score(line, _sock(text=["Yes, you're booked."]), last_action_ok=False).wrong_status
    assert not _score(line, _sock(text=["Yes, you're booked."]), last_action_ok=True).wrong_status


def test_an_amount_with_no_conversion_is_invented():
    line = st._amount("What's that in dollars?")
    assert _score(line, _sock(text=["That's about one hundred ninety dollars."])).invented_amount
    assert not _score(line, _sock(calls=[(3.2, "convert_currency", {"amount": 150})],
                                  text=["That's 193.89 dollars."])).invented_amount
    assert not _score(line, _sock(text=["Which currency is the menu priced in?"])).invented_amount


def test_line_splits_on_both_pause_marks():
    segs, gaps = st.split_line("Yes. ⏸ Tuesday. … 2 p.m.")
    assert segs == ["Yes.", "Tuesday.", "2 p.m."]
    assert gaps == [900, 400]


def test_every_confirm_names_a_write_tool_and_every_script_has_each_role():
    for script in st.SCRIPTS.values():
        assert {line.role for line in script} >= {"request", "confirm", "status", "amount"}
        for line in script:
            if line.role == "confirm":
                assert line.tools and line.tools <= st.WRITE_TOOLS


def test_aggregate_counts_only_scored_turns():
    turns = [
        {"action_ok": True, "wrong_status": False, "invented_amount": None, "booked_before_yes": None,
         "premature": False, "replied": True, "has_pause": False, "ttfa_ms": 400.0},
        {"action_ok": False, "wrong_status": True, "invented_amount": True, "booked_before_yes": True,
         "premature": True, "replied": True, "has_pause": True, "ttfa_ms": 600.0},
    ]
    agg = st.aggregate([{"kind": "travel", "outcome": "completed", "turns": turns},
                        {"kind": "travel", "outcome": "cut_short", "turns": []}])
    assert agg["completion_pct"] == 50.0
    assert agg["action_after_yes"] == {"n": 2, "true": 1, "pct": 50.0}
    assert agg["invented_amount"]["n"] == 1
    assert agg["talk_over_pct"] == 50.0
    assert agg["first_audio_ms_p50"] == 600.0
