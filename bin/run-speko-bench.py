#!/usr/bin/env python
"""Replay Speko's uRun voice-agent board bench (item 3589). See service/speko.py.

    python bin/run-speko-bench.py --target prod --calls 10 --config-repros 3 --idle 2 --out results/speko/prod-baseline
    python bin/run-speko-bench.py --target prod --calls 0 --config-repros 0 --idle 0 --travel 10 --out results/speko/travel-prod

One session at a time, always: calls, repros and idle runs go strictly in sequence.
Reads the org key from --key-file (never argv). Caller lines are rendered once with
a local piper voice (--piper-model) and cached; the target never sees TTS load.
"""
from __future__ import annotations

import argparse
import calendar
import asyncio
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from service import speko, speko_travel  # noqa: E402

TARGETS = {
    "prod": "wss://inference.urun.sh/v1/realtime?model=voice-agent",
    "dev": "wss://hub.sea2.dev.cloud.urun.sh/v1/realtime?model=voice-agent",
}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--target", default="prod", help="prod, dev, or a full wss:// URL")
    p.add_argument("--key-file")
    p.add_argument("--summarize", help="re-aggregate the per-run JSON already in this directory, then exit")
    p.add_argument("--calls", type=int, default=10)
    p.add_argument("--config-repros", type=int, default=3, help="runs of each issue-1 variant")
    p.add_argument("--idle", type=int, default=2, help="issue-6 idle runs")
    p.add_argument("--travel", type=int, default=0, help="item-3740 travel calls, alternating the two scripts")
    p.add_argument("--cache", default=str(Path.home() / "speko-corpus"))
    p.add_argument("--piper-model", help="piper .onnx voice, needed only for lines not cached yet")
    p.add_argument("--out")
    p.add_argument("--end-utc", help="stop starting new runs after this ISO time (YYYY-MM-DDTHH:MM:SSZ)")
    args = p.parse_args()

    if args.summarize:
        runs = [json.loads(f.read_text()) for f in sorted(Path(args.summarize).glob("[0-9]*.json"))]
        print(json.dumps(summary(runs), indent=1))
        return 0
    url = TARGETS.get(args.target, args.target)
    key = Path(args.key_file).read_text().strip()
    cache = Path(args.cache)
    model = Path(args.piper_model) if args.piper_model else None
    audio = {line.text: speko.load_line_audio(line, cache, model) for line in (*speko.SCRIPT, speko.WEATHER_LINE)}
    for script in speko_travel.SCRIPTS.values():
        audio |= {line.text: speko_travel.load_line_audio(line, cache, model) for line in script}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    end = calendar.timegm(time.strptime(args.end_utc, "%Y-%m-%dT%H:%M:%SZ")) if args.end_utc else None

    plan: list[tuple[str, str]] = []
    for _ in range(args.config_repros):
        plan += [("config", "unqueued"), ("config", "queued_at_open"), ("config", "queued_after_created")]
    plan += [("idle", "")] * args.idle
    plan += [("call", "")] * args.calls
    scripts = list(speko_travel.SCRIPTS)
    plan += [("travel", scripts[i % len(scripts)]) for i in range(args.travel)]

    results = []
    for i, (kind, variant) in enumerate(plan):
        if end is not None and time.time() > end:
            print("end time reached; stopping", flush=True)
            break
        weather = audio[speko.WEATHER_LINE.text]
        try:
            if kind == "call":
                r = asyncio.run(speko.run_call(url, key, audio))
            elif kind == "travel":
                r = asyncio.run(speko_travel.run_call(url, key, audio, variant))
            elif kind == "config":
                r = asyncio.run(speko.run_config_repro(url, key, weather, variant))
            else:
                r = asyncio.run(speko.run_idle(url, key, weather))
        except Exception as exc:  # noqa: BLE001 -- a refused socket is a result, not a crash
            r = {"kind": kind, "variant": variant, "outcome": "error", "error": repr(exc), "started_utc": speko._utc()}
            if "HTTP 4" in repr(exc):
                (out / f"{i:03d}-{kind}{'-' + variant if variant else ''}.json").write_text(json.dumps(r, indent=1))
                print("4xx from the endpoint; stopping:", exc, flush=True)
                results.append(r)
                break
        results.append(r)
        (out / f"{i:03d}-{kind}{'-' + variant if variant else ''}.json").write_text(json.dumps(r, indent=1, default=str))
        brief = {k: r.get(k) for k in ("kind", "variant", "outcome", "config_applied", "duration_s")}
        if kind in ("call", "travel") and r.get("turns"):
            brief["premature"] = sum(t["premature"] for t in r["turns"])
            brief["tool_ok"] = f'{sum(1 for t in r["turns"] if t["tool_ok"])}/{sum(1 for t in r["turns"] if t["expected_tools"])}'
        print(i, json.dumps(brief), flush=True)
        (out / "summary.json").write_text(json.dumps(summary(results), indent=1))
        time.sleep(3.0)  # let the seat go before the next socket
    print(json.dumps(summary(results), indent=1))
    return 0


def summary(results: list[dict]) -> dict:
    return {**speko.aggregate(results), "travel": speko_travel.aggregate(results)}


if __name__ == "__main__":
    raise SystemExit(main())
