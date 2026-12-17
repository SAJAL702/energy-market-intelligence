"""Run once, or refresh a mounted CSV on an interval."""
import argparse
import json
import os
import sqlite3
import time
import traceback
from contextlib import contextmanager
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path
from typing import TypedDict
from urllib.request import Request, urlopen

import pandas as pd
from market import clean, demo, forecast, simulate, MODELS


@contextmanager
def connection():
    url = os.getenv("DATABASE_URL")
    if url:
        import psycopg
        db = psycopg.connect(url)
    else:
        path = Path(os.getenv("ENERGY_DB", "data/market.sqlite"))
        path.parent.mkdir(exist_ok=True, parents=True)
        db = sqlite3.connect(path, timeout=30)
    try:
        if url: db.isolation_level = psycopg.IsolationLevel.REPEATABLE_READ
        with db:
            for sql in Path(__file__).with_name("schema.sql").read_text().split(";"):
                if sql.strip():
                    db.execute(sql)
            yield db, "%s" if url else "?"
    finally:
        db.close()


def save(df, result, meta):
    with connection() as (db, p):
        cursor = db.cursor()
        db.execute("DELETE FROM readings")
        cursor.executemany("INSERT INTO readings VALUES (" + ",".join([p]*5) + ")",
                                [(t.isoformat(), *row) for t, *row in df.itertuples(name=None)])
        db.execute("DELETE FROM snapshot")
        db.execute(f"INSERT INTO snapshot VALUES (1,{p},{p})",
                   (result.to_json(orient="split", date_format="iso"), json.dumps(meta)))


def load():
    with connection() as (db, p):
        if p == "?":
            db.execute("BEGIN")
        row = db.execute("SELECT predictions, metadata FROM snapshot").fetchone()
        if not row:
            return None
        data = db.execute("SELECT * FROM readings ORDER BY timestamp_utc").fetchall()
    df = pd.DataFrame(data, columns=["timestamp","demand_mw","price","temperature_c","wind_mw"])
    df.timestamp = pd.to_datetime(df.timestamp, utc=True)
    result = pd.read_json(StringIO(row[0]), orient="split")
    result.index = pd.to_datetime(result.index, utc=True)
    result.index.name = "timestamp"
    return df.set_index("timestamp"), result, json.loads(row[1])


class State(TypedDict, total=False):
    raw: pd.DataFrame
    df: pd.DataFrame
    result: pd.DataFrame
    meta: dict


def audit(state):
    df, quality = clean(state["raw"])
    return {"df": df, "meta": {**state["meta"], "quality": quality}}


def evaluate(state):
    m = state["meta"]
    result, scores = forecast(state["df"], m["model"], m["days"])
    b = simulate(result)
    return {"result": result, "meta": {**m, "scores": scores,
            "net": round(float(b.net.sum()), 2), "trades": int(b.position.abs().sum()),
            "drawdown": round(float(b.drawdown.min()), 2)}}


def report(state):
    m = state["meta"].copy()
    q = m["quality"]
    future = state["result"].iloc[-24:]
    lines = [f"## {m['model']} · {m['days']} days of rolling evaluation",
             f"Checked {q['hours']:,} hours, removed {q['duplicates_removed']} duplicates "
             f"and retained {q['negative_prices']} negative prices."]
    if q["constant_columns"]:
        lines.append("Review constant series — " + ", ".join(q["constant_columns"]))
    for col, label in [("demand_mw","Demand (MW)"),("price","Price (units/MWh)")]:
        s = m["scores"][col]
        diff = s["yesterday_MAE"] - s["MAE"]
        change = "lower than" if diff > 0 else "higher than" if diff < 0 else "equal to"
        lines.append(f"{label} — MAE {s['MAE']:.2f}, {change} yesterday’s "
                     f"{s['yesterday_MAE']:.2f}. Next 24-hour mean "
                     f"{future[col+'_forecast'].mean():.2f}.")
    lines.append(f"Simulated spread strategy — {m['trades']} trades, net {m['net']:.2f}, "
                 f"worst drawdown {m['drawdown']:.2f}. Assumes a hypothetical strike at "
                 "yesterday’s price, 5 units minimum margin and 1 unit fee per MWh.")
    m["report"] = "\n\n".join(lines)
    m["agent"] = "Calculated summary"
    model = os.getenv("OLLAMA_MODEL")
    if model:
        try:
            body = {"model": model, "stream": False,
                    "prompt": "Write two short observations about validation and limitations. "
                    "Use only these facts. No trading recommendations. " + m["report"]}
            req = Request(os.getenv("OLLAMA_URL","http://127.0.0.1:11434")+"/api/generate",
                          json.dumps(body).encode(), {"Content-Type":"application/json"})
            with urlopen(req, timeout=90) as response:
                note = json.load(response)["response"].strip()
            if note:
                m["report"] += "\n\n### AI commentary · verify independently\n\n"+note
                m["agent"] = "Ollama · "+model
        except (OSError, ValueError, KeyError, TypeError):
            m["agent"] = "Ollama unavailable · calculated summary"
    return {"meta": m}


def run(source="", model="Ridge", days=7):
    raw = pd.read_csv(source) if source else demo()
    state = State(raw=raw, meta=dict(source=Path(source if isinstance(source, (str, Path)) else getattr(source, "name", "upload.csv")).name if source else "Synthetic demo",
                                    demo=not bool(source), model=model, days=days,
                                    updated=datetime.now(timezone.utc).isoformat()))
    steps = [audit, evaluate, report]
    try:
        from langgraph.graph import StateGraph, START, END
    except ModuleNotFoundError as exc:
        if exc.name != "langgraph":
            raise
        for step in steps:
            state.update(step(state))
    else:
        graph = StateGraph(State)
        previous = START
        for step in steps:
            graph.add_node(step.__name__, step)
            graph.add_edge(previous, step.__name__)
            previous = step.__name__
        graph.add_edge(previous, END)
        state = graph.compile().invoke(state)
    save(state["df"], state["result"], state["meta"])
    return state["meta"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=os.getenv("MARKET_CSV",""))
    parser.add_argument("--model", choices=MODELS, default=os.getenv("MODEL","Ridge"))
    parser.add_argument("--days", type=int, default=7)
    parser.add_argument("--every-hours", type=float, default=0)
    args = parser.parse_args()
    if args.every_hours < 0:
        parser.error("The interval cannot be negative")
    while True:
        try:
            print(run(args.csv, args.model, args.days)["report"], flush=True)
        except Exception:
            if not args.every_hours:
                raise
            traceback.print_exc()
        if not args.every_hours:
            break
        time.sleep(args.every_hours*3600)




