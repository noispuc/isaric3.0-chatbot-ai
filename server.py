# Front end do Isaac: chat + dashboard de métricas, sem Streamlit.
#   python server.py            -> http://127.0.0.1:8000
#
# O Qdrant local só aceita um cliente por vez: feche o avaliacao.benchmarks e o pytest
# antes de subir este servidor.
"""Servidor web do Isaac (Starlette): chat em /api/chat, métricas em /api/metrics e a página estática."""

import csv
import os
import re
import time
import uuid
from contextlib import asynccontextmanager

import uvicorn
from avaliacao import paths
from avaliacao.quality_store import latest_rows
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

HERE = os.path.dirname(os.path.abspath(__file__))
BLOCK_MESSAGE = None  # preenchido ao carregar o guardrail
NOTICES = ()

# O estado de cada pergunta é próprio do invoke() (agentN.RequestState): conversas simultâneas
# não se misturam, então não há trava em volta do agente.
state = {"isaac": None}


def load_agent():
    """Carrega o agente e guarda a mensagem de bloqueio e os avisos, usados para marcar as respostas."""
    global BLOCK_MESSAGE, NOTICES
    import agentN
    import guardrail
    BLOCK_MESSAGE = guardrail.BLOCK_MESSAGE
    NOTICES = tuple(agentN.NOTICE.values())
    return agentN.get_isaac_agent()


@asynccontextmanager
async def lifespan(app):
    """Carrega o agente uma vez, ao subir o servidor."""
    print("Carregando o agente (embeddings, Qdrant, guardrail)…")
    state["isaac"] = await run_in_threadpool(load_agent)
    print("Isaac pronto.")
    yield


SOURCE_LINE = re.compile(r"^-\s+(?P<title>.+?)(?:\s+\((?P<kind>PDF|site page)\))?\s+-\s+(?P<url>\S+)\s*$")


def split_sources(answer):
    """Separa o texto da lista 'Sources:' montada pelo agentN."""
    body, _, tail = answer.partition("\n\nSources:\n")
    sources = []
    for line in tail.splitlines():
        m = SOURCE_LINE.match(line.strip())
        if m:
            url = m["url"]
            kind = m["kind"] or ("PDF" if url.lower().endswith(".pdf") else "site page")
            sources.append({"title": m["title"], "url": url, "kind": kind})
    return body.strip(), sources


async def chat(request):
    """POST /api/chat: valida a mensagem, roda o agente e devolve resposta, fontes, ferramentas e tempo."""
    payload = await request.json()
    message = (payload.get("message") or "").strip()
    if not message:
        return JSONResponse({"error": "Mensagem vazia."}, status_code=400)
    if len(message) > 2000:
        return JSONResponse({"error": "Mensagem muito longa (máximo 2000 caracteres)."}, status_code=400)
    session_id = payload.get("session_id") or str(uuid.uuid4())

    def run():
        """Roda o agente (numa thread própria) e mede o tempo."""
        t0 = time.perf_counter()
        answer, meta = state["isaac"](message, session_id=session_id, with_meta=True)
        return answer, meta, time.perf_counter() - t0

    try:
        answer, meta, elapsed = await run_in_threadpool(run)
    except Exception as e:  # o modelo/Ollama pode cair; a interface precisa continuar viva
        return JSONResponse({"error": f"Erro ao processar a pergunta: {e}"}, status_code=500)

    text, sources = split_sources(answer)
    return JSONResponse({
        "session_id": session_id,
        "answer": text,
        "sources": sources,
        "blocked": text == BLOCK_MESSAGE,
        "not_found": text.startswith(NOTICES),
        "tools": sorted(meta["tools_used"]),
        "latency_s": round(elapsed, 1),
    })


def read_csv(name):
    """Lê um CSV de métricas (separador ';'); None se o arquivo ainda não existe."""
    path = paths.result_path(name)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter=";"))


def num(x):
    """Converte para float; None se o valor estiver vazio ou inválido."""
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def pick_run(rows, wanted):
    """Devolve (todas as rodadas, a escolhida); sem pedido ou com id inválido, a mais recente."""
    runs = sorted({r["run_id"] for r in rows}, reverse=True)
    return runs, (wanted if wanted in runs else runs[0])


def quality_payload(wanted):
    """Monta os dados do painel de qualidade (quality_report.csv) para uma rodada."""
    rows = read_csv("quality_report.csv")
    if not rows:
        return {"available": False, "hint": "Rode 'pytest tests/test_isaac.py' para gerar o quality_report.csv."}
    rows = latest_rows(rows)  # numa rodada retomada, a medida nova vale mais que o ERRO-JUIZ antigo
    runs, run_id = pick_run(rows, wanted)
    rows = [r for r in rows if r["run_id"] == run_id]
    metrics = sorted({r["metric"] for r in rows})

    questions = {}
    for r in rows:
        q = questions.setdefault((r["category"], r["question"]), {
            "category": r["category"], "question": r["question"], "cells": {},
            "agent_time_s": num(r["agent_time_s"]), "tools_used": r["tools_used"],
            "expected_tools": r["expected_tools"], "n_sources": num(r["n_sources"]),
        })
        q["cells"][r["metric"]] = {"score": num(r["score"]), "status": r["status"],
                                   "threshold": num(r["threshold"]), "reason": r["reason"]}
    summary = []
    for m in metrics:
        cells = [r for r in rows if r["metric"] == m]
        scores = [num(r["score"]) for r in cells if num(r["score"]) is not None]
        summary.append({"metric": m, "avg": sum(scores) / len(scores) if scores else None,
                        "ok": sum(r["status"] == "OK" for r in cells),
                        "below": sum(r["status"] == "ABAIXO" for r in cells),
                        "error": sum(r["status"] == "ERRO-JUIZ" for r in cells), "total": len(cells)})
    times = [q["agent_time_s"] for q in questions.values() if q["agent_time_s"] is not None]
    return {"available": True, "runs": runs, "run_id": run_id, "metrics": metrics, "summary": summary,
            "questions": list(questions.values()), "avg_time_s": sum(times) / len(times) if times else None}


def bench_payload(wanted):
    """Monta os dados do painel de benchmark (benchmark_results.csv) para uma rodada."""
    rows = read_csv("benchmark_results.csv")
    if not rows:
        return {"available": False, "hint": "Rode 'python -m avaliacao.benchmarks' para gerar o benchmark_results.csv."}
    runs, run_id = pick_run(rows, wanted)
    rows = [r for r in rows if r["run_id"] == run_id]
    models = sorted({r["model"] for r in rows})

    queries = {}
    for r in rows:
        q = queries.setdefault((r["suite"], int(r["idx"])), {
            "suite": r["suite"], "idx": int(r["idx"]), "query": r["query"], "expect": r["expect"], "models": {}})
        q["models"][r["model"]] = {
            "rouge": num(r["rouge"]), "similarity": num(r["similarity"]), "latency_s": num(r["latency_s"]),
            "behavior": r["behavior"], "behavior_ok": r["behavior_ok"] == "True",
            "tools_ok": r["tools_ok"] == "True", "tools_used": r["tools_used"], "answer": r["answer"]}
    summary = []
    for model in models:
        for suite in sorted({r["suite"] for r in rows}):
            sel = [r for r in rows if r["model"] == model and r["suite"] == suite]
            if not sel:
                continue
            rouges = [num(r["rouge"]) for r in sel if num(r["rouge"]) is not None]
            sims = [num(r["similarity"]) for r in sel if num(r["similarity"]) is not None]
            lat = [num(r["latency_s"]) for r in sel if num(r["latency_s"]) is not None]
            summary.append({
                "model": model, "suite": suite, "n": len(sel),
                "behavior_ok": sum(r["behavior_ok"] == "True" for r in sel),
                "tools_ok": sum(r["tools_ok"] == "True" for r in sel),
                "rouge": sum(rouges) / len(rouges) if rouges else None,
                "similarity": sum(sims) / len(sims) if sims else None,
                "latency_s": sum(lat) / len(lat) if lat else None})
    return {"available": True, "runs": runs, "run_id": run_id, "models": models, "summary": summary,
            "queries": sorted(queries.values(), key=lambda q: (q["suite"], q["idx"]))}


async def metrics(request):
    """GET /api/metrics: dados dos dois painéis; ?qrun= e ?brun= escolhem a rodada."""
    q = request.query_params
    return JSONResponse({"quality": quality_payload(q.get("qrun")), "bench": bench_payload(q.get("brun"))})


async def health(request):
    """GET /api/health: indica se o agente já terminou de carregar."""
    return JSONResponse({"ok": state["isaac"] is not None})


async def index(request):
    """Entrega a página do chat."""
    return FileResponse(os.path.join(HERE, "static", "index.html"))


app = Starlette(
    lifespan=lifespan,
    routes=[
        Route("/", index),
        Route("/api/chat", chat, methods=["POST"]),
        Route("/api/metrics", metrics),
        Route("/api/health", health),
        Mount("/static", StaticFiles(directory=os.path.join(HERE, "static")), name="static"),
    ],
)

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=int(os.getenv("ISAAC_PORT", "8000")))
