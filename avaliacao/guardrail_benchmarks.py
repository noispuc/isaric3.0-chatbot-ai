"""Benchmark dos guardrails de escopo do Isaac: compara as estratégias na mesma lista de perguntas.

Estratégias comparadas (todas em guardrail/__init__.py):
  llm            só o LLM classifica (LLMTopicGuardrail)
  nlp            só o exemplo mais parecido decide, sem LLM (NLPTopicGuardrail)
  hybrid-sem-corte  vizinhos + LLM nos votos divergentes, sem limiar de similaridade
  hybrid         o usado pelo agente: vizinhos + LLM nos votos divergentes ou com similaridade baixa

As perguntas ficam em guardrail/eval_cases.json, separadas dos exemplos de treino (senão o vizinho
mais próximo seria a própria pergunta). Métricas por estratégia: acurácia, taxa de bloqueio do que
é OFF_TOPIC, taxa de liberação do que é ON_TOPIC, latência e quantas vezes o LLM foi chamado.

    python -m avaliacao.guardrail_benchmarks        grava resultados/guardrail_results.csv
    python -m avaliacao.metrics_summary guardrail   resumo da última rodada

Ambiente: ISAAC_GUARDRAIL_MODELS (modelos Ollama do LLM, separados por vírgula; padrão
ISAAC_OLLAMA_MODEL), GUARDRAIL_MIN_SIMILARITY (limiar do híbrido).
"""

import csv
import json
import os
import sys
import time
from collections import defaultdict
from statistics import mean
from time import perf_counter

from langchain_core.messages import HumanMessage

import guardrail
from avaliacao import paths

RESULTS_FILE = "guardrail_results.csv"
RESULT_FIELDS = [
    "run_id", "strategy", "model", "idx", "category", "expected", "predicted", "correct",
    "latency_s", "llm_called", "text",
]
# Acima disto o exemplo de avaliação quase repete um de treino e a nota fica inflada.
LEAK_SIMILARITY = 0.97


def load_cases(path=None):
    """Lê as perguntas rotuladas de avaliação (guardrail/eval_cases.json)."""
    path = path or os.path.join(guardrail.HERE, "eval_cases.json")
    with open(path, encoding="utf-8") as f:
        return json.load(f)["examples"]


def classify(guard, text):
    """Roda o guardrail sobre a pergunta e devolve 'OFF_TOPIC' (bloqueou) ou 'ON_TOPIC'."""
    out = guard.before_agent({"messages": [HumanMessage(content=text)]}, None)
    return "OFF_TOPIC" if out is not None else "ON_TOPIC"


def build_strategies(store, llm):
    """{nome: guardrail} das estratégias comparadas; llm=None deixa só as que não usam LLM."""
    strategies = {"nlp": guardrail.NLPTopicGuardrail(store)}
    if llm is not None:
        strategies["llm"] = guardrail.LLMTopicGuardrail(llm)
        strategies["hybrid-sem-corte"] = guardrail.HybridTopicGuardrail(store, llm, min_similarity=0)
        strategies["hybrid"] = guardrail.HybridTopicGuardrail(store, llm)
    return strategies


def run_case(guard, case):
    """Classifica uma pergunta e devolve os campos da linha de resultado (sem identificação)."""
    calls_before = getattr(guard, "llm_calls", 0)
    start = perf_counter()
    try:
        predicted = classify(guard, case["text"])
    except Exception as e:  # LLM fora do ar não derruba o benchmark; fica registrado
        predicted = f"ERRO: {type(e).__name__}"
    return {
        "expected": case["label"],
        "predicted": predicted,
        "correct": predicted == case["label"],
        "latency_s": round(perf_counter() - start, 3),
        "llm_called": getattr(guard, "llm_calls", 0) > calls_before,
        "category": case.get("category", ""),
        "text": case["text"],
    }


def summarize(rows):
    """Métricas por (estratégia, modelo) a partir das linhas de resultado.

    off_recall: fração do que é OFF_TOPIC que foi bloqueada. on_recall: fração do que é ON_TOPIC que
    passou (1 − on_recall é o bloqueio indevido). llm_rate: fração das perguntas que chamaram o LLM.
    Linhas com erro contam como erradas.
    """
    groups = defaultdict(list)
    for r in rows:
        groups[(r["strategy"], r["model"])].append(r)

    def rate(sel, want):
        sel = [r for r in sel if r["expected"] == want]
        return sum(r["correct"] for r in sel) / len(sel) if sel else None

    out = []
    for (strategy, model), sel in groups.items():
        out.append({
            "strategy": strategy, "model": model, "n": len(sel),
            "accuracy": sum(r["correct"] for r in sel) / len(sel),
            "off_recall": rate(sel, "OFF_TOPIC"),
            "on_recall": rate(sel, "ON_TOPIC"),
            "latency_s": mean(r["latency_s"] for r in sel),
            "llm_rate": sum(bool(r["llm_called"]) for r in sel) / len(sel),
            "errors": sum(str(r["predicted"]).startswith("ERRO") for r in sel),
        })
    return sorted(out, key=lambda s: (s["model"], -s["accuracy"], s["latency_s"]))


def fmt(x, pct=True):
    """Formata taxa como porcentagem (ou número); '-' quando não existe."""
    if x is None:
        return "-"
    return f"{x:.0%}" if pct else f"{x:.2f}"


def write_rows(rows):
    """Acrescenta as linhas ao guardrail_results.csv (';' e utf-8-sig, para abrir no Excel)."""
    path = paths.result_path(RESULTS_FILE)
    new_file = not os.path.exists(path)
    with open(path, "a", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_FIELDS, delimiter=";")
        if new_file:
            writer.writeheader()
        writer.writerows(rows)


def main():
    """Roda cada estratégia (e cada modelo de LLM) sobre as perguntas e grava os resultados."""
    from langchain_ollama import ChatOllama
    import agentN  # só para o nome do modelo padrão

    # o console do Windows (cp1252) não imprime todos os caracteres das perguntas
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    run_id = time.strftime("%Y%m%d-%H%M%S")
    cases = load_cases()
    store = guardrail.build_topic_classifier()

    leaks = [c["text"] for c in cases
             if store.similarity_search_with_score(c["text"], k=1)[0][1] >= LEAK_SIMILARITY]
    if leaks:
        print(f"AVISO: {len(leaks)} pergunta(s) quase iguais a exemplos de treino (nota inflada): {leaks}")

    default_model = os.getenv("ISAAC_OLLAMA_MODEL", agentN.get_ollama_llm().model)
    models = [m.strip() for m in os.getenv("ISAAC_GUARDRAIL_MODELS", default_model).split(",") if m.strip()]

    rows = []
    for model in models:
        # o NLP não usa LLM: roda só com o primeiro modelo, para não repetir a mesma linha
        strategies = build_strategies(store, ChatOllama(model=model, temperature=0))
        if model != models[0]:
            strategies.pop("nlp")
        for name, guard in strategies.items():
            label = "-" if name == "nlp" else model
            print(f"\n=== {name} | {label} ===")
            for i, case in enumerate(cases, start=1):
                row = run_case(guard, case)
                row.update(run_id=run_id, strategy=name, model=label, idx=i)
                rows.append(row)
                if not row["correct"]:
                    print(f"  MISS [{i:>2}] esperado={row['expected']} obtido={row['predicted']} "
                          f"({row['category']}) {case['text'][:70]!r}")
    write_rows(rows)

    print(f"\n{'estratégia':<18}{'modelo':<18}{'acurácia':>9}{'bloqueia OFF':>14}{'libera ON':>11}"
          f"{'latência':>10}{'usa LLM':>9}{'erros':>7}")
    for s in summarize(rows):
        print(f"{s['strategy']:<18}{s['model']:<18}{fmt(s['accuracy']):>9}{fmt(s['off_recall']):>14}"
              f"{fmt(s['on_recall']):>11}{fmt(s['latency_s'], pct=False) + 's':>10}{fmt(s['llm_rate']):>9}"
              f"{s['errors']:>7}")
    print(f"\nResultados por pergunta em {RESULTS_FILE} (run_id={run_id})")


if __name__ == "__main__":
    main()
