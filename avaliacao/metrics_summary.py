# Resumo por pergunta da última execução (ou de um run_id específico).
#   python -m avaliacao.metrics_summary                 -> quality_report.csv, última execução
#   python -m avaliacao.metrics_summary bench           -> benchmark_results.csv, última execução
#   python -m avaliacao.metrics_summary bench 20261103-150000
#   python -m avaliacao.metrics_summary guardrail       -> guardrail_results.csv, última execução
#   python -m avaliacao.metrics_summary retrieval       -> retrieval_report.csv (avaliação da busca), última execução
"""Resumo em tabela das métricas: uma linha por pergunta da última rodada (ou de uma escolhida)."""

import csv
import os
import sys
from collections import defaultdict

from avaliacao import paths
from avaliacao.quality_store import latest_rows
from avaliacao.retrieval_eval import KS, aggregate


def load(path, run_id=None):
    """Lê o CSV e devolve (run_id, linhas dessa rodada); sem run_id, usa a mais recente."""
    full = paths.result_path(path)
    if not os.path.exists(full):
        origem = {"benchmark": "python -m avaliacao.benchmarks",
                  "guardrail": "python -m avaliacao.guardrail_benchmarks",
                  "retrieval": "pytest tests/test_retrieval.py"}.get(
            path.split("_")[0], "pytest tests/test_isaac.py")
        sys.exit(f"{path} não existe em {paths.RESULTS_DIR}. Ele é criado ao rodar '{origem}'.")
    with open(full, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f, delimiter=";"))
    if not rows:
        sys.exit(f"{path} está vazio")
    run_id = run_id or max(r["run_id"] for r in rows)
    return run_id, [r for r in rows if r["run_id"] == run_id]


def short(text, n=60):
    """Corta o texto em n caracteres, com reticências."""
    return text if len(text) <= n else text[: n - 1] + "…"


def quality_summary(run_id=None):
    """Imprime a tabela de qualidade (quality_report.csv) e a média por métrica."""
    run_id, rows = load("quality_report.csv", run_id)
    rows = latest_rows(rows)  # numa rodada retomada, a medida nova vale mais que o ERRO-JUIZ antigo
    metrics = sorted({r["metric"] for r in rows})
    table = defaultdict(dict)
    for r in rows:
        cell = r["score"] or "-"
        if r["status"] != "OK":
            cell += "!" if r["status"] == "ABAIXO" else " ERRO"
        table[(r["category"], r["question"])][r["metric"]] = cell

    print(f"run_id={run_id}  ('!' = abaixo do mínimo, ERRO = juiz não calculou)\n")
    print(f"{'categoria':<15}{'pergunta':<62}" + "".join(f"{m[:14]:>16}" for m in metrics))
    for (category, question), cells in sorted(table.items()):
        print(f"{category:<15}{short(question):<62}" + "".join(f"{cells.get(m, ''):>16}" for m in metrics))

    print("\nPor métrica:")
    for m in metrics:
        scores = [float(r["score"]) for r in rows if r["metric"] == m and r["score"]]
        bad = sum(r["status"] != "OK" for r in rows if r["metric"] == m)
        avg = f"{sum(scores) / len(scores):.2f}" if scores else "-"
        print(f"  {m:<30} média={avg}  problemas={bad}/{sum(r['metric'] == m for r in rows)}")


def bench_summary(run_id=None):
    """Imprime a tabela do benchmark (benchmark_results.csv) por modelo."""
    run_id, rows = load("benchmark_results.csv", run_id)
    models = sorted({r["model"] for r in rows})
    by_query = defaultdict(dict)
    for r in rows:
        ok = r["behavior_ok"] == "True" and r["tools_ok"] == "True"
        cell = f"{r['rouge'] or '-'}/{r['similarity'] or '-'}" + ("" if ok else "!")
        by_query[(r["suite"], int(r["idx"]), r["query"])][r["model"]] = cell

    print(f"run_id={run_id}  (rouge/similaridade; '!' = comportamento ou ferramenta errada)\n")
    print(f"{'suíte':<8}{'#':>3}  {'pergunta':<62}" + "".join(f"{m[:18]:>20}" for m in models))
    for (suite, idx, query), cells in sorted(by_query.items()):
        print(f"{suite:<8}{idx:>3}  {short(query):<62}" + "".join(f"{cells.get(m, ''):>20}" for m in models))


def retrieval_summary(run_id=None):
    """Imprime a avaliação da busca (retrieval_report.csv): por pergunta e as taxas com IC de Wilson."""
    run_id, rows = load("retrieval_report.csv", run_id)
    results = []
    for r in rows:
        results.append({
            "question": r["question"], "in_corpus": int(r["in_corpus"]),
            "first_rank": int(r["first_rank"]) if r["first_rank"] else None, "rr": float(r["rr"]),
            **{f"hit@{k}": r[f"hit@{k}"] == "True" for k in KS},
            **{f"recall@{k}": float(r[f"recall@{k}"]) for k in KS}})

    print(f"run_id={run_id}  ('lacuna' = nenhum trecho da base contém a evidência)\n")
    print(f"{'pergunta':<62}{'no corpus':>10}{'1º relevante':>14}" + "".join(f"{'Hit@' + str(k):>8}" for k in KS))
    for r in results:
        print(f"{short(r['question']):<62}{r['in_corpus'] or 'lacuna':>10}{r['first_rank'] or '-':>14}"
              + "".join(f"{('sim' if r[f'hit@{k}'] else 'não') if r['in_corpus'] else '-':>8}" for k in KS))

    agg = aggregate(results)
    print(f"\nPerguntas respondíveis a partir da base: {agg['n']}; lacunas: {agg['gaps']}")
    for k in KS:
        h = agg[f"hit@{k}"]
        print(f"  Hit@{k:<2} {h['rate']:.0%} ({h['hits']}/{agg['n']}, IC95% de Wilson {h['low']:.0%}-{h['high']:.0%})"
              f"   recall de evidência: {agg[f'recall@{k}']:.2f}")
    print(f"  MRR   {agg['mrr']:.2f}")


def guardrail_summary(run_id=None):
    """Imprime a comparação dos guardrails (guardrail_results.csv) e as perguntas que erraram."""
    from avaliacao.guardrail_benchmarks import fmt, summarize  # import aqui: só este modo carrega o pacote guardrail

    run_id, rows = load("guardrail_results.csv", run_id)
    typed = [{**r, "correct": r["correct"] == "True", "llm_called": r["llm_called"] == "True",
              "latency_s": float(r["latency_s"] or 0)} for r in rows]

    print(f"run_id={run_id}\n")
    print(f"{'estratégia':<18}{'modelo':<18}{'acurácia':>9}{'bloqueia OFF':>14}{'libera ON':>11}"
          f"{'latência':>10}{'usa LLM':>9}{'erros':>7}")
    for s in summarize(typed):
        print(f"{s['strategy']:<18}{s['model']:<18}{fmt(s['accuracy']):>9}{fmt(s['off_recall']):>14}"
              f"{fmt(s['on_recall']):>11}{fmt(s['latency_s'], pct=False) + 's':>10}{fmt(s['llm_rate']):>9}"
              f"{s['errors']:>7}")

    print("\nErros por estratégia:")
    for r in typed:
        if not r["correct"]:
            print(f"  {r['strategy']:<18}esperado={r['expected']:<10}obtido={r['predicted']:<10}"
                  f"({r['category']}) {short(r['text'], 70)}")


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "bench":
        bench_summary(args[1] if len(args) > 1 else None)
    elif args and args[0] == "retrieval":
        retrieval_summary(args[1] if len(args) > 1 else None)
    elif args and args[0] == "guardrail":
        guardrail_summary(args[1] if len(args) > 1 else None)
    else:
        quality_summary(args[0] if args else None)
