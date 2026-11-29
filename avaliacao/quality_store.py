"""Armazenamento e retomada das rodadas de qualidade (tests/test_isaac.py).

Problema: o juiz (Groq) tem limite de cota; quando ele recusa, a métrica vira ERRO-JUIZ e, sem
retomada, a rodada inteira precisa ser refeita (cerca de 90 s de agente por pergunta + o juiz).

Solução: tratar a rodada como um trabalho com *checkpoint* (a técnica usual de execuções longas
que podem falhar no meio; ver Notion (Avaliação do Isaac)):
  1. a saída do agente de cada pergunta é gravada (AgentCache), e uma rodada retomada a reaproveita;
  2. o quality_report.csv só acrescenta linhas; para cada (rodada, pergunta, métrica) vale a
     última (latest_rows). Uma métrica já calculada (OK ou ABAIXO) não chama o juiz de novo; só
     ERRO-JUIZ é refeita.
Como a operação é idempotente (rodar de novo o que já terminou não muda nada), retomar quantas
vezes for preciso converge para uma rodada completa.

Este módulo só usa a biblioteca padrão: os testes offline (tests/test_avaliacao.py) o exercitam
com métricas falsas.
"""

import csv
import json
import os

# Estados que são um resultado de verdade. ERRO-JUIZ não é: significa "não foi possível medir".
FINISHED = ("OK", "ABAIXO")
KEY = ("run_id", "question", "metric")


def read_report(path):
    """Linhas do CSV de relatório (separador ';'); lista vazia se o arquivo não existe."""
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter=";"))


def latest_rows(rows, key=KEY):
    """Mantém só a última linha de cada (rodada, pergunta, métrica), na ordem em que apareceram.

    O relatório é só de acrescentar: uma métrica refeita numa retomada vem depois do ERRO-JUIZ
    antigo, e é ela que vale.
    """
    latest = {}
    for row in rows:
        latest[tuple(row[k] for k in key)] = row
    return list(latest.values())


def resolve_run_id(spec, report_path, new_id):
    """Escolhe o run_id: sem pedido, o novo; 'last' retoma a rodada mais recente do relatório."""
    spec = (spec or "").strip()
    if not spec:
        return new_id
    if spec.lower() == "last":
        runs = {r["run_id"] for r in read_report(report_path)}
        if not runs:
            raise ValueError(f"QUALITY_RESUME=last, mas {report_path} não tem nenhuma rodada.")
        return max(runs)
    return spec


def previous_results(report_path, run_id, question):
    """{métrica: linha} do que já foi medido nesta rodada para esta pergunta (a última de cada)."""
    rows = [r for r in latest_rows(read_report(report_path))
            if r["run_id"] == run_id and r["question"] == question]
    return {r["metric"]: r for r in rows}


def metric_name(metric):
    """Nome da métrica no relatório (os do deepeval têm __name__; senão, o nome da classe)."""
    return getattr(metric, "__name__", type(metric).__name__)


def run_metrics(metrics, test_case, base, prior, report, judge_name, now):
    """Mede o que falta, grava uma linha por métrica e devolve a lista de problemas.

    metrics: objetos com measure(), score, threshold, reason e is_successful() (os do deepeval).
    prior: {métrica: linha} da mesma rodada; as já terminadas (FINISHED) não chamam o juiz.
    report: função que grava uma linha. now: função que devolve o carimbo de tempo.
    """
    problems = []
    for metric in metrics:
        name = metric_name(metric)
        old = prior.get(name)
        if old and old["status"] in FINISHED:
            # medida numa execução anterior desta rodada: reaproveita, sem gastar cota do juiz
            if old["status"] == "ABAIXO":
                problems.append(f"{name}: nota {old['score']} (mínimo {old['threshold']}) "
                                f"| motivo: {old['reason']} [medida antes]")
            continue

        row = {**base, "timestamp": now(), "metric": name, "threshold": metric.threshold, "judge": judge_name}
        try:
            metric.measure(test_case)
        except Exception as e:
            report({**row, "status": "ERRO-JUIZ", "reason": str(e).replace("\n", " ")[:600]})
            problems.append(f"{name}: não calculada ({str(e)[:200]})")
            continue
        score = round(metric.score, 2) if metric.score is not None else None
        ok = metric.is_successful()
        report({**row, "status": "OK" if ok else "ABAIXO", "score": score,
                "reason": str(metric.reason).replace("\n", " ")[:600]})
        if not ok:
            problems.append(f"{name}: nota {score} (mínimo {metric.threshold}) | motivo: {metric.reason}")
    return problems


class AgentCache:
    """Saídas do agente por (rodada, pergunta), em JSONL: permite retomar sem rodar o agente de novo."""

    def __init__(self, path):
        self.path = path

    def _entries(self):
        """{(run_id, pergunta): entrada}; a última linha de cada chave vale."""
        entries = {}
        if os.path.exists(self.path):
            with open(self.path, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        e = json.loads(line)
                        entries[(e["run_id"], e["question"])] = e
        return entries

    def get(self, run_id, question):
        """(resposta completa, meta) guardados, ou None se esta pergunta ainda não rodou."""
        e = self._entries().get((run_id, question))
        if e is None:
            return None
        meta = {**e["meta"], "tools_used": set(e["meta"]["tools_used"])}
        return e["answer"], meta

    def put(self, run_id, question, answer, meta):
        """Grava a saída do agente (tools_used é conjunto; vira lista no JSON)."""
        entry = {"run_id": run_id, "question": question, "answer": answer,
                 "meta": {**meta, "tools_used": sorted(meta["tools_used"])}}
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
