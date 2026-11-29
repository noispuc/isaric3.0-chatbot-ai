"""Testes offline da avaliação: retomada de rodada, métricas de busca, gabarito e resumos em CSV.

Não usam Ollama, Groq nem Qdrant: criam CSVs pequenos numa pasta temporária. Rodar da raiz do
projeto:  pytest tests -m offline
"""

import csv
import re
from pathlib import Path

import pytest

import avaliacao.retrieval_eval as re_
import server
from avaliacao import metrics_summary
from avaliacao.quality_store import AgentCache, latest_rows, previous_results, read_report, resolve_run_id, run_metrics
from avaliacao.retrieval_eval import aggregate, corpus_support, evaluate, facts_met, load_gold, satisfies, wilson_interval

pytestmark = pytest.mark.offline  # roda sem Ollama, Groq nem Qdrant (pytest -m offline)


# =====================================================================================
# Resumos em CSV (metrics_summary.py) e painéis do servidor (server.py)
# =====================================================================================

QUALITY_FIELDS = [
    "run_id", "timestamp", "category", "question", "metric", "status", "score",
    "threshold", "judge", "agent_time_s", "tools_used", "expected_tools", "n_sources", "reason",
]
BENCH_FIELDS = [
    "run_id", "model", "suite", "idx", "query", "expect", "behavior", "behavior_ok",
    "tools_used", "expected_tools", "tools_ok", "rouge", "similarity", "latency_s",
    "n_sources", "answer",
]


def write_csv(path, fields, rows):
    """Grava um CSV no mesmo formato dos relatórios reais (';' e utf-8-sig)."""
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, delimiter=";")
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in fields})


def q_row(run, question, metric, status="OK", score="0.9", **extra):
    """Linha de quality_report.csv com valores padrão."""
    return {"run_id": run, "category": "arbovirus", "question": question, "metric": metric,
            "status": status, "score": score, "threshold": "0.7", "agent_time_s": "10.0",
            "tools_used": "sinan_knowledge", "expected_tools": "sinan_knowledge",
            "n_sources": "3", **extra}


def b_row(run, model, idx, rouge="0.4", sim="0.8", ok="True", **extra):
    """Linha de benchmark_results.csv com valores padrão."""
    return {"run_id": run, "model": model, "suite": "sinan", "idx": str(idx), "query": f"pergunta {idx}",
            "expect": "answer", "behavior": "answer", "behavior_ok": ok, "tools_ok": "True",
            "tools_used": "sinan_knowledge", "rouge": rouge, "similarity": sim, "latency_s": "5.0", **extra}


@pytest.fixture
def quality_dir(tmp_path, monkeypatch):
    """Pasta com um quality_report.csv de duas rodadas; a pasta de resultados aponta para ela (conftest.py)."""
    write_csv(tmp_path / "quality_report.csv", QUALITY_FIELDS, [
        q_row("20261101-100000", "velha", "Faithfulness", score="0.1", status="ABAIXO"),
        q_row("20261103-100000", "Which mosquito transmits dengue?", "Faithfulness", score="1.0"),
        q_row("20261103-100000", "Which mosquito transmits dengue?", "Answer Relevancy", score="0.5", status="ABAIXO"),
        q_row("20261103-100000", "Quais são os sinais de alarme?", "Faithfulness", score="0.8"),
        q_row("20261103-100000", "Quais são os sinais de alarme?", "Answer Relevancy", score="", status="ERRO-JUIZ"),
    ])
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.fixture
def bench_dir(tmp_path, monkeypatch):
    """Pasta com um benchmark_results.csv de duas rodadas; a pasta de resultados aponta para ela (conftest.py)."""
    write_csv(tmp_path / "benchmark_results.csv", BENCH_FIELDS, [
        b_row("20261101-100000", "modelo-a", 1, rouge="0.1"),
        b_row("20261103-100000", "modelo-a", 1, rouge="0.4", sim="0.8"),
        b_row("20261103-100000", "modelo-a", 2, rouge="0.2", sim="0.6", ok="False"),
        b_row("20261103-100000", "modelo-b", 1, rouge="0.6", sim="0.9"),
        b_row("20261103-100000", "modelo-b", 2, rouge="", sim="", behavior="block", expect="block"),
    ])
    monkeypatch.chdir(tmp_path)
    return tmp_path


# ---------- metrics_summary ----------


def test_load_uses_latest_run_by_default(quality_dir):
    run_id, rows = metrics_summary.load("quality_report.csv")
    assert run_id == "20261103-100000"
    assert len(rows) == 4


def test_load_accepts_specific_run(quality_dir):
    run_id, rows = metrics_summary.load("quality_report.csv", "20261101-100000")
    assert run_id == "20261101-100000" and len(rows) == 1


@pytest.mark.parametrize("report, command", [
    ("quality_report.csv", "pytest tests/test_isaac.py"),
    ("benchmark_results.csv", "python -m avaliacao.benchmarks"),
    ("guardrail_results.csv", "python -m avaliacao.guardrail_benchmarks"),
    ("retrieval_report.csv", "pytest tests/test_retrieval.py"),
])
def test_load_missing_file_exits_with_hint(tmp_path, monkeypatch, report, command):
    """Sem o CSV, a mensagem diz qual comando o cria."""
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as e:
        metrics_summary.load(report)
    assert command in str(e.value)


def test_load_empty_file_exits(tmp_path, monkeypatch):
    write_csv(tmp_path / "quality_report.csv", QUALITY_FIELDS, [])
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit):
        metrics_summary.load("quality_report.csv")


def test_quality_summary_marks_problems_and_averages(quality_dir, capsys):
    metrics_summary.quality_summary()
    out = capsys.readouterr().out
    assert "20261103-100000" in out
    assert "0.5!" in out           # nota abaixo do mínimo
    assert "- ERRO" in out         # juiz não calculou (sem nota)
    assert "velha" not in out      # a rodada antiga fica de fora


def test_bench_summary_flags_wrong_behavior(bench_dir, capsys):
    metrics_summary.bench_summary()
    out = capsys.readouterr().out
    assert "0.4/0.8" in out
    assert "0.2/0.6!" in out       # comportamento errado
    assert "-/-" in out            # caso de bloqueio não tem rouge nem similaridade
    assert "0.1/0.8" not in out    # a rodada antiga (rouge 0.1) fica de fora
    assert "20261103-100000" in out


# ---------- server: painéis ----------


def test_pick_run_falls_back_to_latest():
    rows = [{"run_id": "a"}, {"run_id": "b"}]
    assert server.pick_run(rows, "a") == (["b", "a"], "a")
    assert server.pick_run(rows, "inexistente")[1] == "b"
    assert server.pick_run(rows, None)[1] == "b"


def test_quality_payload_summary(quality_dir):
    out = server.quality_payload(None)
    assert out["available"] and out["run_id"] == "20261103-100000"
    assert out["runs"] == ["20261103-100000", "20261101-100000"]
    by_metric = {s["metric"]: s for s in out["summary"]}
    assert by_metric["Faithfulness"]["avg"] == pytest.approx(0.9)
    assert by_metric["Faithfulness"]["ok"] == 2
    relevancy = by_metric["Answer Relevancy"]
    assert (relevancy["ok"], relevancy["below"], relevancy["error"], relevancy["total"]) == (0, 1, 1, 2)
    assert relevancy["avg"] == pytest.approx(0.5)  # a nota vazia do erro não entra na média
    assert len(out["questions"]) == 2
    assert out["avg_time_s"] == pytest.approx(10.0)


def test_bench_payload_summary_per_model(bench_dir):
    out = server.bench_payload(None)
    assert out["available"] and out["run_id"] == "20261103-100000"
    by_model = {s["model"]: s for s in out["summary"]}
    a, b = by_model["modelo-a"], by_model["modelo-b"]
    assert a["n"] == 2 and a["behavior_ok"] == 1 and a["rouge"] == pytest.approx(0.3)
    assert b["rouge"] == pytest.approx(0.6)  # o caso sem nota não entra na média
    assert b["similarity"] == pytest.approx(0.9)
    assert [q["idx"] for q in out["queries"]] == [1, 2]


# ---------- server: fontes da resposta ----------

def test_split_sources_parses_titles_and_kinds():
    answer = ("Dengue é transmitida pelo Aedes.\n\nSources:\n"
              "- Guia de dengue (PDF) - https://x.org/guia.pdf\n"
              "- Portal SINAN - https://portalsinan.saude.gov.br/dengue\n"
              "- Artigo - https://x.org/artigo.pdf\n")
    body, sources = server.split_sources(answer)
    assert body == "Dengue é transmitida pelo Aedes."
    assert [s["kind"] for s in sources] == ["PDF", "site page", "PDF"]
    assert sources[0]["title"] == "Guia de dengue"


def test_split_sources_without_list():
    body, sources = server.split_sources("Só a resposta.")
    assert body == "Só a resposta." and sources == []


# =====================================================================================
# Retomada de rodada (quality_store.py)
# =====================================================================================

FIELDS = ["run_id", "timestamp", "category", "question", "metric", "status", "score", "threshold",
          "judge", "agent_time_s", "tools_used", "expected_tools", "n_sources", "reason"]


class FakeMetric:
    """Métrica falsa: devolve a nota combinada ou levanta erro (simula a cota do juiz)."""

    def __init__(self, name, score=1.0, threshold=0.7, fail=False):
        self.__name__ = name
        self.score, self.threshold, self.fail = score, threshold, fail
        self.reason = f"motivo de {name}"
        self.measure_calls = 0

    def measure(self, test_case):
        self.measure_calls += 1
        if self.fail:
            raise RuntimeError("Error code: 429 - Rate limit reached")

    def is_successful(self):
        return self.score >= self.threshold


class Report:
    """Grava no CSV em arquivo, como o test_isaac.report()."""

    def __init__(self, path):
        self.path = path

    def __call__(self, row):
        new = not self.path.exists()
        with open(self.path, "a", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS, delimiter=";")
            if new:
                w.writeheader()
            w.writerow(row)


def run(path, metrics, run_id="r1", question="q1"):
    """Roda run_metrics como o check_quality faria: lê o que já existe e acrescenta o que falta."""
    base = {"run_id": run_id, "question": question, "category": "c"}
    prior = previous_results(str(path), run_id, question)
    return run_metrics(metrics, object(), base, prior, Report(path), "juiz-falso", now=lambda: "2026-11-29 10:00")


# ---------- leitura do relatório ----------

def test_read_report_missing_file(tmp_path):
    assert read_report(str(tmp_path / "nao_existe.csv")) == []


def test_latest_rows_last_wins_and_keeps_order():
    rows = [
        {"run_id": "r", "question": "a", "metric": "M", "status": "ERRO-JUIZ"},
        {"run_id": "r", "question": "b", "metric": "M", "status": "OK"},
        {"run_id": "r", "question": "a", "metric": "M", "status": "OK"},
    ]
    out = latest_rows(rows)
    assert [(r["question"], r["status"]) for r in out] == [("a", "OK"), ("b", "OK")]


def test_resolve_run_id(tmp_path):
    path = tmp_path / "q.csv"
    assert resolve_run_id("", str(path), "novo") == "novo"
    assert resolve_run_id(None, str(path), "novo") == "novo"
    assert resolve_run_id("20261101-000000", str(path), "novo") == "20261101-000000"
    with pytest.raises(ValueError):
        resolve_run_id("last", str(path), "novo")  # nada para retomar
    Report(path)({"run_id": "20261101-000000", "question": "q", "metric": "m", "status": "OK"})
    Report(path)({"run_id": "20261103-000000", "question": "q", "metric": "m", "status": "OK"})
    assert resolve_run_id("LAST", str(path), "novo") == "20261103-000000"


# ---------- run_metrics: retomada ----------

def test_first_run_records_each_metric(tmp_path):
    path = tmp_path / "q.csv"
    metrics = [FakeMetric("A"), FakeMetric("B", score=0.2), FakeMetric("C", fail=True)]
    problems = run(path, metrics)
    status = {r["metric"]: r["status"] for r in read_report(str(path))}
    assert status == {"A": "OK", "B": "ABAIXO", "C": "ERRO-JUIZ"}
    assert len(problems) == 2  # ABAIXO e ERRO-JUIZ reprovam; OK não


def test_resume_only_remeasures_judge_errors(tmp_path):
    path = tmp_path / "q.csv"
    run(path, [FakeMetric("A"), FakeMetric("B", score=0.2), FakeMetric("C", fail=True)])

    a, b, c = FakeMetric("A"), FakeMetric("B", score=0.2), FakeMetric("C")  # agora o juiz responde
    problems = run(path, [a, b, c])

    assert (a.measure_calls, b.measure_calls, c.measure_calls) == (0, 0, 1)  # só a C chamou o juiz
    assert len(problems) == 1 and "B: nota 0.2" in problems[0] and "medida antes" in problems[0]
    final = {r["metric"]: r["status"] for r in latest_rows(read_report(str(path)))}
    assert final == {"A": "OK", "B": "ABAIXO", "C": "OK"}


def test_resume_is_idempotent_when_everything_is_done(tmp_path):
    path = tmp_path / "q.csv"
    run(path, [FakeMetric("A"), FakeMetric("B")])
    size = path.stat().st_size
    m = [FakeMetric("A"), FakeMetric("B")]
    assert run(path, m) == []
    assert all(x.measure_calls == 0 for x in m) and path.stat().st_size == size


def test_resume_converges_after_repeated_quota_errors(tmp_path):
    path = tmp_path / "q.csv"
    names = ["A", "B", "C", "D"]
    # cada tentativa o juiz só aguenta uma métrica a mais: 4 tentativas completam a rodada
    for attempt in range(1, 5):
        metrics = [FakeMetric(n, fail=i >= attempt) for i, n in enumerate(names)]
        run(path, metrics)
    final = latest_rows(read_report(str(path)))
    assert {r["metric"]: r["status"] for r in final} == {n: "OK" for n in names}


def test_runs_and_questions_do_not_share_results(tmp_path):
    path = tmp_path / "q.csv"
    run(path, [FakeMetric("A")], run_id="r1", question="q1")
    m = FakeMetric("A")
    run(path, [m], run_id="r2", question="q1")   # outra rodada
    run(path, [m], run_id="r1", question="q2")   # outra pergunta
    assert m.measure_calls == 2


# ---------- cache do agente ----------

def test_agent_cache_roundtrip(tmp_path):
    cache = AgentCache(str(tmp_path / "cache.jsonl"))
    assert cache.get("r1", "q") is None
    meta = {"tools_used": {"b_tool", "a_tool"}, "retrieved_urls": ["u"], "retrieved_chunks": ["c"], "agent_time": 12.3}
    cache.put("r1", "q", "resposta", meta)
    answer, got = cache.get("r1", "q")
    assert answer == "resposta" and got == {**meta, "tools_used": {"a_tool", "b_tool"}}
    assert cache.get("r2", "q") is None and cache.get("r1", "outra") is None


# ---------- leitores do relatório ----------

def test_summary_and_server_show_resolved_value_of_resumed_run(tmp_path, monkeypatch, capsys):
    path = tmp_path / "quality_report.csv"
    run(path, [FakeMetric("Faithfulness", fail=True)], run_id="20261129-100000")
    run(path, [FakeMetric("Faithfulness", score=0.9)], run_id="20261129-100000")  # retomada

    monkeypatch.chdir(tmp_path)
    out = server.quality_payload(None)
    row = next(s for s in out["summary"] if s["metric"] == "Faithfulness")
    assert (row["ok"], row["error"], row["total"]) == (1, 0, 1)  # o ERRO-JUIZ antigo não conta mais

    metrics_summary.quality_summary()
    line = next(l for l in capsys.readouterr().out.splitlines() if l.strip().startswith("Faithfulness"))
    assert "problemas=0/1" in line


# =====================================================================================
# Métricas de busca (retrieval_eval.py) e gabarito (retrieval_gold.json)
# =====================================================================================

def chunk(text, source="https://x.org/a"):
    return {"text": text, "source": source}


FACTS = [
    {"id": "a", "any": [{"pattern": "alfa", "source": "pagina-1"}, {"pattern": "alfa beta"}]},
    {"id": "b", "any": [{"pattern": "gama"}]},
]


# ---------- casamento de evidência ----------

def test_satisfies_checks_pattern_and_optional_source():
    assert satisfies(chunk("texto ALFA aqui", "x/pagina-1/y"), {"pattern": "alfa", "source": "pagina-1"})
    assert not satisfies(chunk("texto alfa", "x/outra/y"), {"pattern": "alfa", "source": "pagina-1"})
    assert not satisfies(chunk("sem nada"), {"pattern": "alfa"})
    assert satisfies(chunk("alfa\nbeta"), {"pattern": "alfa.beta"})  # DOTALL: atravessa quebra de linha


def test_facts_met_uses_any_alternative():
    assert facts_met(chunk("alfa beta"), FACTS) == {0}          # 2ª alternativa, sem restrição de fonte
    assert facts_met(chunk("gama"), FACTS) == {1}
    assert facts_met(chunk("alfa gama", "pagina-1"), FACTS) == {0, 1}
    assert facts_met(chunk("nada"), FACTS) == set()


def test_corpus_support_counts_chunks_and_detects_gaps():
    corpus = [chunk("alfa beta"), chunk("gama"), chunk("nada")]
    assert corpus_support(corpus, FACTS) == 2
    assert corpus_support([chunk("nada")], FACTS) == 0


# ---------- métricas por pergunta ----------

def test_evaluate_ranks_and_hits():
    ranked = [chunk("nada"), chunk("gama"), chunk("alfa beta")]
    r = evaluate(ranked, FACTS, ks=(1, 2, 3))
    assert r["first_rank"] == 2 and r["rr"] == pytest.approx(0.5)
    assert (r["hit@1"], r["hit@2"], r["hit@3"]) == (False, True, True)
    assert (r["recall@1"], r["recall@2"], r["recall@3"]) == (0.0, 0.5, 1.0)  # só no 3º os dois fatos aparecem


def test_evaluate_no_relevant_chunk():
    r = evaluate([chunk("nada"), chunk("nada")], FACTS, ks=(1, 10))
    assert r["first_rank"] is None and r["rr"] == 0.0 and not r["hit@10"] and r["recall@10"] == 0.0


def test_evaluate_with_fewer_chunks_than_k():
    assert evaluate([chunk("gama")], FACTS, ks=(10,))["hit@10"] is True
    assert evaluate([], FACTS, ks=(1,))["first_rank"] is None


# ---------- intervalo de Wilson ----------

@pytest.mark.parametrize("k, n, low, high", [
    (5, 10, 0.2366, 0.7634),   # valores de referência do intervalo de Wilson a 95%
    (0, 10, 0.0, 0.2775),
    (10, 10, 0.7225, 1.0),
])
def test_wilson_interval_reference_values(k, n, low, high):
    got_low, got_high = wilson_interval(k, n)
    assert got_low == pytest.approx(low, abs=1e-3) and got_high == pytest.approx(high, abs=1e-3)


def test_wilson_interval_empty_and_bounds():
    assert wilson_interval(0, 0) == (None, None)
    low, high = wilson_interval(3, 7)
    assert 0 <= low < 3 / 7 < high <= 1


# ---------- agregação ----------

def result(in_corpus, first):
    return {"in_corpus": in_corpus, **evaluate([chunk("nada")] * (first - 1) + [chunk("gama")] if first else [],
                                                [FACTS[1]], ks=(1, 4))}


def test_aggregate_excludes_gaps_from_rates():
    agg = aggregate([result(2, 1), result(2, 3), result(2, None), result(0, None)], ks=(1, 4))
    assert agg["n"] == 3 and agg["gaps"] == 1
    assert agg["hit@1"]["hits"] == 1 and agg["hit@4"]["hits"] == 2
    assert agg["hit@4"]["rate"] == pytest.approx(2 / 3)
    assert agg["mrr"] == pytest.approx((1 + 1 / 3 + 0) / 3)
    assert agg["hit@4"]["low"] < agg["hit@4"]["rate"] < agg["hit@4"]["high"]


def test_aggregate_with_only_gaps():
    assert aggregate([result(0, None)]) == {"n": 0, "gaps": 1}


# ---------- gabarito ----------

def test_gold_is_well_formed():
    gold = load_gold()
    assert len(gold) >= 10
    assert len({g["question"] for g in gold}) == len(gold)
    for g in gold:
        assert g["collection"] in ("isaric", "sinan", "both")
        assert g["facts"] and g["note"]
        for fact in g["facts"]:
            assert fact["id"] and fact["any"]
            for alt in fact["any"]:
                re.compile(alt["pattern"])  # regex válida


def test_gold_questions_are_the_ones_used_in_test_isaac():
    source = (Path(__file__).resolve().parent / "test_isaac.py").read_text(encoding="utf-8")
    missing = [g["question"] for g in load_gold() if g["question"] not in source]
    assert not missing, f"perguntas do gabarito que não existem em test_isaac.py: {missing}"


def test_gold_known_misses_are_documented():
    for g in load_gold():
        if "known_miss" in g:
            assert len(g["known_miss"]) > 20  # motivo escrito, não um flag solto


# ---------- resumo em linha de comando ----------

def test_metrics_summary_retrieval_mode(tmp_path, monkeypatch, capsys):
    import csv

    fields = ["run_id", "timestamp", "question", "collection", "in_corpus", "first_rank", "rr"] + \
        [f"{m}@{k}" for m in ("hit", "recall") for k in re_.KS] + ["top_sources"]
    rows = [  # uma acertada no 1º lugar, uma achada só no 10º e uma lacuna da base
        {"question": "achada", "in_corpus": 3, "first_rank": 1, "rr": 1.0,
         **{f"hit@{k}": True for k in re_.KS}, **{f"recall@{k}": 1.0 for k in re_.KS}},
        {"question": "tarde", "in_corpus": 2, "first_rank": 10, "rr": 0.1,
         **{f"hit@{k}": k >= 10 for k in re_.KS}, **{f"recall@{k}": float(k >= 10) for k in re_.KS}},
        {"question": "lacuna", "in_corpus": 0, "first_rank": "", "rr": 0.0,
         **{f"hit@{k}": False for k in re_.KS}, **{f"recall@{k}": 0.0 for k in re_.KS}},
    ]
    with open(tmp_path / "retrieval_report.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, delimiter=";")
        w.writeheader()
        for r in rows:
            w.writerow({"run_id": "r1", **r})
    monkeypatch.chdir(tmp_path)
    metrics_summary.retrieval_summary()
    out = capsys.readouterr().out
    assert "lacuna" in out and "respondíveis a partir da base: 2; lacunas: 1" in out
    assert "Hit@10 100% (2/2" in out and "Hit@1  50% (1/2" in out  # a lacuna não entra na taxa
    assert "MRR   0.55" in out
