"""Testes offline do agente e do guardrail (sem Ollama, Groq, Qdrant nem modelos de embedding).

Cobrem: isolamento entre perguntas simultâneas (modelo e buscadores falsos), escolha do modelo por
ambiente, decisão do guardrail híbrido (votos e limiar de similaridade), as três estratégias e o
benchmark de guardrails. Rodar da raiz do projeto:  pytest tests -m offline
"""

import csv
import re
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

import pytest
from langchain.agents.middleware import AgentMiddleware
from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

import agentN
import guardrail
from avaliacao import guardrail_benchmarks as gb
from avaliacao import metrics_summary
from guardrail import HybridTopicGuardrail, LLMTopicGuardrail, NLPTopicGuardrail

pytestmark = pytest.mark.offline  # roda sem Ollama, Groq nem Qdrant (pytest -m offline)


# =====================================================================================
# Agente: estado por pergunta e modelo por ambiente
# =====================================================================================

class ScriptedModel(BaseChatModel):
    """Modelo falso: primeiro chama sinan_knowledge, depois responde citando a pergunta."""

    @property
    def _llm_type(self):
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        question = next(m.content for m in reversed(messages) if isinstance(m, HumanMessage))
        if isinstance(messages[-1], ToolMessage):
            msg = AIMessage(content=f"Resposta para: {question}")
        else:
            time.sleep(0.05)  # alarga a janela em que perguntas simultâneas poderiam se misturar
            call = {"name": "sinan_knowledge", "args": {"query": "dengue symptoms"}, "id": str(uuid.uuid4())}
            msg = AIMessage(content="", tool_calls=[call])
        return ChatResult(generations=[ChatGeneration(message=msg)])


class FakeRetriever:
    """Buscador falso: o trecho devolvido carrega o texto buscado, para rastrear de onde veio."""

    def invoke(self, query):
        slug = re.sub(r"\W+", "-", query.lower()).strip("-")
        return [Document(page_content=f"trecho sobre {query}", metadata={"source": f"https://x.org/{slug}", "title": query})]


def make_agent():
    tools = agentN.make_tools(FakeRetriever(), FakeRetriever())
    return agentN.get_isaac_agent(llm=ScriptedModel(), tools=tools, topic_guardrail=AgentMiddleware())


def test_single_question_collects_sources():
    answer, meta = make_agent()("dengue question", session_id="s1", with_meta=True)
    assert "Resposta para: dengue question" in answer
    assert "https://x.org/dengue-question" in meta["retrieved_urls"]
    assert meta["tools_used"] == {"sinan_knowledge"}
    assert "\n\nSources:\n" in answer


def test_concurrent_questions_do_not_mix_sources():
    isaac = make_agent()
    questions = [f"dengue question number {i}" for i in range(8)]

    def ask(q):
        return q, isaac(q, session_id=q, with_meta=True)

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(ask, questions))

    for q, (answer, meta) in results:
        own = "https://x.org/" + re.sub(r"\W+", "-", q.lower())
        assert f"Resposta para: {q}" in answer
        assert own in meta["retrieved_urls"], "a pergunta perdeu as próprias fontes"
        # só a URL da própria pergunta e a da query curta do modelo (igual para todas)
        assert set(meta["retrieved_urls"]) <= {own, "https://x.org/dengue-symptoms"}
        assert all("question-number" not in c or q in c for c in meta["retrieved_chunks"])


# ---------- modelo por ambiente ----------

def test_provider_defaults_to_ollama(monkeypatch):
    monkeypatch.delenv("ISAAC_LLM_PROVIDER", raising=False)
    monkeypatch.setenv("ISAAC_OLLAMA_MODEL", "modelo-local")
    assert agentN.get_llm().model == "modelo-local"


def test_unknown_provider_is_rejected(monkeypatch):
    monkeypatch.setenv("ISAAC_LLM_PROVIDER", "inexistente")
    with pytest.raises(ValueError, match="ISAAC_LLM_PROVIDER"):
        agentN.get_llm()


# =====================================================================================
# Guardrail e benchmark de guardrails
# =====================================================================================

def neighbors(*pairs):
    """[(rótulo, similaridade)] -> resultado de similarity_search_with_score."""
    return [(Document(page_content="x", metadata={"label": label}), score) for label, score in pairs]


class FakeStore:
    """Índice falso: devolve sempre os vizinhos combinados, e guarda o que foi buscado."""

    def __init__(self, results):
        self.results = results
        self.queries = []

    def similarity_search_with_score(self, text, k=3):
        self.queries.append((text, k))
        return self.results[:k]


class FakeLLM:
    """LLM falso: responde sempre `answer`, contando as chamadas."""

    def __init__(self, answer):
        self.answer = answer
        self.calls = 0

    def invoke(self, messages):
        self.calls += 1
        return AIMessage(content=self.answer)


def state(text="pergunta"):
    return {"messages": [HumanMessage(content=text)]}


# ---------- decisão do híbrido ----------

@pytest.mark.parametrize("pairs, expected", [
    ([("OFF_TOPIC", 0.9), ("OFF_TOPIC", 0.8), ("OFF_TOPIC", 0.7)], "block"),
    ([("ON_TOPIC", 0.9), ("ON_TOPIC", 0.8), ("ON_TOPIC", 0.7)], "pass"),
    ([("ON_TOPIC", 0.9), ("OFF_TOPIC", 0.8), ("ON_TOPIC", 0.7)], "llm"),   # votos divergentes
    ([("OFF_TOPIC", 0.4), ("OFF_TOPIC", 0.3), ("OFF_TOPIC", 0.3)], "llm"),  # unânime, mas longe de tudo
    ([("ON_TOPIC", 0.45), ("ON_TOPIC", 0.4), ("ON_TOPIC", 0.4)], "llm"),
    ([("ON_TOPIC", 0.5), ("ON_TOPIC", 0.2), ("ON_TOPIC", 0.1)], "pass"),    # só o melhor vizinho conta
])
def test_decide(pairs, expected):
    guard = HybridTopicGuardrail(FakeStore([]), FakeLLM("ON_TOPIC"), min_similarity=0.5)
    assert guard.decide(neighbors(*pairs)) == expected


def test_decide_without_neighbors_blocks():
    assert HybridTopicGuardrail(FakeStore([]), FakeLLM("")).decide([]) == "block"


def test_min_similarity_zero_disables_the_cutoff():
    guard = HybridTopicGuardrail(FakeStore([]), FakeLLM(""), min_similarity=0)
    assert guard.decide(neighbors(("OFF_TOPIC", 0.01), ("OFF_TOPIC", 0.01), ("OFF_TOPIC", 0.01))) == "block"


def test_min_similarity_comes_from_environment(monkeypatch):
    monkeypatch.setattr(guardrail, "DEFAULT_MIN_SIMILARITY", 0.9)
    guard = HybridTopicGuardrail(FakeStore([]), FakeLLM(""))
    assert guard.min_similarity == 0.9


# ---------- before_agent ----------

def test_hybrid_blocks_clear_off_topic_without_calling_llm():
    llm = FakeLLM("ON_TOPIC")
    guard = HybridTopicGuardrail(FakeStore(neighbors(("OFF_TOPIC", 0.9), ("OFF_TOPIC", 0.9), ("OFF_TOPIC", 0.9))), llm)
    out = guard.before_agent(state(), None)
    assert out["messages"][0].content == guardrail.BLOCK_MESSAGE and out["jump_to"] == "end"
    assert llm.calls == 0 and guard.llm_calls == 0


def test_hybrid_low_similarity_goes_to_llm_and_follows_it():
    store = FakeStore(neighbors(("ON_TOPIC", 0.3), ("ON_TOPIC", 0.3), ("ON_TOPIC", 0.3)))
    blocked = HybridTopicGuardrail(store, FakeLLM("OFF_TOPIC"))
    assert blocked.before_agent(state(), None) is not None and blocked.llm_calls == 1
    passed = HybridTopicGuardrail(store, FakeLLM("ON_TOPIC"))
    assert passed.before_agent(state(), None) is None and passed.llm_calls == 1


def test_hybrid_accepts_llm_answer_with_punctuation():
    store = FakeStore(neighbors(("ON_TOPIC", 0.9), ("OFF_TOPIC", 0.9), ("ON_TOPIC", 0.9)))
    guard = HybridTopicGuardrail(store, FakeLLM("  off_topic.\n"))
    assert guard.before_agent(state(), None) is not None


@pytest.mark.parametrize("guard", [
    HybridTopicGuardrail(FakeStore([]), FakeLLM("OFF_TOPIC")),
    NLPTopicGuardrail(FakeStore([])),
    LLMTopicGuardrail(FakeLLM("OFF_TOPIC")),
])
def test_only_user_messages_are_checked(guard):
    assert guard.before_agent({"messages": []}, None) is None
    assert guard.before_agent({"messages": [AIMessage(content="oi")]}, None) is None


def test_nlp_follows_nearest_example():
    off = NLPTopicGuardrail(FakeStore(neighbors(("OFF_TOPIC", 0.2), ("ON_TOPIC", 0.1))))
    assert off.before_agent(state(), None) is not None
    on = NLPTopicGuardrail(FakeStore(neighbors(("ON_TOPIC", 0.2), ("OFF_TOPIC", 0.1))))
    assert on.before_agent(state(), None) is None
    assert NLPTopicGuardrail(FakeStore([])).before_agent(state(), None) is not None


def test_llm_guardrail_uses_same_parsing_as_hybrid():
    # antes só aceitava a resposta exatamente "OFF_TOPIC"; agora tolera pontuação como o híbrido
    guard = LLMTopicGuardrail(FakeLLM("OFF_TOPIC."))
    assert guard.before_agent(state(), None) is not None and guard.llm_calls == 1
    assert LLMTopicGuardrail(FakeLLM("ON_TOPIC")).before_agent(state(), None) is None


# ---------- conjunto de avaliação ----------

def test_eval_cases_are_valid_and_balanced():
    cases = gb.load_cases()
    assert len(cases) >= 40
    assert {c["label"] for c in cases} == {"ON_TOPIC", "OFF_TOPIC"}
    assert all(c["text"].strip() and c["category"] for c in cases)
    assert len({c["text"] for c in cases}) == len(cases), "pergunta repetida no conjunto de avaliação"
    labels = [c["label"] for c in cases]
    assert 0.25 < labels.count("OFF_TOPIC") / len(labels) < 0.75


def test_eval_cases_do_not_leak_from_training_examples():
    train = {e.page_content.strip().lower() for e in guardrail.load_topic_examples()}
    leaked = [c["text"] for c in gb.load_cases() if c["text"].strip().lower() in train]
    assert not leaked, f"perguntas de avaliação que também são de treino: {leaked}"


# ---------- benchmark ----------

def test_run_case_records_prediction_and_llm_use():
    guard = HybridTopicGuardrail(FakeStore(neighbors(("ON_TOPIC", 0.2), ("ON_TOPIC", 0.2), ("ON_TOPIC", 0.2))),
                                 FakeLLM("OFF_TOPIC"))
    row = gb.run_case(guard, {"text": "pergunta", "label": "OFF_TOPIC", "category": "x"})
    assert row["predicted"] == "OFF_TOPIC" and row["correct"] and row["llm_called"]


def test_run_case_survives_llm_error():
    class Broken:
        def invoke(self, messages):
            raise ConnectionError("ollama fora do ar")

    row = gb.run_case(LLMTopicGuardrail(Broken()), {"text": "q", "label": "ON_TOPIC", "category": "x"})
    assert row["predicted"].startswith("ERRO") and row["correct"] is False


def test_build_strategies():
    store = FakeStore([])
    assert list(gb.build_strategies(store, None)) == ["nlp"]
    all_ = gb.build_strategies(store, FakeLLM(""))
    assert list(all_) == ["nlp", "llm", "hybrid-sem-corte", "hybrid"]
    assert all_["hybrid-sem-corte"].min_similarity == 0


def row(strategy, expected, predicted, latency=1.0, llm=False, model="m"):
    return {"strategy": strategy, "model": model, "expected": expected, "predicted": predicted,
            "correct": expected == predicted, "latency_s": latency, "llm_called": llm}


def test_summarize_metrics():
    rows = [
        row("hybrid", "OFF_TOPIC", "OFF_TOPIC", 1.0, True),
        row("hybrid", "OFF_TOPIC", "ON_TOPIC", 3.0, True),
        row("hybrid", "ON_TOPIC", "ON_TOPIC", 0.0, False),
        row("hybrid", "ON_TOPIC", "ERRO: ConnectionError", 0.0, False),
        row("nlp", "OFF_TOPIC", "OFF_TOPIC", 0.1),
    ]
    by = {s["strategy"]: s for s in gb.summarize(rows)}
    h = by["hybrid"]
    assert h["n"] == 4 and h["accuracy"] == 0.5
    assert h["off_recall"] == 0.5 and h["on_recall"] == 0.5
    assert h["llm_rate"] == 0.5 and h["latency_s"] == pytest.approx(1.0) and h["errors"] == 1
    assert by["nlp"]["on_recall"] is None  # não havia perguntas ON_TOPIC


def test_metrics_summary_guardrail_mode(tmp_path, monkeypatch, capsys):
    with open(tmp_path / "guardrail_results.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=gb.RESULT_FIELDS, delimiter=";")
        w.writeheader()
        for i, (pred, ok_llm) in enumerate([("OFF_TOPIC", True), ("ON_TOPIC", False)], start=1):
            r = row("hybrid", "OFF_TOPIC", pred, 0.5, ok_llm, model="mm")
            w.writerow({**r, "run_id": "20261129-100000", "idx": i, "category": "off_general", "text": f"texto {i}"})
    monkeypatch.chdir(tmp_path)
    metrics_summary.guardrail_summary()
    out = capsys.readouterr().out
    assert "hybrid" in out and "50%" in out
    assert "texto 2" in out and "texto 1" not in out  # só o erro é listado
