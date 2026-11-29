"""Avaliação da BUSCA do Isaac, sem LLM e sem juiz (só embeddings + Qdrant): sem cota, rápida.

Para cada pergunta do gabarito (avaliacao/retrieval_gold.json) confere se algum trecho recuperado contém a
evidência da resposta. Separa o erro de busca (a evidência está na base e não veio) da lacuna da
base (nenhum trecho a contém). Método e referências: avaliacao/retrieval_eval.py e Notion (Avaliação do Isaac).

    pytest tests/test_retrieval.py -s        (feche o server.py antes: o Qdrant local só aceita um processo)

Grava retrieval_report.csv (uma linha por pergunta). Ambiente: RETRIEVAL_MIN_HIT10 e
RETRIEVAL_MIN_HIT4 (taxas mínimas das perguntas respondíveis; padrões na constante abaixo).
"""

import csv
import os
import time

import pytest
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

from agentN import get_embeddings
from avaliacao.paths import ROOT, result_path
from avaliacao.retrieval_eval import KS, aggregate, corpus_support, evaluate, load_gold

pytestmark = pytest.mark.retrieval

REPORT_FILE = result_path("retrieval_report.csv")
RUN_ID = time.strftime("%Y%m%d-%H%M%S")
COLLECTIONS = {"isaric": ["isaric_knowledge"], "sinan": ["sinan_knowledge"],
               "both": ["isaric_knowledge", "sinan_knowledge"]}
DEPTH = max(KS)  # trechos pedidos ao buscador por pergunta
# Taxas mínimas (perguntas respondíveis a partir da base). Guardas de regressão: veja Notion (Avaliação do Isaac).
MIN_HIT10 = float(os.getenv("RETRIEVAL_MIN_HIT10", "0.75"))
MIN_HIT4 = float(os.getenv("RETRIEVAL_MIN_HIT4", "0.5"))
REPORT_FIELDS = ["run_id", "timestamp", "question", "collection", "in_corpus", "first_rank", "rr"] + \
    [f"{m}@{k}" for m in ("hit", "recall") for k in KS] + ["top_sources"]

RESULTS = {}  # pergunta -> resultado, para o resumo final


@pytest.fixture(scope="module")
def kb():
    """Abre o Qdrant uma vez; devolve {coleção: (todos os trechos, buscador)}."""
    client = QdrantClient(path=str(ROOT / "qdrant_db"))
    embeddings = get_embeddings()
    out = {}
    for name in ("isaric_knowledge", "sinan_knowledge"):
        chunks, offset = [], None
        while True:  # todos os trechos: serve para saber o que a base consegue responder
            batch, offset = client.scroll(name, limit=500, offset=offset, with_payload=True)
            chunks += [{"text": p.payload.get("page_content", ""),
                        "source": (p.payload.get("metadata") or {}).get("source", "")} for p in batch]
            if offset is None:
                break
        out[name] = (chunks, QdrantVectorStore(client=client, collection_name=name, embedding=embeddings))
    yield out
    client.close()


def retrieve(kb, question, collection):
    """Trechos para a pergunta, do mais ao menos parecido.

    Com mais de uma coleção, intercala os resultados (1º de cada, 2º de cada...), como se as duas
    ferramentas do agente tivessem sido chamadas com a pergunta inteira.
    """
    names = COLLECTIONS[collection]
    per_store = DEPTH if len(names) == 1 else DEPTH // len(names)
    lists = [[{"text": d.page_content, "source": d.metadata.get("source", "")}
              for d in kb[n][1].similarity_search(question, k=per_store)] for n in names]
    return [c for group in zip(*lists) for c in group] if len(lists) > 1 else lists[0]


def write_row(row):
    """Acrescenta a linha ao retrieval_report.csv (';' e utf-8-sig, para abrir no Excel)."""
    new_file = not os.path.exists(REPORT_FILE)
    with open(REPORT_FILE, "a", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=REPORT_FIELDS, delimiter=";")
        if new_file:
            writer.writeheader()
        writer.writerow(row)


@pytest.mark.parametrize("item", load_gold(), ids=lambda g: g["question"][:40])
def test_evidence_is_retrieved(kb, item):
    """A evidência da resposta está entre os trechos recuperados? Lacuna da base não reprova."""
    question, facts = item["question"], item["facts"]
    corpus = [c for n in COLLECTIONS[item["collection"]] for c in kb[n][0]]
    in_corpus = corpus_support(corpus, facts)

    ranked = retrieve(kb, question, item["collection"])
    result = {"in_corpus": in_corpus, **evaluate(ranked, facts)}
    RESULTS[question] = result
    write_row({"run_id": RUN_ID, "timestamp": time.strftime("%Y-%m-%d %H:%M"), "question": question,
               "collection": item["collection"], "in_corpus": in_corpus,
               **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in result.items() if k != "in_corpus"},
               "top_sources": " | ".join(c["source"][-40:] for c in ranked[:4])})

    if in_corpus == 0:
        pytest.skip(f"lacuna da base: nenhum trecho contém a evidência ({item['note']})")
    found = result["hit@10"]
    if item.get("known_miss"):
        # falha já medida na linha de base: não deixa a suíte vermelha, mas avisa se passar a acertar
        if found:
            pytest.fail(f"XPASS: esta pergunta voltou a ser achada; tire 'known_miss' do gabarito ({item['known_miss']})",
                        pytrace=False)
        pytest.xfail(item["known_miss"])
    assert found, (
        f"a evidência existe em {in_corpus} trecho(s) da base, mas não está entre os {DEPTH} primeiros: "
        f"{[c['source'][-45:] for c in ranked[:4]]}")


def test_retrieval_summary():
    """Resumo das perguntas respondíveis: taxas de acerto com intervalo de Wilson, MRR e recall."""
    if len(RESULTS) < len(load_gold()):
        pytest.skip("resumo só com todas as perguntas do gabarito (não rode com -k)")
    agg = aggregate(list(RESULTS.values()))
    print(f"\nBUSCA: {agg['n']} perguntas respondíveis a partir da base; {agg['gaps']} lacuna(s) da base")
    for k in KS:
        h = agg[f"hit@{k}"]
        print(f"  Hit@{k:<2} {h['rate']:.0%} ({h['hits']}/{agg['n']}, IC95% {h['low']:.0%}–{h['high']:.0%})"
              f"   recall de evidência@{k}: {agg[f'recall@{k}']:.2f}")
    print(f"  MRR   {agg['mrr']:.2f}")
    assert agg["hit@10"]["rate"] >= MIN_HIT10, f"Hit@10 {agg['hit@10']['rate']:.0%} < {MIN_HIT10:.0%}"
    assert agg["hit@4"]["rate"] >= MIN_HIT4, f"Hit@4 {agg['hit@4']['rate']:.0%} < {MIN_HIT4:.0%}"
