"""Métricas de busca (retrieval) do Isaac, sem LLM: o buscador trouxe o trecho que contém a resposta?

Método (detalhes e referências em Notion (Avaliação do Isaac)):
  * Gabarito por evidência (avaliacao/retrieval_gold.json): para cada pergunta, os *fatos* necessários para
    respondê-la; cada fato é satisfeito por qualquer trecho que case com um dos padrões dele
    (regex no texto, mais, se houver, um pedaço da URL de origem). Os padrões foram escritos lendo
    o corpus, não olhando o que o buscador devolve; assim o gabarito não depende do que está sendo medido.
  * Cada trecho recuperado é relevante se satisfaz algum fato. Com a lista ordenada de trechos:
      - Hit@k: pelo menos um trecho relevante entre os k primeiros (taxa de acerto);
      - MRR: média de 1/posição do primeiro relevante (Voorhees, TREC-8 QA, 1999);
      - Recall de evidência@k: fração dos fatos cobertos pelos k primeiros trechos (análogo
        simples, sem LLM, do "context recall" do RAGAS).
  * Lacuna da base: se NENHUM trecho do corpus satisfaz os fatos, a pergunta não é respondível a
    partir da base. Isso é falha de dados, não de busca, e fica fora das taxas (mas é contada e listada).
  * Como são poucas perguntas, as taxas vêm com intervalo de confiança de Wilson (95%), que é o
    recomendado para proporções pequenas (Brown, Cai & DasGupta, 2001), e não com a aproximação normal.

Só biblioteca padrão: os testes offline usam trechos escritos à mão.
"""

import json
import math
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
GOLD_FILE = os.path.join(HERE, "retrieval_gold.json")
KS = (1, 3, 4, 10)  # 4 é o k do buscador do agente (get_retriever)


def load_gold(path=GOLD_FILE):
    """Lê o gabarito: lista de {question, collection, facts: [{id, any: [{pattern, source?}]}]}."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)["questions"]


def satisfies(chunk, alternative):
    """True se o trecho {'text', 'source'} casa com a alternativa {pattern, source?} de um fato."""
    if "source" in alternative and alternative["source"] not in chunk.get("source", ""):
        return False
    return re.search(alternative["pattern"], chunk["text"], re.IGNORECASE | re.DOTALL) is not None


def facts_met(chunk, facts):
    """Índices dos fatos que este trecho satisfaz."""
    return {i for i, fact in enumerate(facts) if any(satisfies(chunk, alt) for alt in fact["any"])}


def corpus_support(corpus, facts):
    """Quantos trechos do corpus satisfazem algum fato (0 = lacuna da base)."""
    return sum(bool(facts_met(c, facts)) for c in corpus)


def evaluate(ranked, facts, ks=KS):
    """Métricas de UMA pergunta sobre os trechos recuperados, do 1º ao último.

    Devolve first_rank (posição, a partir de 1, do primeiro relevante; None se nenhum),
    rr (1/first_rank ou 0), hit@k e recall@k para cada k.
    """
    met = [facts_met(c, facts) for c in ranked]
    first = next((i + 1 for i, m in enumerate(met) if m), None)
    out = {"first_rank": first, "rr": 1 / first if first else 0.0}
    for k in ks:
        covered = set().union(*met[:k]) if met[:k] else set()
        out[f"hit@{k}"] = bool(first and first <= k)
        out[f"recall@{k}"] = len(covered) / len(facts) if facts else 0.0
    return out


def wilson_interval(successes, n, z=1.96):
    """Intervalo de confiança de Wilson (95% por padrão) para uma proporção; (None, None) se n=0."""
    if n == 0:
        return None, None
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def aggregate(results, ks=KS):
    """Resumo das perguntas respondíveis a partir da base (as lacunas ficam de fora).

    results: lista de {'in_corpus': int, **evaluate(...)}. Devolve n, lacunas e, por k, a taxa de
    acerto com intervalo de Wilson e o recall médio de evidência; mais o MRR.
    """
    answerable = [r for r in results if r["in_corpus"] > 0]
    out = {"n": len(answerable), "gaps": len(results) - len(answerable)}
    if not answerable:
        return out
    out["mrr"] = sum(r["rr"] for r in answerable) / len(answerable)
    for k in ks:
        hits = sum(r[f"hit@{k}"] for r in answerable)
        low, high = wilson_interval(hits, len(answerable))
        out[f"hit@{k}"] = {"rate": hits / len(answerable), "hits": hits, "low": low, "high": high}
        out[f"recall@{k}"] = sum(r[f"recall@{k}"] for r in answerable) / len(answerable)
    return out
