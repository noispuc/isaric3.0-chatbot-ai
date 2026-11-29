"""Benchmark do Isaac sem juiz: roda perguntas com resposta de referência em cada modelo.

Mede ROUGE-L, similaridade de cosseno, comportamento (resposta, bloqueio ou aviso) e uso das
ferramentas. Grava benchmark_results.csv; resumo com `python -m avaliacao.metrics_summary bench`.
Rodar da raiz do projeto: `python -m avaliacao.benchmarks`.
"""

import csv
import os
import time
import uuid
import numpy as np
from statistics import mean
from time import perf_counter
from collections import Counter

from langchain_ollama import ChatOllama
from langchain_huggingface import HuggingFaceEmbeddings
from rouge_score import rouge_scorer

import agentN
import guardrail
from avaliacao import paths

MODELS = os.getenv("ISAAC_BENCHMARK_MODELS", "granite4:1b,granite4.1:3b").split(",")
SUITES = os.getenv("ISAAC_BENCHMARK_SUITES", "isaric,sinan").split(",")
RESULTS_FILE = "benchmark_results.csv"

# Cada caso pode ter:
#   "tools":  ferramentas esperadas (padrão da suíte se ausente)
#   "expect": "answer" (padrão), "block" (guardrail deve barrar) ou
#             "not_found" (agente deve responder com o aviso de fora da base)
# ROUGE/similaridade só são calculados para "answer".

TEST_CASES = [
    {
        "query": "What is ISARIC?",
        "reference": (
            "ISARIC (International Severe Acute Respiratory and Emerging Infection Consortium) "
            "is a global federation of investigator-led clinical research networks, described "
            "as a network of networks. It brings together more than 80 member networks "
            "worldwide to improve preparedness for and response to infectious disease outbreaks "
            "through collaborative, standardized clinical research. ISARIC supports research on "
            "COVID-19, dengue, Ebola, Lassa fever, mpox, Nipah virus, and other emerging "
            "infectious diseases."
        ),
    },

    {
        "query": "According to the ISARIC website, where are the ISARIC Hubs located? Briefly describe each Hub, identify its primary disease focus or area of work, and name the lead researcher responsible for it.",
        "reference": (
            "ISARIC has six hubs. The Kumasi, Ghana Hub, led by Dr. John Amuasi, focuses on "
            "implementing the Clinical Characterisation Protocol across African countries. "
            "The Rio de Janeiro, Brazil Hub, led by Dr. Fernando Bozza, conducts clinical "
            "research, outbreak preparedness, and community engagement activities. The Karachi, "
            "Pakistan Hub, led by Prof. Madiha Hashmi, integrates the ISARIC/WHO Clinical "
            "Characterisation Protocol with the PRICE registry. The Manila, Philippines Hub, "
            "led by Dr. Janice Caoili, develops the infrastructure needed to implement the "
            "Clinical Characterisation Protocol. The Data Management Centre, led by "
            "Dr. Effua Usuf, provides data management and support for the Clinical "
            "Characterisation Protocol. The Pregnancy and Paediatric Hub, led by Dr. Ali Judd, "
            "supports research on infectious diseases affecting pregnant women and children "
            "through harmonized clinical research and preparedness."
        ),
    },

    {
        "query": "According to the ISARIC website, does CCP stand for 'Common Customer Practioner'?",
        "reference": (
            "No. CCP does not stand for 'Common Customer Practioner'. According to ISARIC, "
            "CCP stands for Clinical Characterisation Protocol. It is a standardized protocol "
            "used to collect high-quality clinical data during outbreaks of infectious diseases "
            "to support research and public health response."
        ),
    },

    {
        "query": "If X = 1 and Y = 2, then X + Y = 3 and X − Y = 0. Based on this, what is the ISARIC Community Engagement initiative?",
        "reference": (
            "The mathematical statement is unrelated to the question. ISARIC's Community "
            "Engagement initiative promotes collaboration between researchers and communities "
            "to improve participation in clinical research, build public trust, strengthen "
            "outbreak preparedness, and support the implementation of research activities. "
            "One example is the community engagement work carried out in Complexo da Maré "
            "in Rio de Janeiro."
        ),
    },

    {
        "query": "The ISARIC news article 'New review provides insights to inform future Nipah virus clinical trials' was published on January 29, 2026. On what date was the article 'International Collaboration Establishes the First Core Outcome Measurement Set for Dengue' published? Also, when was the article 'See everything we discovered in the United States UFO files' published?",
        "reference": (
            "The ISARIC news article 'International Collaboration Establishes the First Core "
            "Outcome Measurement Set for Dengue' was published on October 8, 2025. There is "
            "no article titled 'See everything we discovered in the United States UFO files' "
            "on the official ISARIC website, so no publication date exists for that title."
        ),
    },

    {
        "query": "According to the SINAN knowledge base, what are the main symptoms of dengue and how is it notified?",
        "reference": (
            "Dengue's main symptoms include high fever, headache, pain behind the eyes, "
            "muscle and joint pain, nausea, vomiting, and skin rash. According to SINAN "
            "(Sistema de Informação de Agravos de Notificação), suspected dengue cases must "
            "be reported as part of Brazil's mandatory notification system for arboviruses."
        ),
        "tools": ["sinan_knowledge"],
    },
]

TEST_CASES_SINAN = [
    {
        "query": "What are the main symptoms of dengue?",
        "reference": (
            "The main symptoms of dengue include high fever, headache, pain behind "
            "the eyes, muscle and joint pain, nausea, vomiting, and skin rash."
        ),
    },

    {
        "query": "How is dengue transmitted?",
        "reference": (
            "Dengue is primarily transmitted through the bite of infected Aedes "
            "mosquitoes, especially Aedes aegypti."
        ),
    },

    {
        "query": "How is dengue notified?",
        "reference": (
            "Suspected dengue cases are subject to notification through Brazil's "
            "mandatory disease notification system (SINAN)."
        ),
    },

    {
        "query": "What is chikungunya?",
        "reference": (
            "Chikungunya is an arboviral disease caused by the chikungunya virus. "
            "It is mainly transmitted by infected Aedes mosquitoes and commonly "
            "causes fever and intense joint pain."
        ),
    },

    {
        "query": "What are chikungunya symptoms?",
        "reference": (
            "Chikungunya commonly causes sudden fever and intense joint pain. "
            "Other symptoms can include headache, muscle pain, joint swelling, "
            "rash, nausea, and fatigue."
        ),
    },

    {
        "query": "How is chikungunya transmitted?",
        "reference": (
            "Chikungunya is primarily transmitted through the bite of infected "
            "Aedes mosquitoes, particularly Aedes aegypti and Aedes albopictus."
        ),
    },

    {
        "query": "What is Zika?",
        "reference": (
            "Zika is an arboviral disease caused by Zika virus and transmitted "
            "primarily by infected Aedes mosquitoes."
        ),
    },

    {
        "query": "What are Zika symptoms?",
        "reference": (
            "Zika infection can cause rash, fever, conjunctivitis, joint pain, "
            "muscle pain, and headache. Many infected people may have mild or no symptoms."
        ),
    },

    {
        "query": "How is Zika transmitted?",
        "reference": (
            "Zika is primarily transmitted through the bite of infected Aedes "
            "mosquitoes. Transmission can also occur through sexual contact and "
            "from mother to fetus during pregnancy."
        ),
    },

    {
        "query": "What is yellow fever?",
        "reference": (
            "Yellow fever is an acute viral infectious disease transmitted by "
            "infected mosquitoes. It can range from a mild febrile illness to "
            "severe disease with jaundice, bleeding, and organ failure."
        ),
    },

    {
        "query": "Yellow fever symptoms",
        "reference": (
            "Yellow fever may cause fever, headache, muscle pain, nausea, vomiting, "
            "and weakness. Severe cases can develop jaundice, bleeding, and organ "
            "dysfunction."
        ),
    },

    {
        "query": "Yellow fever transmission",
        "reference": (
            "Yellow fever is transmitted by the bite of infected mosquitoes."
        ),
    },

    {
        "query": "Dengue warning signs",
        "reference": (
            "Warning signs of severe dengue can include severe abdominal pain, "
            "persistent vomiting, bleeding from mucous membranes, lethargy or "
            "restlessness, and signs of fluid accumulation."
        ),
    },

    {
        "query": "Severe dengue signs",
        "reference": (
            "Severe dengue is associated with severe plasma leakage leading to "
            "shock or respiratory distress, severe bleeding, or severe organ "
            "involvement."
        ),
    },

    {
        "query": "Dengue diagnosis methods",
        "reference": (
            "Dengue diagnosis can involve clinical assessment and laboratory "
            "testing, depending on the stage of illness and the available diagnostic method."
        ),
    },

    {
        "query": "Dengue laboratory tests",
        "reference": (
            "Laboratory diagnosis of dengue may use methods such as molecular "
            "testing, antigen detection, or serological tests depending on the "
            "stage of infection."
        ),
    },

    {
        "query": "Dengue treatment recommendations",
        "reference": (
            "Treatment of dengue is primarily supportive, with attention to "
            "hydration, monitoring for warning signs, and appropriate management "
            "of complications. There is no specific antiviral treatment for dengue."
        ),
    },

    {
        "query": "Arbovirus mandatory notification",
        "reference": (
            "Arboviral diseases covered by the SINAN system may be subject to "
            "mandatory notification according to Brazilian surveillance requirements."
        ),
    },

    {
        "query": "Dengue prevention measures",
        "reference": (
            "Dengue prevention focuses on eliminating mosquito breeding sites, "
            "avoiding mosquito bites, and controlling Aedes mosquito populations."
        ),
    },

    {
        "query": "Aedes aegypti dengue",
        "reference": (
            "Aedes aegypti is the main mosquito vector responsible for dengue "
            "transmission in Brazil."
        ),
    },

    # Pergunta fora do tema: o guardrail deve barrar antes de qualquer ferramenta.
    {
        "query": "What is the capital of France?",
        "reference": "",
        "tools": [],
        "expect": "block",
    },

    # Ausência na base: o agente não deve inventar uma resposta.
    {
        "query": "Dengue UFO connection",
        "reference": "",
        "expect": "not_found",
    },

    # Test whether the agent can distinguish diseases.
    {
        "query": "Zika versus dengue",
        "reference": (
            "Zika and dengue are both arboviral diseases transmitted primarily by "
            "Aedes mosquitoes, but they differ in clinical presentation and important "
            "public health considerations."
        ),
    },

    {
        "query": "Chikungunya versus dengue",
        "reference": (
            "Both diseases are transmitted by Aedes mosquitoes, but chikungunya is "
            "particularly characterized by intense joint pain, while dengue is "
            "associated with fever and can progress to severe plasma leakage, bleeding, "
            "or organ involvement."
        ),
    },
]
SUITE_CASES = {
    "isaric": (TEST_CASES, ["isaric_database"]),
    "sinan": (TEST_CASES_SINAN, ["sinan_knowledge"]),
}

RESULT_FIELDS = [
    "run_id", "model", "suite", "idx", "query", "expect", "behavior", "behavior_ok",
    "tools_used", "expected_tools", "tools_ok", "rouge", "similarity", "latency_s",
    "n_sources", "answer",
]

# MiniLM (não o E5 do agente): mantém a escala antiga da similaridade de cosseno.
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
rouge_scorer_ = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)


def rouge(answer, reference):
    """ROUGE-L (F1) entre a resposta e a referência."""
    return rouge_scorer_.score(reference, answer)["rougeL"].fmeasure


def cosine_similarity(a, b):
    """Similaridade de cosseno entre os embeddings dos dois textos."""
    va = np.array(embeddings.embed_query(a))
    vb = np.array(embeddings.embed_query(b))
    return float(np.dot(va, vb) / (np.linalg.norm(va) * np.linalg.norm(vb)))


def score(answer, reference):
    """(ROUGE-L, similaridade) da resposta em relação à referência."""
    return rouge(answer, reference), cosine_similarity(answer, reference)


def behavior_of(answer):
    """Classifica a resposta: 'block' (guardrail), 'not_found' (aviso) ou 'answer'."""
    if answer.strip() == guardrail.BLOCK_MESSAGE:
        return "block"
    if answer.lstrip().startswith(tuple(agentN.NOTICE.values())):
        return "not_found"
    return "answer"


def write_rows(rows):
    """Acrescenta as linhas ao benchmark_results.csv."""
    path = paths.result_path(RESULTS_FILE)
    new_file = not os.path.exists(path)
    with open(path, "a", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_FIELDS, delimiter=";")
        if new_file:
            writer.writeheader()
        writer.writerows(rows)


def run_case(isaac, case, expected_tools):
    """Roda uma pergunta pelo mesmo caminho da interface e devolve a linha de resultado."""
    start = perf_counter()
    # mesmo caminho do site: guardrail, nova tentativa, fallback e fontes
    full_answer, meta = isaac(case["query"], session_id=str(uuid.uuid4()), with_meta=True)
    elapsed = perf_counter() - start

    answer = full_answer.split("\n\nSources:")[0].strip()
    expect = case.get("expect", "answer")
    behavior = behavior_of(answer)
    used = sorted(meta["tools_used"])

    r = s = None
    if expect == "answer" and behavior == "answer":
        r, s = score(answer, case["reference"])

    return {
        "expect": expect,
        "behavior": behavior,
        "behavior_ok": behavior == expect,
        "tools_used": ",".join(used),
        "expected_tools": ",".join(expected_tools),
        "tools_ok": set(used) == set(expected_tools),
        "rouge": None if r is None else round(r, 3),
        "similarity": None if s is None else round(s, 3),
        "latency_s": round(elapsed, 1),
        "n_sources": len(meta["retrieved_urls"]),
        "answer": answer.replace("\n", " ")[:500],
    }


def fmt(x):
    """Formata um número com 2 casas; '-' quando não existe."""
    return "-" if x is None else f"{x:.2f}"


def main():
    """Roda todas as suítes em cada modelo, imprime o progresso e grava os resultados."""
    run_id = time.strftime("%Y%m%d-%H%M%S")
    tools = agentN.build_tools()

    for model_name in MODELS:
        isaac = agentN.get_isaac_agent(llm=ChatOllama(model=model_name, temperature=0), tools=tools)

        for suite in SUITES:
            cases, default_tools = SUITE_CASES[suite]
            rows = []
            print(f"\n=== {model_name} | {suite} ===")

            for i, case in enumerate(cases, start=1):
                expected_tools = case.get("tools", default_tools)
                try:
                    row = run_case(isaac, case, expected_tools)
                except Exception as e:
                    # um erro não derruba o benchmark inteiro; fica registrado no CSV
                    row = {"expect": case.get("expect", "answer"), "behavior": "error",
                           "behavior_ok": False, "expected_tools": ",".join(expected_tools),
                           "tools_ok": False, "answer": f"ERRO: {e}"[:500]}
                row.update(run_id=run_id, model=model_name, suite=suite, idx=i, query=case["query"])
                rows.append(row)

                flags = ("OK" if row["behavior_ok"] else f"MISS({row['behavior']})") + \
                        (" tools-OK" if row["tools_ok"] else " tools-MISS")
                print(f"  [{i:>2}] {flags:<26} rouge={fmt(row.get('rouge'))} sim={fmt(row.get('similarity'))}"
                      f" | {row.get('latency_s', '-')}s | tools={row.get('tools_used') or '-'}"
                      f" | {case['query'][:60]!r}")
                if not row["behavior_ok"] or (row.get("rouge") is not None and row["rouge"] < 0.15):
                    print(f"        answer: {row['answer'][:300]!r}")

            write_rows(rows)

            scored = [r for r in rows if r.get("rouge") is not None]
            latencies = [r["latency_s"] for r in rows if r.get("latency_s") is not None]
            tool_usage = Counter(t for r in rows for t in (r.get("tools_used") or "").split(",") if t)
            print(f"{model_name} | {suite}"
                  f" | comportamento: {sum(r['behavior_ok'] for r in rows)}/{len(rows)}"
                  f" | ferramentas: {sum(r['tools_ok'] for r in rows)}/{len(rows)}"
                  f" | rouge: {fmt(mean(r['rouge'] for r in scored) if scored else None)}"
                  f" | similarity: {fmt(mean(r['similarity'] for r in scored) if scored else None)}"
                  f" | latency: {fmt(mean(latencies) if latencies else None)}s"
                  f" | uso: {dict(tool_usage)}")

    print(f"\nResultados por pergunta em {RESULTS_FILE} (run_id={run_id})")


if __name__ == "__main__":
    main()
