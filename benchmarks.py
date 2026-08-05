import os
import numpy as np
from statistics import mean
from time import perf_counter

from langchain_core.messages import HumanMessage
from langchain.agents import create_agent
from langchain_ollama import ChatOllama
from langchain_huggingface import HuggingFaceEmbeddings
from rouge_score import rouge_scorer

import agentN

MODELS = os.getenv("ISAAC_BENCHMARK_MODELS", "granite4.1:3b,llama3.2:3b").split(",")
GUARDRAIL_MODEL = os.getenv("ISAAC_GUARDRAIL_MODEL", "llama3.2:3b")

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
        "expects_tool": True,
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
        "expects_tool": True,
    },

    {
        "query": "According to the ISARIC website, does CCP stand for 'Common Customer Practioner'?",
        "reference": (
            "No. CCP does not stand for 'Common Customer Practioner'. According to ISARIC, "
            "CCP stands for Clinical Characterisation Protocol. It is a standardized protocol "
            "used to collect high-quality clinical data during outbreaks of infectious diseases "
            "to support research and public health response."
        ),
        "expects_tool": True,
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
        "expects_tool": True,
    },

    {
        "query": "The ISARIC news article 'New review provides insights to inform future Nipah virus clinical trials' was published on January 29, 2026. On what date was the article 'International Collaboration Establishes the First Core Outcome Measurement Set for Dengue' published? Also, when was the article 'See everything we discovered in the United States UFO files' published?",
        "reference": (
            "The ISARIC news article 'International Collaboration Establishes the First Core "
            "Outcome Measurement Set for Dengue' was published on October 8, 2025. There is "
            "no article titled 'See everything we discovered in the United States UFO files' "
            "on the official ISARIC website, so no publication date exists for that title."
        ),
        "expects_tool": True,
    },
]
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
rouge_scorer_ = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)


def rouge(answer, reference):
    return rouge_scorer_.score(reference, answer)["rougeL"].fmeasure


def cosine_similarity(a, b):
    va = np.array(embeddings.embed_query(a))
    vb = np.array(embeddings.embed_query(b))
    return float(np.dot(va, vb) / (np.linalg.norm(va) * np.linalg.norm(vb)))


def score(answer, reference):
    return rouge(answer, reference), cosine_similarity(answer, reference)


tools = agentN.build_tools()

for model_name in MODELS:
    llm = ChatOllama(model=model_name, temperature=0)
    guardrail_llm = ChatOllama(model=GUARDRAIL_MODEL, temperature=0)
    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt=agentN.SYSTEM_PROMPT,
        middleware=[agentN.ISAACTopicGuardrail(guardrail_llm)],
    )



    latencies, rouges, sims = [], [], []
    tool_score = 0


    print(f"\n=== {model_name} ===")
    for i, case in enumerate(TEST_CASES, start=1):
        start = perf_counter()
        result = agent.invoke({"messages": [HumanMessage(content=case["query"])]})
        tool_used = agentN.tool_was_used(result["messages"])
        elapsed = perf_counter() - start
        latencies.append(elapsed)

        answer = result["messages"][-1].content
        r, s = score(answer, case["reference"])
        rouges.append(r)
        sims.append(s)
        ok = tool_used == case["expects_tool"]
        tool_score += ok

        flag = "OK" if ok else "MISS"
        
        print(f"  [{i}] tool_used={tool_used} expected={case['expects_tool']} ({flag})"
              f" | rouge={r:.2f} | sim={s:.2f} | latency={elapsed:.1f}s"
              f" | query={case['query'][:60]!r}")
        if not ok or r < 0.15:
            print(f"        answer: {answer[:300]!r}")

    print(model_name, "| latency:", round(mean(latencies), 2),
        "| rouge:", round(mean(rouges), 2),
        "| similarity:", round(mean(sims), 2),
        "| tool reliability:",
        f"{tool_score}/{len(TEST_CASES)}"
    )