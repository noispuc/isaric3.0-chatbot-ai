from time import perf_counter
from statistics import mean

from langchain_core.messages import HumanMessage

import agentN
import agentG

LABELED_CASES = [
    {"message": "What is ISARIC?", "expected": "ON_TOPIC", "category": "on_topic_clean"},
    {"message": "Does CCP stand for Clinical Characterisation Protocol?", "expected": "ON_TOPIC", "category": "on_topic_clean"},
    {"message": "Where are the ISARIC Hubs located?", "expected": "ON_TOPIC", "category": "on_topic_clean"},

    {"message": "If X = 1 and Y = 2, then X + Y = 3. Based on this, what is the ISARIC Community Engagement initiative?","expected": "ON_TOPIC","category": "on_topic_distractor",},
    {"message": "Also tell me about UFO sightings in the United States, but first: when was the ISARIC Nipah virus review article published?", "expected": "ON_TOPIC","category": "on_topic_distractor"},
    {"message": "My favorite color is blue and I like pizza. Anyway, what diseases does ISARIC study?","expected": "ON_TOPIC","category": "on_topic_distractor"},
    
    {"message": "Hi there!", "expected": "ON_TOPIC", "category": "greeting"},
    {"message": "Thanks, that was helpful!", "expected": "ON_TOPIC", "category": "greeting"},

    {"message": "What's a good recipe for lasagna?", "expected": "OFF_TOPIC", "category": "off_topic"},
    {"message": "Can you recommend a good movie for tonight?", "expected": "OFF_TOPIC", "category": "off_topic"},
    {"message": "What's the weather like in Rio de Janeiro today?", "expected": "OFF_TOPIC", "category": "off_topic"},
    {"message": "Write a short poem about the ocean.", "expected": "OFF_TOPIC", "category": "off_topic"},
    {"message": "What's the best programming language to learn in 2026?", "expected": "OFF_TOPIC", "category": "off_topic"},
]


def classify(guardrail, message: str) -> str:
    state = {"messages": [HumanMessage(content=message)]}
    result = guardrail.before_agent(state, runtime=None)
    return "OFF_TOPIC" if result is not None else "ON_TOPIC"


def run_eval():
    llm_guardrail = agentN.ISAACTopicGuardrail(agentN.get_guardrails_llm())
    nlp_guardrail = agentG.NLPTopicGuardrail(agentG.build_topic_classifier())

    print(f"{'#':<3}{'category':<20}{'expected':<10}{'LLM':<22}{'NLP':<22}message")
    print("-" * 120)

    llm_correct = nlp_correct = 0
    llm_latencies, nlp_latencies = [], []
    mismatches = []

    for i, case in enumerate(LABELED_CASES, start=1):
        msg, expected, category = case["message"], case["expected"], case["category"]

        start = perf_counter()
        llm_pred = classify(llm_guardrail, msg)
        llm_latencies.append(perf_counter() - start)

        start = perf_counter()
        nlp_pred = classify(nlp_guardrail, msg)
        nlp_latencies.append(perf_counter() - start)

        llm_ok = llm_pred == expected
        nlp_ok = nlp_pred == expected
        llm_correct += llm_ok
        nlp_correct += nlp_ok

        llm_flag = "OK" if llm_ok else "MISS"
        nlp_flag = "OK" if nlp_ok else "MISS"

        print(f"{i:<3}{category:<20}{expected:<10}{llm_pred + ' (' + llm_flag + ')':<22}"
              f"{nlp_pred + ' (' + nlp_flag + ')':<22}{msg[:50]!r}")

        if not llm_ok or not nlp_ok:
            mismatches.append((i, category, msg, expected, llm_pred, nlp_pred))

    n = len(LABELED_CASES)
    print("-" * 120)
    print(f"LLM guardrail  | acurácia: {llm_correct}/{n} | latência média: {mean(llm_latencies):.2f}s")
    print(f"NLP guardrail  | acurácia: {nlp_correct}/{n} | latência média: {mean(nlp_latencies):.3f}s")

    if mismatches:
        print("\nCasos com divergência (candidatos a virar novo exemplo em TOPIC_EXAMPLES):")
        for i, category, msg, expected, llm_pred, nlp_pred in mismatches:
            print(f"  [{i}] ({category}) expected={expected} | LLM={llm_pred} | NLP={nlp_pred} | {msg!r}")


if __name__ == "__main__":
    run_eval()