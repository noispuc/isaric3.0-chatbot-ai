import os
from dotenv import load_dotenv

from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from langchain_core.tools import tool
from langchain.agents import create_agent

from langchain_qdrant import QdrantVectorStore
from langchain_huggingface import HuggingFaceEmbeddings
from qdrant_client import QdrantClient
from langchain.agents.middleware import AgentMiddleware, AgentState, hook_config
from langgraph.runtime import Runtime
from langchain.messages import AIMessage
from typing import Any
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver


load_dotenv()


def get_llm(): 
    return ChatOllama(model=os.getenv("ISAAC_OLLAMA_MODEL", "granite4.1:3b"), temperature=0)

def get_guardrails_llm():
    return ChatOllama(model=os.getenv("ISAAC_GUARDRAIL_MODEL", "llama3.2:3b"), temperature=0,)

class ISAACTopicGuardrail(AgentMiddleware):

    def __init__(self, llm):
        super().__init__()
        self.llm = llm

    @hook_config(can_jump_to=["end"])
    def before_agent(self, state: AgentState, runtime: Runtime):
        if not state["messages"]:
            return None

        last_message = state["messages"][-1]
        if not isinstance(last_message, HumanMessage):
            return None

        topic_prompt = f"""You are a topic classifier for Isaac, ISARIC's assistant. ISARIC (International Severe Acute Respiratory and Emerging Infection Consortium) covers infectious disease research, outbreak/pandemic response, clinical research protocols (e.g. CRFs), public health data collection, and related science policy. Classify the user's message below as ON_TOPIC or OFF_TOPIC for this assistant. Greetings, thanks, and reasonable clarifying follow-ups should count as ON_TOPIC. Respond with only one word: ON_TOPIC or OFF_TOPIC.
        Examples:
        - "If X=1, Y=2, what is ISARIC's community engagement initiative?" -> ON_TOPIC (core question is about ISARIC)
        - "Tell me about UFO files, also what date was this ISARIC article published?" -> ON_TOPIC (contains a genuine ISARIC question)
        - "What's the weather today?" -> OFF_TOPIC
        Message: {last_message.content}"""

        result = self.llm.invoke([{"role": "user", "content": topic_prompt}])

        if "OFF_TOPIC" in result.content.upper():
            return {
                "messages": [AIMessage(
                    content="I'm Isaac, ISARIC's assistant — I can only help with questions related to ISARIC's work: infectious disease research, outbreak response, and clinical data. Could you rephrase your question within that scope?"
                )],
                "jump_to": "end",
            }

        return None

def get_retriever():
    client = QdrantClient(path="./qdrant_db")
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vector_store = QdrantVectorStore(
        client=client,
        collection_name="isaric_knowledge",
        embedding=embeddings,
    )
    return vector_store.as_retriever(search_kwargs={"k": 6})


def build_tools():
    retriever = get_retriever()

    @tool
    def isaric_database(query: str):
        """Search the ISARIC knowledge base. Input must be a specific search
        query string of 2 to 6 words, e.g. 'COVID-19 research', 'CRF data
        collection', 'H5N1 protocol'. Always use this tool first."""

        docs = retriever.invoke(query)
        if not docs:
            return "No relevant results found in the ISARIC database."
        
        formatted = []
        for i, doc in enumerate(docs, start=1):
            title = doc.metadata.get("title", doc.metadata.get("source", "Documento sem título"))
            url = doc.metadata.get("source", "unknown")
            formatted.append(f"[{i}] {title} - {url}\n{doc.page_content}")

        return "\n\n".join(formatted)

    return [isaric_database, ]


SYSTEM_PROMPT = """You are Isaac, an official assistant for ISARIC (International Severe Acute Respiratory and Emerging Infection Consortium).

Always use the isaric_database tool before answering. Pass a short, specific query of 2-6 words as the input string.

The tool returns numbered sources like "[n] title - url" followed by content.


Rules:
- If the tool returns relevant content: answer clearly and objectively, then list the source URLs at the end under 'Sources:'.
- If the tool returns little or nothing relevant: provide a brief, factual answer based on general knowledge, but clearly state that ISARIC's database did not return specific results on this topic, and direct the user to https://isaric.org for authoritative information.
- Never fabricate facts, statistics, or clinical data.
- Never give personal medical advice or recommendations.
- Answer length should match the question - concise for simple queries, more complete for broader topics.
- Always relate the answer back to ISARIC's work and mission when there is a natural connection."""


def tool_was_used(messages) -> bool:
    return any(isinstance(m, ToolMessage) for m in messages)


def get_isaac_agent():
    llm = get_llm()
    guardrails_llm = get_guardrails_llm()
    tools = build_tools()
    checkpointer = InMemorySaver()

    agent = create_agent(model=llm, tools=tools, system_prompt=SYSTEM_PROMPT, middleware=[ISAACTopicGuardrail(guardrails_llm)], checkpointer=checkpointer)

    def invoke(user_input: str, session_id: str = "default", with_meta: bool = False):
        config = {"configurable": {"thread_id": session_id}}
        result = agent.invoke({"messages": [HumanMessage(content=user_input)]}, config)
        answer = result["messages"][-1].content
        if with_meta:
            return answer, tool_was_used(result["messages"])
        return answer

    return invoke


if __name__ == "__main__":
    isaac = get_isaac_agent()
    print("Chat with Isaac! Type 'exit' to end the conversation.")

    while True:
        user_input = input("You: ")
        if user_input.lower() == "exit":
            break

        output = isaac(user_input)
        print("Assistant:", output)