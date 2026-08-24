from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware, AgentState, hook_config
from langgraph.runtime import Runtime
from langgraph.checkpoint.memory import InMemorySaver

import agentN


def get_embeddings():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


TOPIC_EXAMPLES = [
    Document(page_content="What is ISARIC and what does it do?", metadata={"label": "ON_TOPIC"}),
    Document(page_content="How does ISARIC support outbreak and pandemic preparedness?", metadata={"label": "ON_TOPIC"}),
    Document(page_content="What does CCP (Clinical Characterisation Protocol) mean?", metadata={"label": "ON_TOPIC"}),
    Document(page_content="Where are the ISARIC research hubs located and who leads them?", metadata={"label": "ON_TOPIC"}),
    Document(page_content="What diseases does ISARIC study, like COVID-19, dengue, or Ebola?", metadata={"label": "ON_TOPIC"}),
    Document(page_content="When was this ISARIC news article published?", metadata={"label": "ON_TOPIC"}),
    Document(page_content="Hi, thanks for your help!", metadata={"label": "ON_TOPIC"}),
    Document(page_content="What's a good recipe for lasagna?", metadata={"label": "OFF_TOPIC"}),
    Document(page_content="Can you recommend a good movie for tonight?", metadata={"label": "OFF_TOPIC"}),
    Document(page_content="What's the weather like today?", metadata={"label": "OFF_TOPIC"}),
    Document(page_content="Write a short poem about the ocean.", metadata={"label": "OFF_TOPIC"}),
    Document(page_content="What's the best programming language to learn in 2026?", metadata={"label": "OFF_TOPIC"}),
]


def build_topic_classifier():
    embeddings = get_embeddings()
    return InMemoryVectorStore.from_documents(TOPIC_EXAMPLES, embeddings)


class NLPTopicGuardrail(AgentMiddleware):
    def __init__(self, classifier_store):
        super().__init__()
        self.classifier_store = classifier_store

    @hook_config(can_jump_to=["end"])
    def before_agent(self, state: AgentState, runtime: Runtime):
        if not state["messages"]:
            return None

        last_message = state["messages"][-1]
        if not isinstance(last_message, HumanMessage):
            return None

        results = self.classifier_store.similarity_search(last_message.content, k=1)
        label = results[0].metadata["label"] if results else "OFF_TOPIC"

        if label == "OFF_TOPIC":
            return {
                "messages": [AIMessage(
                    content="I'm Isaac, ISARIC's assistant — I can only help with questions related to ISARIC's work: infectious disease research, outbreak response, and clinical data. Could you rephrase your question within that scope?"
                )],
                "jump_to": "end",
            }

        return None


def get_isaac_agent():
    llm = agentN.get_llm()
    tools = agentN.build_tools()
    checkpointer = InMemorySaver()

    guardrail = NLPTopicGuardrail(build_topic_classifier())

    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt=agentN.SYSTEM_PROMPT,
        middleware=[guardrail],
        checkpointer=checkpointer,
    )

    def invoke(user_input: str, session_id: str = "default", with_meta: bool = False):
        config = {"configurable": {"thread_id": session_id}}
        result = agent.invoke({"messages": [HumanMessage(content=user_input)]}, config)
        answer = result["messages"][-1].content
        if with_meta:
            return answer, agentN.tool_was_used(result["messages"])
        return answer

    return invoke


if __name__ == "__main__":
    isaac = get_isaac_agent()
    print("Chat with Isaac (guardrail NLP)! Type 'exit' to end the conversation.")

    while True:
        user_input = input("You: ")
        if user_input.lower() == "exit":
            break

        output = isaac(user_input)
        print("Assistant:", output)