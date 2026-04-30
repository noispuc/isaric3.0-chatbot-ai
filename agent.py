from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.tools.retriever import create_retriever_tool
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_community.chat_message_histories.upstash_redis import UpstashRedisChatMessageHistory
from langchain_qdrant import QdrantVectorStore 
from qdrant_client import QdrantClient
import os

load_dotenv()

def get_isaac_agent():
    client = QdrantClient(path="./qdrant_db")

    # Iniciando a historia do chat
    '''history = UpstashRedisChatMessageHistory(
        url=os.getenv("UPSTASH_REDIS_REST_URL"),
        token=os.getenv("UPSTASH_REDIS_REST_TOKEN"),
        session_id="chat_history_test_1"
    )'''
    history = ChatMessageHistory()

    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorStore = QdrantVectorStore(client=client, collection_name="isaric_knowledge", embedding=embeddings)
    retriever = vectorStore.as_retriever(search_kwargs={"k": 3})

    # Instanciando LLM e ferramentas
    model = ChatGroq(temperature=0, model_name="llama-3.3-70b-versatile")
    tools = [create_retriever_tool(
        retriever,
        "ISARIC_Database",
        "Search the ISARIC knowledge base for information. Input must be a specific search query string of 2 to 6 words, for example: 'COVID-19 research', 'CRF data collection', 'H5N1 protocol'. Always use this tool first."
    )]

    # Criando o prompt
    system_prompt = """You are Isaac, an official assistant for ISARIC (International Severe Acute Respiratory and Emerging Infection Consortium).

Always use the ISARIC_Database tool before answering. Pass a short, specific query of 2-6 words as the input string.

Rules:
- If the tool returns relevant content: answer clearly and objectively, then list the source URLs at the end under 'Sources:'.
- If the tool returns little or nothing relevant: provide a brief, factual answer based on general knowledge, but clearly state that ISARIC's database did not return specific results on this topic, and direct the user to https://isaric.org for authoritative information.
- Never fabricate facts, statistics, or clinical data.
- Never give personal medical advice or recommendations.
- Answer length should match the question — concise for simple queries, more complete for broader topics.
- Always relate the answer back to ISARIC's work and mission when there is a natural connection."""

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        MessagesPlaceholder(variable_name="chat_history"),
        ("user", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ])

    # Criando o agente
    agent = create_tool_calling_agent(
        llm=model,
        prompt=prompt,
        tools=tools
    )

    # Criando o agent executor com histórico manual
    agent_executor = AgentExecutor(
        agent=agent, 
        tools=tools,
        verbose=True,
        handle_parsing_errors=True
    )

    # Wrapper que injeta o histórico a cada chamada
    def invoke_with_history(user_input):
        response = agent_executor.invoke({
            "input": user_input,
            "chat_history": history.messages
        })
        history.add_user_message(user_input)
        history.add_ai_message(response["output"])
        return response

    return invoke_with_history

# Loop main
if __name__ == '__main__':

    isaac = get_isaac_agent()
    print("Chat with Isaac! Type 'exit' to end the conversation.")
    
    while True:
        user_input = input("You: ")
        if user_input.lower() == 'exit':
            break

        response = isaac(user_input)
        print("Assistant:", response["output"])