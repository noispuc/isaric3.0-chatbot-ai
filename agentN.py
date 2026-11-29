"""Agente Isaac: responde perguntas sobre a ISARIC usando só trechos recuperados de duas bases
(ISARIC e SINAN) no Qdrant, com guardrail de escopo, resposta de resgate e lista de fontes.

Ponto de entrada: get_isaac_agent(), que devolve a função invoke(pergunta, ...).
"""

import os
import re
import threading
from contextvars import ContextVar
from dataclasses import dataclass, field
from dotenv import load_dotenv
from langdetect import detect 

from langchain_core.embeddings import Embeddings
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from langchain_core.tools import tool
from langchain.agents import create_agent

from langchain_qdrant import QdrantVectorStore
from langchain_huggingface import HuggingFaceEmbeddings
from qdrant_client import QdrantClient
from langchain_ollama import ChatOllama
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI

from langgraph.checkpoint.memory import InMemorySaver
import guardrail


load_dotenv()

@dataclass
class RequestState:
    """Estado de UMA pergunta: o texto original e os trechos que as ferramentas recuperaram.

    Cada chamada de invoke() cria o seu; assim perguntas simultâneas não misturam fontes.
    """
    question: str = ""
    retrieved: list[dict] = field(default_factory=list)


# Estado da pergunta em andamento. Um ContextVar é copiado para as threads das ferramentas, e
# como o objeto é o mesmo, o que elas registram aparece no invoke() que as chamou.
_REQUEST: ContextVar[RequestState | None] = ContextVar("isaac_request", default=None)
# O Qdrant local não foi feito para buscas simultâneas no mesmo cliente: só a busca é serializada
# (as chamadas ao LLM, que são o grosso do tempo, continuam em paralelo).
_SEARCH_LOCK = threading.Lock()


def current_request() -> RequestState:
    """Estado da pergunta em andamento; fora de um invoke() (ex.: ferramenta chamada à mão) é um estado avulso."""
    state = _REQUEST.get()
    if state is None:
        state = RequestState()
        _REQUEST.set(state)
    return state


EMBEDDING_MODEL = "intfloat/multilingual-e5-small"


class E5Embeddings(Embeddings):
    """Embeddings multilíngues (PT/EN) que aplicam os prefixos exigidos pelo modelo E5."""
    def __init__(self, model_name: str = EMBEDDING_MODEL):
        """Carrega o modelo de embeddings, com vetores normalizados."""
        self._inner = HuggingFaceEmbeddings(
            model_name=model_name,
            encode_kwargs={"normalize_embeddings": True},
        )

    def embed_documents(self, texts):
        """Vetoriza trechos da base, com o prefixo 'passage: '."""
        return self._inner.embed_documents([f"passage: {t}" for t in texts])

    def embed_query(self, text):
        """Vetoriza uma pergunta, com o prefixo 'query: '."""
        return self._inner.embed_query(f"query: {text}")


def get_embeddings():
    """Devolve o modelo de embeddings. Agente e crawlers devem usar o mesmo, senão a busca não funciona."""
    return E5Embeddings()


def get_ollama_llm():
    """Modelo local (Ollama); o nome vem de ISAAC_OLLAMA_MODEL."""
    return ChatOllama(model=os.getenv("ISAAC_OLLAMA_MODEL", "granite4.1:3b"), temperature=0)


def get_groq_llm():
    """Modelo hospedado no Groq (GROQ_API_KEY); o nome vem de ISAAC_GROQ_MODEL."""
    return ChatGroq(model=os.getenv("ISAAC_GROQ_MODEL", "qwen/qwen3.8-27b"), temperature=0, max_retries=6)


def get_openai_llm():
    """Modelo por API compatível com OpenAI (padrão: Cerebras).

    Ambiente: ISAAC_OPENAI_MODEL, ISAAC_OPENAI_BASE_URL e a chave em ISAAC_OPENAI_API_KEY
    (ou CEREBRAS_API_KEY).
    """
    return ChatOpenAI(
        model=os.getenv("ISAAC_OPENAI_MODEL", "qwen-3.8-27b"),
        base_url=os.getenv("ISAAC_OPENAI_BASE_URL", "https://api.cerebras.ai/v1"),
        api_key=os.getenv("ISAAC_OPENAI_API_KEY") or os.getenv("CEREBRAS_API_KEY"),
        temperature=0,
        max_retries=6,
    )


LLM_PROVIDERS = {"ollama": get_ollama_llm, "groq": get_groq_llm, "openai": get_openai_llm}


def get_llm():
    """Modelo do agente, escolhido por ISAAC_LLM_PROVIDER (ollama, groq ou openai; padrão ollama)."""
    provider = os.getenv("ISAAC_LLM_PROVIDER", "ollama").strip().lower()
    if provider not in LLM_PROVIDERS:
        raise ValueError(f"ISAAC_LLM_PROVIDER={provider!r} inválido; use {', '.join(LLM_PROVIDERS)}.")
    return LLM_PROVIDERS[provider]()


def get_qdrant_client():
    """Abre a base vetorial local. Só um processo por vez pode abrir esta pasta."""
    return QdrantClient(path="./qdrant_db")

def get_retriever(client):
    """Buscador da coleção isaric_knowledge: devolve os 4 trechos mais parecidos."""
    embeddings = get_embeddings()
    vector_store = QdrantVectorStore(
        client=client,
        collection_name="isaric_knowledge",
        embedding=embeddings,
    )
    return vector_store.as_retriever(search_kwargs={"k": 4})


def get_sinan_retriever(client):
    """Buscador da coleção sinan_knowledge: devolve os 4 trechos mais parecidos."""
    embeddings = get_embeddings()
    vector_store = QdrantVectorStore(
        client=client,
        collection_name="sinan_knowledge",
        embedding=embeddings,
    )
    return vector_store.as_retriever(search_kwargs={"k": 4})


def _search(retriever, query, limit=5):
    """Busca na base com a query do modelo e também com a pergunta inteira do usuário.

    O modelo costuma encurtar a pergunta para 2 a 6 palavras; juntar as duas buscas, sem trechos
    repetidos, melhora o resultado. Devolve no máximo `limit` trechos.
    """
    question = current_request().question
    queries = [query]
    if question and question.strip().lower() != query.strip().lower():
        queries.insert(0, question)
    docs, seen = [], set()
    for q in queries:
        with _SEARCH_LOCK:
            found = retriever.invoke(q)
        for d in found:
            if d.page_content not in seen:
                seen.add(d.page_content)
                docs.append(d)
    return docs[:limit]


def build_tools():
    """Abre o Qdrant e cria as ferramentas do agente com os buscadores reais."""
    client = get_qdrant_client()
    return make_tools(get_retriever(client), get_sinan_retriever(client))


def make_tools(retriever, sinan_retriever):
    """Cria as duas ferramentas (isaric_database e sinan_knowledge) sobre os buscadores dados.

    Cada uma registra, no estado da pergunta em andamento, os trechos que encontrou, para
    montar as fontes depois. Qualquer objeto com .invoke(texto) -> [Document] serve de buscador
    (os testes usam buscadores falsos).
    """

    @tool
    def isaric_database(query: str) -> str: 
        """Search the general ISARIC knowledge base: consortium structure,
        hubs, mission, news, protocols (CRFs, CCPs), and disease research
        that is NOT dengue/zika/chikungunya/yellow fever (e.g. COVID-19,
        Ebola, H5N1, Nipah, Lassa fever). Input must be a specific search
        query string of 2 to 6 words, e.g. 'COVID-19 research', 'CRF data
        collection', 'H5N1 protocol', 'ISARIC hubs'."""
        docs = _search(retriever, query)
        if not docs:
            return "No relevant results found in the ISARIC database."

        formatted = []
        for i, doc in enumerate(docs, start=1):
            title = doc.metadata.get("title", doc.metadata.get("source", "Documento sem título"))
            url = doc.metadata.get("source", "unknown")
            current_request().retrieved.append({
                "title": title,
                "url": url,
                "tool": "isaric_database",
                "content": doc.page_content,
            })
            formatted.append(f"[{i}] {title} - {url}\n{doc.page_content}")

        return "\n\n".join(formatted)

    @tool
    def sinan_knowledge(query: str) -> str:
        """Search the SINAN arbovirus knowledge base — the tool for ANY
        question about dengue, zika, chikungunya, or yellow fever (febre
        amarela): symptoms, transmission, diagnosis, treatment, prevention,
        or mandatory notification. Contains BOTH official SINAN site pages
        (HTML) and reference PDF documents/articles — treat both as
        first-class, authoritative sources for arbovirus questions; do not
        fall back to isaric_database just because a result is a PDF rather
        than a webpage. Input must be a specific search query string of 2 to
        6 words, e.g. 'dengue symptoms', 'chikungunya transmission', 'zika
        notification'."""
        docs = _search(sinan_retriever, query)
        if not docs:
            return "No relevant results found in the SINAN knowledge base."

        formatted = []
        for i, doc in enumerate(docs, start=1):
            title = doc.metadata.get("title", doc.metadata.get("source", "Documento sem título"))
            url = doc.metadata.get("source", "unknown")
            doc_type = "PDF" if url.lower().endswith(".pdf") else "site page"
            current_request().retrieved.append({
                "title": title,
                "url": url,
                "tool": "sinan_knowledge",
                "doc_type": doc_type,
                "content": doc.page_content,
            })
            formatted.append(f"[{i}] ({doc_type}) {title} - {url}\n{doc.page_content}")

        return "\n\n".join(formatted)

    return [isaric_database, sinan_knowledge]


SYSTEM_PROMPT = """You are Isaac, an official assistant for ISARIC (International Severe Acute Respiratory and Emerging Infection Consortium).

You have two search tools. Always call at least one before answering — never answer a substantive question from memory alone. Pass a short, specific query of 2-6 words as the input string.

Tool routing:
- sinan_knowledge: the question is about dengue, zika, chikungunya, or yellow fever (febre amarela) specifically — symptoms, transmission, diagnosis, treatment, prevention, or notification. This base includes both SINAN site pages and reference PDFs; both are equally authoritative for these topics. If sinan_knowledge returns relevant content, use it as the answer's grounding — do not additionally call isaric_database "just in case" unless the question also touches ISARIC's own work (hubs, protocols, non-arbovirus disease research).
- isaric_database: the question is about anything else related to ISARIC — the consortium itself, its hubs, protocols, news, or diseases other than the four arboviruses above (e.g. COVID-19, Ebola, H5N1, Nipah).
- If a question genuinely spans both (e.g. compares an arbovirus to a non-arbovirus disease, or asks about SINAN in an ISARIC context), call both tools.
- If you are unsure which applies, call both rather than guessing.

Each tool returns numbered sources like "[n] title - url" (sinan_knowledge also tags each as "(PDF)" or "(site page)") followed by content.

Rules:
- Do NOT write a 'Sources:' section yourself — it is added automatically after your answer from the tools that were actually called. Just write the answer content.
- If a tool returns relevant content: answer using that content only.
- If a tool returns little or nothing relevant: keep the answer to 1-3 sentences of general, well-established knowledge — do not elaborate with tables, step-by-step procedures, or multiple numbered points from memory. Prefer saying you don't have DB-backed information over constructing a detailed answer. Start this kind of answer with "⚠️ Not found in the ISARIC/SINAN database — general information:" and end it by directing the user to https://isaric.org for authoritative information.
- Never fabricate facts, statistics, or clinical data.
- Never give personal medical advice or recommendations.
- Answer length should match the question - concise for simple queries, more complete for broader topics, but only when that length is backed by tool content.
- Always relate the answer back to ISARIC's work and mission when there is a natural connection.
- Reply in the same language the user wrote in (English or Portuguese).
  In Portuguese, start the not-found notice with
  "⚠️ Não encontrado na base ISARIC/SINAN — informação geral:" and end by
  directing the user to https://isaric.org."""


def tools_used(messages):
    """Nomes das ferramentas que foram chamadas durante a conversa."""
    return {m.name for m in messages if isinstance(m, ToolMessage)}


def _strip_model_sources(text):
    """Remove uma seção 'Sources:' escrita pelo modelo; a lista oficial é montada pelo código."""
    return re.split(r"\n*\**Sources:?\**", text, maxsplit=1)[0].strip()


NOTICE = {
    "en": "⚠️ Not found in the ISARIC/SINAN database.",
    "pt": "⚠️ Não encontrado na base ISARIC/SINAN.",
}
REFER = {
    "en": "For authoritative information, see https://isaric.org.",
    "pt": "Para informações confiáveis, consulte https://isaric.org.",
}

# Com 1, mantém até 2 frases de conhecimento geral dentro do aviso de 'não encontrado'.
KEEP_GENERAL_BODY = os.getenv("ISAAC_KEEP_GENERAL_BODY", "0") == "1"
# Reconhece respostas que começam com o aviso de 'não encontrado' (inglês ou português).
FALLBACK_START = re.compile(r"^\s*(?:⚠️?\s*)?(Not found|Não encontrado)[^:\n]*:?\s*", re.IGNORECASE)


def _normalize_fallback(answer, user_input):
    """Troca qualquer 'não encontrei' do modelo pelo aviso padrão, no idioma da pergunta."""
    m = FALLBACK_START.match(answer)
    try:
        lang = "pt" if detect(user_input) == "pt" else "en"
    except Exception:
        lang = "en"
    parts = [NOTICE[lang]]
    if KEEP_GENERAL_BODY and m:
        body = re.sub(r"https?://\S+", "", answer[m.end():]).strip()
        body = " ".join(re.split(r"(?<=[.!?])\s+", body)[:2]).strip()
        if body:
            parts.append(body)
    parts.append(REFER[lang])
    return " ".join(parts)

# Palavras de cumprimento e agradecimento: mensagens só com elas não exigem busca.
SMALL_TALK = {
    "hi", "hello", "hey", "thanks", "thank", "you", "for", "your", "help", "ok", "okay", "bye",
    "oi", "olá", "ola", "obrigado", "obrigada", "valeu", "bom", "boa", "dia", "tarde", "noite", "tchau",
}

def _is_small_talk(text):
    """True para cumprimentos e agradecimentos, que não precisam de busca na base."""
    words = re.findall(r"\w+", text.lower())
    return bool(words) and all(w in SMALL_TALK for w in words)


# Segunda chance quando o modelo diz 'não encontrei' mas a busca trouxe trechos.
RESCUE_PROMPT = """Answer the question using ONLY the excerpts below. Reply in the same language as the question, in 2 to 5 sentences. Do not add information that is not in the excerpts. If the excerpts do not contain information that answers the question, reply with exactly: NOT_FOUND

Question: {question}

Excerpts:
{context}"""


def _answer_from_chunks(llm, question, retrieved, max_chunks=5, max_chars=1200):
    """Resgate: pede ao modelo para responder usando só os trechos já recuperados.

    Devolve None se ele responder NOT_FOUND ou se a chamada falhar.
    """
    seen, parts = set(), []
    for s in retrieved:
        if s["content"] in seen:
            continue
        seen.add(s["content"])
        parts.append(f"[{len(parts) + 1}] {s['title']}\n{s['content'][:max_chars]}")
        if len(parts) == max_chunks:
            break
    try:
        reply = llm.invoke(RESCUE_PROMPT.format(question=question, context="\n\n".join(parts)))
        text = _strip_model_sources(str(reply.content)).strip()
    except Exception:
        return None
    if not text or "NOT_FOUND" in text[:40].upper().replace(" ", "_"):
        return None
    return text


def get_isaac_agent(llm=None, tools=None, topic_guardrail=None):
    """Monta o agente (modelo, ferramentas, prompt, memória e guardrail) e devolve a função invoke.

    O parâmetro `llm` permite trocar o modelo (usado nos benchmarks), `tools` reaproveitar
    as ferramentas já criadas e `topic_guardrail` trocar o guardrail (padrão: o híbrido).
    invoke() pode ser chamada por várias threads ao mesmo tempo: cada pergunta tem o seu estado.
    """
    llm = llm or get_llm()
    tools = tools or build_tools()
    checkpointer = InMemorySaver()

    # Guardrail de escopo: roda antes do agente e barra perguntas fora da ISARIC.
    if topic_guardrail is None:
        # o LLM do guardrail é sempre o local: só decide os casos em que os votos divergem
        topic_guardrail = guardrail.HybridTopicGuardrail(guardrail.build_topic_classifier(), get_ollama_llm())

    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt=SYSTEM_PROMPT,
        middleware=[topic_guardrail],
        checkpointer=checkpointer
        )

    def invoke(user_input, session_id: str = "default", with_meta: bool = False):
        """Responde a uma pergunta.

        session_id identifica a conversa (memória). Com with_meta=True devolve também
        {'tools_used', 'retrieved_urls', 'retrieved_chunks'}, usados pelos testes e pela interface.
        """
        # 1) estado novo só desta pergunta (nada é compartilhado com outras conversas)
        request = RequestState(question=user_input)
        _REQUEST.set(request)
        retrieved = request.retrieved
        config = {"configurable": {"thread_id": session_id}}
        result = agent.invoke({"messages": [HumanMessage(content=user_input)]}, config)
        # 2) se o guardrail barrou, a resposta é a mensagem de bloqueio
        blocked = result["messages"][-1].content == guardrail.BLOCK_MESSAGE
        # 3) o modelo não buscou nada: pede de novo, exigindo uma ferramenta
        if not retrieved and not blocked and not _is_small_talk(user_input):
            retry_input = (f"{user_input}\n\n(Call isaric_database or sinan_knowledge first, then answer using only the results.)")
            result = agent.invoke(
                {"messages": [HumanMessage(content=retry_input)]},
                config,
            )

        # o modelo às vezes escreve a própria seção 'Sources:'; a oficial é montada abaixo
        raw_answer = result["messages"][-1].content
        answer = _strip_model_sources(raw_answer)

        # 4) 'não encontrei' com trechos disponíveis: tenta o resgate
        fallback = bool(FALLBACK_START.match(answer))
        if fallback and retrieved and not blocked:
            rescued = _answer_from_chunks(llm, user_input, retrieved)
            if rescued:
                answer, fallback = rescued, False
        # 5) continua sem resposta: usa o aviso padrão, no idioma da pergunta
        if fallback:
            answer = _normalize_fallback(answer, user_input)

        # 6) fontes sem links repetidos, anexadas à resposta (exceto nos avisos)
        seen = set()
        sources = []
        for s in retrieved:
            if s["url"] not in seen:
                seen.add(s["url"])
                sources.append(s)

        if sources and not fallback:
            lines = []
            for s in sources:
                tag = f" ({s['doc_type']})" if s.get("doc_type") else ""
                lines.append(f"- {s['title']}{tag} - {s['url']}")
            answer = f"{answer}\n\nSources:\n" + "\n".join(lines)

        if with_meta:
            # metadados para testes, benchmarks e interface (ferramentas, links e trechos usados)
            meta = {
                "tools_used": tools_used(result["messages"]),
                "retrieved_urls": [s["url"] for s in sources],
                "retrieved_chunks": [s.get("content", "") for s in sources],
            }
            return answer, meta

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