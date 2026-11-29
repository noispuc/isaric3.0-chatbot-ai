# Cria a coleção "sinan_knowledge" no Qdrant a partir dos PDFs de crawler/sinan_pdfs
# e das páginas do portal do SINAN.   python crawler/ingest_sinan.py   (feche o server.py antes)
"""Ingestão da base do SINAN (arboviroses): PDFs locais e páginas do portal viram trechos no Qdrant."""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)  # para importar agentN

from langchain_community.document_loaders import PyPDFLoader, WebBaseLoader
from langchain_qdrant import QdrantVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

from agentN import get_embeddings

PDF_FOLDER = os.path.join(HERE, "sinan_pdfs")
COLLECTION_NAME = "sinan_knowledge"
SINAN_PAGES = [
    "https://portalsinan.saude.gov.br/dengue",
    "https://portalsinan.saude.gov.br/febre-amarela",
    "https://portalsinan.saude.gov.br/zika",
    "https://portalsinan.saude.gov.br/chikungunya",
]


def main():
    """Cria a coleção sinan_knowledge com os PDFs locais e as páginas do portal do SINAN."""
    client = QdrantClient(path=os.path.join(ROOT, "qdrant_db"))
    if COLLECTION_NAME in [c.name for c in client.get_collections().collections]:
        print("Coleção já existente. Pulando ingestão.")
        return

    # 1) carrega os PDFs (uma página = um documento) e as páginas HTML do portal
    docs = []
    for filename in sorted(os.listdir(PDF_FOLDER)):
        if filename.lower().endswith(".pdf"):
            docs.extend(PyPDFLoader(os.path.join(PDF_FOLDER, filename)).load())
    docs.extend(WebBaseLoader(SINAN_PAGES).load())

    # 2) trechos de ~1000 caracteres com 150 de sobreposição, para não cortar ideias ao meio
    split_docs = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150).split_documents(docs)
    embeddings = get_embeddings()
    # 3) o tamanho do vetor vem do próprio modelo, para a coleção sempre combinar com ele
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=len(embeddings.embed_query("sample")), distance=Distance.COSINE),
    )
    QdrantVectorStore(client=client, collection_name=COLLECTION_NAME, embedding=embeddings).add_documents(split_docs)
    print(f"{len(docs)} documentos salvos em '{COLLECTION_NAME}' ({len(split_docs)} chunks)")


if __name__ == "__main__":
    main()
