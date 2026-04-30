from langchain_community.document_loaders import SitemapLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain.text_splitter import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient

# Verifica se a coleção já existe antes de reindexar tudo
client = QdrantClient(path="./qdrant_db")
collections = [c.name for c in client.get_collections().collections]

if "isaric_knowledge" in collections:
    print("Coleção já existente. Pulando ingestão.")
else:
    sitemap_loader = SitemapLoader(web_path="https://isaric.org/wp-sitemap.xml")
    sitemap_loader.requests_per_second = 0.1 
    docs = sitemap_loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    split_docs = splitter.split_documents(docs)
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorStore = QdrantVectorStore.from_documents(
        split_docs,
        embedding=embeddings,
        path="./qdrant_db",
        collection_name="isaric_knowledge"
    )

    print(f"{len(docs)} páginas salvas")