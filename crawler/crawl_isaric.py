# Crawl do isaric.org para a coleção "isaric_knowledge" do Qdrant.
#
#   python crawler/crawl_isaric.py             cria a coleção, se ainda não existir
#   python crawler/crawl_isaric.py --rebuild   refaz a coleção do zero
#   python crawler/crawl_isaric.py --limit 5   testa com poucas páginas
#
# - segue o Crawl-delay do robots.txt (10 s); em 429/5xx/timeout espera e tenta de novo;
# - nunca indexa página de erro, vazia ou lorem ipsum; guarda só o conteúdo principal;
# - o que foi baixado fica em crawler/crawl_cache.jsonl: se for interrompido, continua de onde parou;
# - o crawl completo leva mais de uma hora; só a gravação exige o banco livre (feche o server.py e o pytest).
"""Crawler do isaric.org: baixa as páginas, limpa o texto e grava na coleção isaric_knowledge."""

import argparse
import json
import os
import re
import sys
import time
import xml.etree.ElementTree as ET
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)  # para importar agentN

SITE = "https://isaric.org"
SITEMAP = f"{SITE}/wp-sitemap.xml"
COLLECTION = "isaric_knowledge"
HEADERS = {"User-Agent": "isaac-rag-crawler/1.0 (projeto academico; respeita robots.txt)"}
LOREM = re.compile(r"lorem ipsum|consectetur adipiscing", re.IGNORECASE)  # páginas-modelo do WordPress
HTTP_ERROR = re.compile(r"\b(429 Too Many Requests|404 Not Found|403 Forbidden|50\d [A-Z][a-z]+)")
DEFAULT_DELAY = 10.0
MIN_CHARS = 200        # abaixo disso a página é tratada como vazia/erro
MIN_GOOD_RATIO = 0.5   # com menos páginas boas que isso, a coleção antiga não é apagada
TIMEOUT = 60
MAX_RETRIES = 4
BACKOFF_BASE = 60      # segundos; dobra a cada tentativa (máximo 900)
ABORT_AFTER = 5        # falhas seguidas, já com tentativas e esperas, antes de desistir
RETRY_STATUS = (429, 500, 502, 503, 504)
DONE_STATUS = (200, 404, 410)  # estados finais no cache; o resto é tentado de novo


def squash(text):
    """Troca qualquer sequência de espaços e quebras de linha por um espaço só."""
    return re.sub(r"\s+", " ", text).strip()


def get(session, url, delay):
    """GET educado. Devolve (resposta, None) ou (None, motivo da falha)."""
    for attempt in range(MAX_RETRIES + 1):
        try:
            r = session.get(url, timeout=TIMEOUT)
        except requests.RequestException as e:
            status, retry_after, reason = None, None, type(e).__name__
        else:
            if r.status_code not in RETRY_STATUS:
                return r, None
            status, retry_after, reason = r.status_code, r.headers.get("Retry-After"), str(r.status_code)
        if attempt == MAX_RETRIES:
            return None, reason
        wait = int(retry_after) if retry_after and retry_after.isdigit() else max(BACKOFF_BASE * 2 ** attempt, delay)
        wait = min(wait, 900)
        print(f"      {reason}; nova tentativa em {wait:g}s ({attempt + 1}/{MAX_RETRIES})", flush=True)
        time.sleep(wait)


def robots_delay(session):
    """Lê o Crawl-delay do robots.txt; sem ele (ou se falhar), usa DEFAULT_DELAY."""
    try:
        r = session.get(f"{SITE}/robots.txt", timeout=TIMEOUT)
        m = re.search(r"(?im)^crawl-delay:\s*([\d.]+)", r.text) if r.status_code == 200 else None
        return float(m.group(1)) if m else DEFAULT_DELAY
    except requests.RequestException:
        return DEFAULT_DELAY


def sitemap_urls(session, delay):
    """Lê o wp-sitemap.xml (índice de sitemaps) e devolve as URLs das páginas."""
    def locs(xml_text):
        return [e.text.strip() for e in ET.fromstring(xml_text).iter() if e.tag.endswith("loc") and e.text]

    r, err = get(session, SITEMAP, delay)
    if r is None or r.status_code != 200:
        sys.exit(f"Não consegui ler o sitemap ({err or r.status_code}). Tente mais tarde.")
    urls = []
    for entry in locs(r.text):
        if entry.endswith(".xml"):
            time.sleep(delay)
            sub, err = get(session, entry, delay)
            if sub is None or sub.status_code != 200:
                sys.exit(f"Não consegui ler {entry} ({err or sub.status_code}). Tente mais tarde.")
            urls += locs(sub.text)
        else:
            urls.append(entry)
    unique = list(dict.fromkeys(urls))
    # páginas mais "altas" do site primeiro (/about-us/ antes de notícias antigas)
    return sorted(unique, key=lambda u: (urlparse(u).path.count("/"), u))


def extract(html):
    """(título, texto) só do conteúdo principal da página."""
    soup = BeautifulSoup(html, "html.parser")
    title = squash(soup.title.get_text()) if soup.title else ""
    for tag in soup(["script", "style", "noscript", "nav", "header", "footer", "aside", "form", "svg", "iframe"]):
        tag.decompose()
    root = soup.find("main") or soup.find("article") or soup.select_one(".entry-content") or soup.body or soup
    lines = (squash(line) for line in root.get_text("\n").splitlines())
    return title.removesuffix(" | ISARIC").strip(), "\n".join(l for l in lines if l)


def load_cache(path):
    """Lê crawl_cache.jsonl em {url: entrada}; a última linha de cada URL vale."""
    entries = {}
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    e = json.loads(line)
                    entries[e["url"]] = e  # a última linha de cada URL vale
    except FileNotFoundError:
        pass
    return entries


def is_good(entry):
    """True se a página tem conteúdo de verdade (não é erro, vazia nem lorem ipsum)."""
    text = entry["text"]
    return (entry["status"] == 200 and len(text) >= MIN_CHARS and not (len(text) < 400 and HTTP_ERROR.search(text))
            and not LOREM.search(text))


def crawl(args):
    """Baixa o que falta para o cache e devolve {url: entrada} das URLs do site."""
    session = requests.Session()
    session.headers.update(HEADERS)
    delay = args.delay if args.delay is not None else robots_delay(session)
    print(f"Pausa de {delay:g}s entre requisições (robots.txt).", flush=True)
    time.sleep(delay)
    urls = sitemap_urls(session, delay)
    cache = load_cache(args.cache)
    if args.limit:
        urls = urls[: args.limit]
    todo = [u for u in urls if cache.get(u, {}).get("status") not in DONE_STATUS]
    print(f"{len(urls)} páginas no sitemap; {len(urls) - len(todo)} já no cache; "
          f"baixando {len(todo)} (~{len(todo) * delay / 60:.0f} min).", flush=True)

    failures = 0
    with open(args.cache, "a", encoding="utf-8") as out:
        for i, url in enumerate(todo, 1):
            started = time.time()
            r, err = get(session, url, delay)
            if r is None:
                failures += 1
                entry = {"url": url, "status": err, "title": "", "text": ""}
                print(f"[{i}/{len(todo)}] FALHOU ({err}) {url}", flush=True)
            else:
                failures = 0
                title, text = extract(r.text) if r.status_code == 200 else ("", "")
                entry = {"url": url, "status": r.status_code, "title": title, "text": text}
                print(f"[{i}/{len(todo)}] {r.status_code} {len(text):>6} caracteres  {url}", flush=True)
            out.write(json.dumps(entry, ensure_ascii=False) + "\n")
            out.flush()
            cache[url] = entry
            if failures >= ABORT_AFTER:
                sys.exit(f"{ABORT_AFTER} falhas seguidas: o site continua bloqueando. Parei para não insistir. "
                         f"Rode de novo mais tarde; o que já foi baixado continua no cache.")
            time.sleep(max(0, delay - (time.time() - started)))
    return {u: cache[u] for u in urls if u in cache}


def open_client(path):
    """Abre o Qdrant local; se o banco estiver em uso (server.py, pytest), sai sem perder o cache."""
    from qdrant_client import QdrantClient
    try:
        return QdrantClient(path=path)
    except RuntimeError as e:
        sys.exit(f"Não consegui abrir {path}: {e}\n"
                 "Feche o server.py e o pytest e rode de novo; o que foi baixado continua no cache.")


def collection_exists(client):
    """True se a coleção do ISARIC já existe no Qdrant."""
    return COLLECTION in [c.name for c in client.get_collections().collections]


def drop_collection(client):
    """Apaga a coleção de verdade. No Qdrant local (Windows), delete_collection
    some com ela da lista mas deixa o storage.sqlite, e o create_collection
    seguinte ressuscita os trechos antigos; por isso os pontos saem primeiro."""
    from qdrant_client.models import Filter, FilterSelector
    client.delete(COLLECTION, points_selector=FilterSelector(filter=Filter()))
    client.delete_collection(COLLECTION)


def ingest(args, pages):
    """Divide as páginas boas em trechos, gera os embeddings e grava no Qdrant.

    Com --rebuild apaga a coleção antiga primeiro; se houver poucas páginas boas, mantém a atual.
    """
    from langchain_core.documents import Document
    from agentN import get_embeddings
    from langchain_qdrant import QdrantVectorStore
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from qdrant_client.models import Distance, VectorParams

    docs = [Document(page_content=e["text"], metadata={"source": u, "title": e["title"] or u})
            for u, e in pages.items() if is_good(e)]
    ratio = len(docs) / max(len(pages), 1)
    print(f"{len(docs)} de {len(pages)} páginas com conteúdo ({ratio:.0%}).")
    if ratio < MIN_GOOD_RATIO:
        sys.exit(f"Poucas páginas boas (mínimo {MIN_GOOD_RATIO:.0%}). A coleção atual foi mantida. "
                 "Rode de novo mais tarde: as que falharam serão baixadas outra vez.")

    split_docs = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150).split_documents(docs)
    embeddings = get_embeddings()
    vector_size = len(embeddings.embed_query("sample"))

    client = open_client(args.db)
    if collection_exists(client):
        if not args.rebuild:
            sys.exit(f"Coleção '{COLLECTION}' já existente. Use --rebuild para refazer.")
        drop_collection(client)
    # o construtor direto exige que a coleção já exista, então criamos antes
    client.create_collection(COLLECTION, vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE))
    QdrantVectorStore(client=client, collection_name=COLLECTION, embedding=embeddings).add_documents(split_docs)
    client.close()
    print(f"{len(docs)} páginas salvas ({len(split_docs)} trechos)")


def main():
    """Lê os argumentos, confere o banco e roda o crawl seguido da gravação."""
    ap = argparse.ArgumentParser(description="Crawl do isaric.org para o Qdrant (veja o cabeçalho do arquivo).")
    ap.add_argument("--rebuild", action="store_true", help="apaga e refaz a coleção")
    ap.add_argument("--limit", type=int, default=0, help="usa só as N primeiras páginas (para testar)")
    ap.add_argument("--delay", type=float, default=None, help="segundos entre requisições (padrão: o do robots.txt)")
    ap.add_argument("--db", default=os.path.join(ROOT, "qdrant_db"))
    ap.add_argument("--cache", default=os.path.join(HERE, "crawl_cache.jsonl"))
    args = ap.parse_args()

    # confere antes de gastar mais de uma hora de crawl à toa
    client = open_client(args.db)
    exists = collection_exists(client)
    client.close()
    if exists and not args.rebuild:
        print(f"Coleção '{COLLECTION}' já existente. Pulando ingestão (use --rebuild para refazer).")
        return

    ingest(args, crawl(args))


if __name__ == "__main__":
    main()
