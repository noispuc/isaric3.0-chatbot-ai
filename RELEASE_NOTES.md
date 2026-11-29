# Release notes: Isaac (assistente RAG da ISARIC)

Mudanças de novembro de 2026 (entre o commit `4f75d8a`, de 03/11, e 29/11). Método de avaliação e referências: página "Avaliação do Isaac" no Notion.

## Destaques
- **Nova interface web** no lugar do Streamlit: chat com fontes listadas e painel de métricas por pergunta (`python server.py`, http://127.0.0.1:8000).
- **Base de conhecimento refeita**: o crawl anterior tinha indexado páginas de erro (429). Agora são 417 páginas do isaric.org (1271 trechos) e 353 trechos do SINAN.
- **Busca multilíngue**: perguntas em português encontram fontes em inglês (modelo `multilingual-e5-small`).
- **Resposta de resgate**: quando o modelo local diz "não encontrei" mas a busca trouxe trechos, uma segunda chamada tenta responder só com eles.
- **Apresentação** para médicos e pesquisadores (7 slides, em PDF).

## Agente (`agentN.py`)
- Embeddings E5 multilíngues (classe `E5Embeddings`, antes em arquivo separado) com os prefixos `query:` e `passage:`.
- A busca usa também a pergunta inteira do usuário, não só a query curta que o modelo escreve; junta os resultados sem repetir (máx. 5 trechos).
- Resgate de resposta a partir dos trechos recuperados (`RESCUE_PROMPT`, `_answer_from_chunks`).
- Avisos de "não encontrado" padronizados em português e inglês, com link para https://isaric.org.
- Docstrings e comentários em todas as funções.

## Base de conhecimento (`crawler/`)
- `crawl_isaric.py` (antes `databasecrawl.py`): respeita o `Crawl-delay` do robots.txt, tenta de novo em 429/5xx, nunca indexa página de erro, vazia ou lorem ipsum, e guarda tudo em `crawl_cache.jsonl` para continuar de onde parou. `--rebuild` refaz a coleção do zero.
- `ingest_sinan.py` (antes `databaseSINAN.py`): cria a coleção do SINAN a partir dos PDFs em `crawler/sinan_pdfs/` e das páginas do portal.
- Código simplificado: sem espera de até 6 horas pelo banco (agora avisa e sai; o cache guarda o que foi baixado).
- Rodar da raiz do projeto: `python crawler/crawl_isaric.py --rebuild`.

## Concorrência e configuração (2026-11-29)
- O estado de cada pergunta (texto e trechos recuperados) agora é um `RequestState` por chamada de `invoke()`, em um `ContextVar`; acabaram os globais `RETRIEVED`/`LAST_QUESTION` e a trava do `server.py`. Perguntas simultâneas não misturam fontes (`tests/test_agente_guardrail.py`). Só a busca no Qdrant local é serializada.
- `build_tools()` abre o Qdrant; `make_tools(retriever, sinan_retriever)` aceita buscadores quaisquer (usado nos testes). `get_isaac_agent` aceita `topic_guardrail`.
- Modelo por ambiente: `ISAAC_LLM_PROVIDER` (ollama, groq, openai), `ISAAC_GROQ_MODEL`, `ISAAC_OPENAI_MODEL`, `ISAAC_OPENAI_BASE_URL`, `ISAAC_OPENAI_API_KEY`. Veja `.env.example`.

## Avaliação: retomada e busca (2026-11-29)
- **Organização da pasta:** testes em `tests/`, scripts e peças de avaliação em `avaliacao/` (rodar com `python -m avaliacao.<script>`), resultados em `resultados/` (`ISAAC_RESULTS_DIR` troca o destino) e um `README.md` com o mapa.
- **Retomada de rodada** (`avaliacao/quality_store.py`): `QUALITY_RESUME=last pytest tests/test_isaac.py` reaproveita as respostas do agente e as notas já medidas e só refaz o que terminou em `ERRO-JUIZ`. Em teste real, 16–28 s contra 282 s. `quality_report.csv` segue só de acrescentar; vale a última linha (`metrics_summary.py` e `server.py` já leem assim).
- **Avaliação da busca sem juiz** (`avaliacao/retrieval_eval.py`, `avaliacao/retrieval_gold.json`, `tests/test_retrieval.py`): Hit@k, MRR e recall de evidência com intervalo de Wilson, separando erro de busca de lacuna da base. Linha de base: Hit@4 60%, Hit@10 80%, MRR 0,47 (15 perguntas respondíveis, 1 lacuna). `python metrics_summary.py retrieval`.
- `pytest.ini` com marcadores (`offline`, `guardrail`, `slow`, `retrieval`); `requirements.txt` refeito a partir do venv; correção do `UnicodeEncodeError` do `pytest -s` no Windows.
- Método, resultados e referências: a página "Avaliação do Isaac" no Notion (dentro do Diário do Isaac).

## Guardrail (`guardrail/`)
- Agora é uma pasta própria, com os exemplos `guardrail_examples*.json`. `import guardrail` continua funcionando.
- Classificação por vizinhos mais próximos, com LLM só nos casos em que os votos divergem **ou** em que o vizinho mais próximo tem similaridade abaixo de `GUARDRAIL_MIN_SIMILARITY` (padrão 0,5).
- As três estratégias (`HybridTopicGuardrail`, `NLPTopicGuardrail`, `LLMTopicGuardrail`) agora compartilham uma classe-base e a mesma leitura da resposta do LLM (antes o `LLMTopicGuardrail` só aceitava exatamente "OFF_TOPIC").
- `avaliacao/guardrail_benchmarks.py` voltou, reescrito: compara as estratégias em `guardrail/eval_cases.json` (54 perguntas PT/EN, separadas dos exemplos de treino) e grava `resultados/guardrail_results.csv`; rodar com `python -m avaliacao.guardrail_benchmarks`; resumo com `python -m avaliacao.metrics_summary guardrail`.

## Avaliação
- `tests/test_isaac.py`: um relatório com uma linha por pergunta e métrica (`quality_report.csv`); o teste reprova quando a nota fica abaixo do mínimo; tratamento do limite de cota do juiz (429) em rodadas anteriores. **Nesta versão os retries e esperas do juiz foram removidos**: se o Groq recusar por cota, a métrica vira `ERRO-JUIZ` na hora.
- `avaliacao/metrics_summary.py`: tabela por pergunta da última rodada; mensagem clara quando o CSV não existe; modos `bench`, `guardrail` e `retrieval`.
- `tests/test_agente_guardrail.py` e `tests/test_avaliacao.py`: 68 testes que rodam sem Ollama, Groq nem Qdrant (`pytest -m offline`). `tests/test_isaac.py` e `tests/test_retrieval.py` usam serviços reais.
- `avaliacao/benchmarks.py`: sem mudança de lógica (mantém o MiniLM só para a similaridade de cosseno).

## Interface (`server.py`, `static/index.html`)
- Servidor Starlette/Uvicorn: `/api/chat`, `/api/metrics`, `/api/health`.
- Removido o modo de demonstração (agente falso).

## Organização do projeto
- Novas pastas: `crawler/` e `guardrail/`.
- `arquivos_antigos/` guarda o que saiu de uso (agente antigo, Streamlit, backups do Qdrant, `agentG.py`, `guardrail_benchmarks.py`, logs, `DIARIO.md`), com um `LEEIAME.txt`.
- O diário passou para o Notion ("Diário do Isaac"), com a página "Código do Isaac, explicado".

## Resultado da última rodada de testes
Rodada de 09/11 (40 testes): 28 aprovados, 12 reprovados. **Inconclusiva**: o juiz (Groq) estourou a cota e várias métricas saíram como `ERRO-JUIZ`. Onde o juiz calculou: Tool Correctness 1,0; Fallback format 1,0; Faithfulness 1,0; Answer Relevancy 0,80; Language match 0,90; Groundedness 0,49. Falta repetir as perguntas com erro e medir o efeito do resgate.

## Problemas conhecidos
- A mensagem de bloqueio do guardrail sai em inglês, mesmo para perguntas em português.
- A pergunta em português "Como posso contribuir com dados..." ainda cai no aviso de não encontrado.
- O critério "Language match" penaliza o aviso de não encontrado.

## Como atualizar
1. Instalar dependências: `pip install -r requirements.txt`.
2. A base (`qdrant_db/`) já foi reconstruída; para refazer: feche o servidor e rode `python crawler/crawl_isaric.py --rebuild` (mais de 1 hora, por causa do `Crawl-delay`).
3. Subir a interface: `python server.py`. Testes: `pytest tests/test_isaac.py` (feche o servidor antes: o Qdrant local aceita um processo por vez).
