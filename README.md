# Isaac: assistente RAG da ISARIC

O Isaac responde perguntas sobre a ISARIC (consórcio de pesquisa clínica em doenças infecciosas) e sobre
arboviroses (dengue, zika, chikungunya e febre amarela), usando só trechos recuperados de duas bases.
Este repositório tem o agente, a interface web, a montagem das bases e **a avaliação** de tudo isso.

## Como uma pergunta é respondida

```
pergunta → guardrail (é do escopo?) → agente (escolhe a base) → busca no Qdrant → resposta com fontes
              │ não                                                  │ nada relevante
              └→ mensagem de bloqueio                                └→ aviso "não encontrado" + isaric.org
```

## Mapa da pasta

```
teste2/
├── agentN.py            o agente: ferramentas de busca, prompts, resgate, fontes
├── server.py, static/   interface web (chat e painel de métricas)
├── guardrail/           filtro de escopo (3 estratégias), exemplos e eval_cases.json
├── crawler/             monta as bases (crawl_isaric.py, ingest_sinan.py)
├── avaliacao/           tudo que mede a qualidade (explicado abaixo)
├── tests/               todos os testes
├── resultados/          CSVs gerados pelas avaliações
├── README.md  RELEASE_NOTES.md  requirements.txt  pytest.ini  .env.example
└── (não versionados) qdrant_db/ venv/ .env arquivos_antigos/ crawler/sinan_pdfs/
```

| pasta | arquivos |
|---|---|
| `avaliacao/` | `paths.py` (onde ficam os resultados), `quality_store.py`, `retrieval_eval.py`, `retrieval_gold.json`, `benchmarks.py`, `guardrail_benchmarks.py`, `metrics_summary.py` |
| `tests/` | `test_isaac.py` e `test_retrieval.py` (usam serviços reais); `test_agente_guardrail.py` e `test_avaliacao.py` (68 testes, rodam sem serviço externo) |
| `resultados/` | `quality_report.csv`, `retrieval_report.csv`, `guardrail_results.csv` (e `benchmark_results.csv`, quando existir) |

## As peças novas, explicadas

Em `avaliacao/`; as quatro primeiras só usam a biblioteca padrão do Python (rodam sem modelo, banco nem rede).

### `avaliacao/quality_store.py`: o caderno de progresso da rodada
**Problema:** o juiz de LLM tem limite de cota. Quando ele recusa, a métrica vira erro, e antes era preciso
refazer a rodada inteira (cerca de 90 s de agente por pergunta).
**O que faz:** guarda o progresso para a rodada continuar de onde parou.
- `AgentCache`: grava a resposta do agente de cada pergunta (`resultados/quality_agent_cache.jsonl`). Numa retomada, o agente não roda de novo.
- `latest_rows`: o relatório só acrescenta linhas; para cada (rodada, pergunta, métrica) **vale a última**. Assim um erro antigo é superado pela medida nova.
- `run_metrics`: mede só o que falta. Métrica já calculada (`OK` ou `ABAIXO`) não chama o juiz de novo; só `ERRO-JUIZ` é refeita.
- `resolve_run_id`: `QUALITY_RESUME=last` (ou um `run_id`) escolhe qual rodada continuar.

```
$env:QUALITY_RESUME = "last"; pytest tests/test_isaac.py -m slow
```

Como repetir não muda o que já terminou (operação idempotente), retomar quantas vezes for preciso converge
para uma rodada completa. Em teste real: 282 s caiu para 16 a 28 s.

### `avaliacao/retrieval_eval.py`: a régua da busca
**Problema:** o teste só media a resposta final, então uma nota baixa não dizia se a **busca** trouxe o trecho
errado ou se o **modelo** escreveu mal. **O que faz:** mede a busca sozinha, sem LLM.
- `evaluate`: para uma pergunta, devolve `first_rank`, `hit@k` (há trecho relevante entre os k primeiros?) e `recall@k` (que fração dos fatos necessários apareceu?).
- `aggregate`: junta as perguntas e calcula as taxas e o **MRR** (média de 1/posição do primeiro relevante).
- `wilson_interval`: intervalo de confiança de 95% das taxas. Com 15 perguntas, "60%" pode ser algo entre 36% e 80%.
- `corpus_support`: conta quantos trechos da base contêm a evidência. **Zero = lacuna da base** (falha de dados, não de busca); essas perguntas ficam fora das taxas.

### `avaliacao/retrieval_gold.json`: o gabarito da busca
Para cada pergunta, os **fatos** necessários para respondê-la. Um trecho é relevante se casar com um padrão
de algum fato. Escolhemos evidência por **conteúdo** (e não URL fixa) e escrevemos os padrões **lendo o
corpus, não olhando o que o buscador devolve**, para o gabarito não depender do que está sendo medido.

```json
{
  "question": "Which system is used to enter data on the ISARIC data platform?",
  "collection": "isaric",
  "note": "REDCap, descrito nas páginas de coleta e de hospedagem de dados.",
  "facts": [{"id": "redcap", "any": [
      {"pattern": "REDCap", "source": "resources/data/data-collection"},
      {"pattern": "REDCap", "source": "data-management-hosting"}]}]
}
```

- `known_miss` (opcional): o motivo de uma falha já medida. O teste a trata como falha esperada e **avisa se a pergunta voltar a ser achada** (para remover a marca).
- **Para adicionar uma pergunta:** use o mesmo texto de `tests/test_isaac.py`; procure no corpus (extraído do Qdrant) o trecho que contém a resposta; escreva o padrão a partir dele; rode `pytest tests/test_retrieval.py -s`. Se o resultado for "lacuna da base", o problema é de dados.

### `avaliacao/paths.py`
Um ponto só que diz onde ficam os resultados (`resultados/`). `ISAAC_RESULTS_DIR` troca o destino. Nos testes
offline, `tests/conftest.py` o aponta para uma pasta temporária, então nenhum teste mexe em `resultados/`.

### Os demais arquivos de avaliação
- `tests/test_retrieval.py`: roda o gabarito contra o Qdrant real e grava `resultados/retrieval_report.csv`. Falha de busca reprova; lacuna da base vira *skip*; falha conhecida vira *xfail*. Feche o `server.py` antes (o Qdrant local aceita um processo por vez).
- `avaliacao/guardrail_benchmarks.py` e `guardrail/eval_cases.json`: 54 perguntas **fora** dos exemplos de treino, para comparar `llm`, `nlp`, `hybrid-sem-corte` e `hybrid` (acurácia, taxa de bloqueio, latência, uso do LLM).
- `avaliacao/benchmarks.py`: compara modelos por ROUGE e similaridade de cosseno, sem juiz.
- `avaliacao/metrics_summary.py`: tabelas dos CSVs.

## Como rodar (sempre da raiz do projeto)

```powershell
python server.py                                       # interface em http://127.0.0.1:8000
pytest -m offline -q                                   # 68 testes, sem serviços externos
pytest tests/test_retrieval.py -s                      # avaliação da busca (feche o server.py)
pytest tests/test_isaac.py -m slow                     # qualidade da resposta (Ollama + Groq; lento)
python -m avaliacao.guardrail_benchmarks               # compara os guardrails
python -m avaliacao.benchmarks                         # compara modelos
python -m avaliacao.metrics_summary retrieval          # resumos: (nada)=qualidade, bench, guardrail, retrieval
python crawler/crawl_isaric.py --rebuild               # refaz a base do ISARIC (feche o server.py)
```

Configuração (modelo, chaves, limiares): copie `.env.example` para `.env`.

## Arquivos de resultado (`resultados/`)

| arquivo | gerado por | conteúdo |
|---|---|---|
| `quality_report.csv` | `tests/test_isaac.py` | uma linha por pergunta e métrica; só acrescenta |
| `retrieval_report.csv` | `tests/test_retrieval.py` | Hit@k, MRR e recall por pergunta |
| `guardrail_results.csv` | `avaliacao/guardrail_benchmarks.py` | uma linha por pergunta e estratégia |
| `benchmark_results.csv` | `avaliacao/benchmarks.py` | ROUGE e similaridade por modelo (ainda não gerado) |

## Limites conhecidos
- Gabarito da busca com um único anotador e 15 perguntas respondíveis (intervalos de confiança largos).
- A busca é medida com a pergunta inteira; o agente também usa uma query curta escrita pelo modelo.
- Ainda não há rodada completa de `tests/test_isaac.py` com o agente atual.
- O Qdrant local aceita um processo por vez (servidor, testes e crawler não rodam juntos).

## TODO
- [ ] Rodada completa de `pytest tests/test_isaac.py -m slow` e fixar como linha de base de qualidade
- [ ] Re-ingerir o SINAN extraindo só o conteúdo principal das páginas e incluindo fontes sobre notificação compulsória
- [ ] Testar busca híbrida (BM25 + vetores) e reranker contra a linha de base (Hit@4 60%, Hit@10 80%, MRR 0,47)
- [ ] Ampliar o gabarito da busca e ter um segundo anotador
- [ ] Guardrail com histórico da conversa (perguntas de continuação)
- [ ] Qdrant em servidor (Docker) para poder rodar servidor e testes juntos
- [ ] Mensagem de bloqueio do guardrail em português quando a pergunta for em português
