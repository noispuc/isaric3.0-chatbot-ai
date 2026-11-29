"""Tudo o que mede a qualidade do Isaac: retomada de rodada, métricas de busca, benchmarks e resumos.

Peças que só usam a biblioteca padrão (rodam sem modelo, banco nem rede):
  paths.py             onde ficam os resultados (pasta resultados/)
  quality_store.py     retomada de rodada: guarda o progresso de tests/test_isaac.py para continuar de onde parou
  retrieval_eval.py    métricas de busca (Hit@k, MRR, recall de evidência, intervalo de Wilson)
  retrieval_gold.json  gabarito da busca: os fatos que cada pergunta precisa para ser respondida

Scripts (rodar da raiz do projeto, com python -m):
  benchmarks.py             compara modelos por ROUGE e similaridade, sem juiz
  guardrail_benchmarks.py   compara as estratégias de guardrail
  metrics_summary.py        resumos em tabela dos CSVs de resultado

Explicação de cada uma e do porquê: README.md e a página "Avaliação do Isaac" no Notion.
"""
