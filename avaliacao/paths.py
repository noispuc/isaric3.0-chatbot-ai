"""Onde ficam os arquivos de resultado (CSVs e cache das rodadas): um lugar só, a pasta resultados/.

Quem grava ou lê resultados (test_isaac.py, test_retrieval.py, benchmarks.py, guardrail_benchmarks.py,
metrics_summary.py e server.py) passa por result_path(); assim mudar o destino é mexer num ponto só.
O destino pode ser trocado por ISAAC_RESULTS_DIR (ISAAC_DATA_DIR, o nome antigo, também vale).
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = os.getenv("ISAAC_RESULTS_DIR") or os.getenv("ISAAC_DATA_DIR") or str(ROOT / "resultados")


def result_path(name):
    """Caminho completo de um arquivo de resultado; cria a pasta se ainda não existir.

    Lê RESULTS_DIR a cada chamada (e não na importação), para os testes poderem apontá-lo para uma
    pasta temporária.
    """
    os.makedirs(RESULTS_DIR, exist_ok=True)
    return os.path.join(RESULTS_DIR, name)
