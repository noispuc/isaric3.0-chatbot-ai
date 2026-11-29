"""Configuração comum dos testes."""

import pytest

from avaliacao import paths


@pytest.fixture(autouse=True)
def _results_in_tmp(request, tmp_path, monkeypatch):
    """Nos testes offline, os resultados vão para uma pasta temporária: nenhum toca em resultados/.

    Os testes com serviços reais (test_isaac.py, test_retrieval.py) não passam por aqui: eles gravam
    de verdade em resultados/.
    """
    if request.node.get_closest_marker("offline"):
        monkeypatch.setattr(paths, "RESULTS_DIR", str(tmp_path))
