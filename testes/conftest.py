"""Fixtures compartilhadas. Os testes usam a massa sintética de testes/fixtures/gerador.py,
então rodam no CI sem acesso ao portal. Testes marcados com `real` usam os dados reais em
dados/brutos e os artefatos publicados; são pulados se não existirem."""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(Path(__file__).parent / "fixtures"))

import gerador  # noqa: E402
from trajetoseguro import config  # noqa: E402

HOJE = datetime(2026, 12, 1)


def cfg_teste(tmp: Path, brutos: Path, **extra) -> dict:
    return config.carregar({
        "dir_brutos": str(brutos), "dir_artefatos": str(tmp / "artefatos"),
        "min_ocorrencias_via_catalogo": 20, "min_ocorrencias_bairro_catalogo": 10,
        "rf_arvores": 40, "rf_profundidade": 10, "rf_min_folha": 5, "min_ocorrencias": 8,
        "limite_drift_psi": 5.0, **extra,
    })


@pytest.fixture(scope="session")
def brutos(tmp_path_factory) -> Path:
    return gerador.gerar(tmp_path_factory.mktemp("brutos"), duplicados=15, invalidos_data=6, fora_bh=4)


@pytest.fixture(scope="session")
def pipeline_executado(tmp_path_factory, brutos):
    """Executa o pipeline completo uma vez sobre a massa sintética."""
    from trajetoseguro import pipeline
    tmp = tmp_path_factory.mktemp("exec")
    cfg = cfg_teste(tmp, brutos)
    rel = pipeline.executar(cfg, hoje=HOJE)
    return cfg, rel


@pytest.fixture(scope="session")
def motor(pipeline_executado):
    from trajetoseguro.modelo.inferencia import Motor
    cfg, _ = pipeline_executado
    return Motor.carregar(cfg["dir_artefatos"])


@pytest.fixture(scope="session")
def cliente(pipeline_executado, motor):
    from fastapi.testclient import TestClient
    from trajetoseguro.interface.app import criar_app
    cfg, _ = pipeline_executado
    return TestClient(criar_app(cfg=cfg, motor=motor))


@pytest.fixture(scope="session")
def ocorrencias(brutos, tmp_path_factory):
    from trajetoseguro.dados import limpeza
    cfg = cfg_teste(tmp_path_factory.mktemp("limp"), brutos)
    return limpeza.limpar(brutos, cfg, hoje=HOJE)


def consulta_valida(motor, nivel="via", minimo=8, maximo=None):
    """Um grupo do catálogo com ocorrências suficientes no próprio nível."""
    ag = motor.agregados.reset_index()
    ag = ag[(ag["nivel"] == nivel) & (ag["n_hist"] >= minimo)]
    if maximo is not None:
        ag = ag[ag["n_hist"] <= maximo]
    linha = ag.sort_values("n_hist", ascending=False).iloc[0]
    return {"tipo_local": nivel, "local": motor.catalogo[nivel][linha["local"]]["nome"],
            "dia": ["segunda", "terca", "quarta", "quinta", "sexta", "sabado", "domingo"][int(linha["dia"])],
            "faixa": int(linha["faixa"])}


DADOS_REAIS = RAIZ / "dados" / "brutos"
ARTEFATOS_REAIS = RAIZ / "artefatos"
tem_dados_reais = any(DADOS_REAIS.glob("si-bol*.csv"))
tem_artefatos_reais = (ARTEFATOS_REAIS / "ATUAL").exists()
real = pytest.mark.skipif(not (tem_dados_reais and tem_artefatos_reais),
                          reason="dados reais ou artefatos publicados ausentes")
