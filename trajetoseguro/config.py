"""Configuração central do sistema.

Os valores padrão ficam aqui. Podem ser sobrescritos, sem mudar código, por:
1. um arquivo config.json na raiz do projeto (ou o caminho em TS_CONFIG);
2. variáveis de ambiente TS_<CHAVE em maiúsculas>, por exemplo TS_MIN_OCORRENCIAS=15.
"""

from __future__ import annotations

import json
import os
from copy import deepcopy
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent

PADRAO: dict = {
    # ---- dados (etapas 1 a 3)
    "ano_inicial": 2016,               # dicionário de dados e numeração de boletim mudaram em 2016
    "ano_final": None,                 # None = até o ano mais recente publicado
    "dir_brutos": str(RAIZ / "dados" / "brutos"),
    "dir_artefatos": str(RAIZ / "artefatos"),
    "ckan_url": "https://ckan.pbh.gov.br/api/3/action/package_show",
    "conjuntos": {
        "si-bol": "relacao-de-ocorrencias-de-acidentes-de-transito-com-vitima",
        "si-log": "relacao-dos-logradouros-dos-locais-de-acidentes-de-transito-com-vitima",
        "si_env": "relacao-das-pessoas-envolvidas-nos-acidentes-de-transito-com-vitima",
    },
    # Caixa de coordenadas UTM (SIRGAS 2000, 23S) que contém o município de Belo Horizonte
    "bh_utm_x": [595000.0, 622000.0],
    "bh_utm_y": [7781000.0, 7815000.0],
    "limite_sem_uniao": 0.05,          # até 5% de boletins sem correspondência na união
    "limite_registros_invalidos": 0.01,  # acima disso o pipeline falha (proteção contra envenenamento)
    # ---- rótulo (etapa 3)
    "faixas_horas": 3,                 # 8 faixas de 3 horas
    "faixas_pico": [2, 6],             # 06h-09h e 18h-21h, em dias úteis
    "percentil_medio": 50,
    "percentil_alto": 85,
    "semanas_ano": 52,
    "min_ocorrencias_via_catalogo": 40,     # via entra no catálogo se tiver ao menos isso em todo o histórico
    "min_ocorrencias_bairro_catalogo": 15,
    "anos_historico_minimo": 3,        # primeiro ano de rótulo = ano_inicial + isso
    # ---- modelo (etapas 4 e 5)
    "semente": 42,
    "modelo_principal": "random_forest",   # random_forest | gradient_boosting | auto
    "rf_arvores": 120,
    "rf_profundidade": 12,
    "rf_min_folha": 30,
    "limite_drift_psi": 0.25,
    # ---- aplicação (etapas 7 a 11)
    "min_ocorrencias": 8,              # mínimo de ocorrências históricas para estimar (RF09)
    "max_sugestoes": 8,
    "max_tamanho_local": 100,
}


def _converter(valor_txt: str, referencia):
    if isinstance(referencia, bool):
        return valor_txt.strip().lower() in ("1", "true", "sim", "yes")
    if isinstance(referencia, int):
        return int(valor_txt)
    if isinstance(referencia, float):
        return float(valor_txt)
    if isinstance(referencia, (list, dict)):
        return json.loads(valor_txt)
    return valor_txt


def carregar(sobrescritas: dict | None = None) -> dict:
    cfg = deepcopy(PADRAO)
    caminho = Path(os.environ.get("TS_CONFIG", RAIZ / "config.json"))
    if caminho.exists():
        cfg.update(json.loads(caminho.read_text(encoding="utf-8")))
    for chave, valor in list(cfg.items()):
        env = os.environ.get("TS_" + chave.upper())
        if env is not None:
            cfg[chave] = _converter(env, valor) if valor is not None else env
    if sobrescritas:
        cfg.update(sobrescritas)
    return cfg
