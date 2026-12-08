"""Etapa 1: coleta e atualização (RF10, RF11).

Consulta a API CKAN do Portal de Dados Abertos da PBH, lista os CSV anuais dos três
conjuntos da BHTRANS e baixa os que são novos ou foram modificados desde a última coleta.
O estado da última coleta fica em <dir_brutos>/estado_coleta.json.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Callable

log = logging.getLogger("trajetoseguro.coleta")

CABECALHOS = {"User-Agent": "TrajetoSeguroBH/1.0 (projeto academico PUC Minas)"}


@dataclass(frozen=True)
class Recurso:
    conjunto: str      # si-bol | si-log | si_env
    ano: int
    url: str
    modificado: str    # last_modified do CKAN
    id: str

    @property
    def arquivo(self) -> str:
        return f"{self.conjunto}-{self.ano}.csv"


def _baixar_bytes(url: str, timeout: int = 300) -> bytes:
    """GET simples com a biblioteca padrão, identificando o cliente no User-Agent."""
    import urllib.request
    try:  # usa o repositório de certificados do sistema quando disponível (redes com proxy)
        import truststore
        truststore.inject_into_ssl()
    except Exception:
        pass
    req = urllib.request.Request(url, headers=CABECALHOS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def ano_do_recurso(nome: str) -> int | None:
    if "dicionario" in nome.lower():
        return None
    m = re.search(r"(20\d{2})", nome)
    return int(m.group(1)) if m else None


def listar_recursos(cfg: dict, obter_json: Callable[[str], dict] | None = None) -> list[Recurso]:
    """Lista os CSV anuais publicados, a partir do ano inicial configurado."""
    if obter_json is None:
        def obter_json(url: str) -> dict:
            return json.loads(_baixar_bytes(url, timeout=60))

    recursos = []
    for conjunto, pacote in cfg["conjuntos"].items():
        dados = obter_json(f"{cfg['ckan_url']}?id={pacote}")
        for r in dados["result"]["resources"]:
            ano = ano_do_recurso(r.get("name", ""))
            if ano is None or str(r.get("format", "")).upper() != "CSV":
                continue
            if ano < cfg["ano_inicial"] or (cfg["ano_final"] and ano > cfg["ano_final"]):
                continue
            recursos.append(Recurso(conjunto, ano, r["url"], r.get("last_modified") or "", r["id"]))
    return sorted(recursos, key=lambda r: (r.conjunto, r.ano))


def carregar_estado(dir_brutos: Path) -> dict:
    p = Path(dir_brutos) / "estado_coleta.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def detectar_novidades(recursos: list[Recurso], estado: dict, dir_brutos: Path) -> list[Recurso]:
    """Recursos novos, modificados ou cujo arquivo local sumiu."""
    novos = []
    for r in recursos:
        anterior = estado.get(r.arquivo)
        if (anterior is None or anterior.get("modificado") != r.modificado
                or not (Path(dir_brutos) / r.arquivo).exists()):
            novos.append(r)
    return novos


def baixar(recursos: list[Recurso], dir_brutos: Path) -> None:
    dir_brutos = Path(dir_brutos)
    dir_brutos.mkdir(parents=True, exist_ok=True)
    estado = carregar_estado(dir_brutos)
    for r in recursos:
        log.info("baixando %s", r.arquivo)
        tmp = dir_brutos / (r.arquivo + ".tmp")
        tmp.write_bytes(_baixar_bytes(r.url))
        tmp.replace(dir_brutos / r.arquivo)
        estado[r.arquivo] = asdict(r)
        (dir_brutos / "estado_coleta.json").write_text(
            json.dumps(estado, indent=2, ensure_ascii=False), encoding="utf-8")


def atualizar(cfg: dict) -> list[Recurso]:
    """Verifica o portal e baixa o que mudou. Devolve a lista do que foi baixado."""
    dir_brutos = Path(cfg["dir_brutos"])
    recursos = listar_recursos(cfg)
    novos = detectar_novidades(recursos, carregar_estado(dir_brutos), dir_brutos)
    if novos:
        baixar(novos, dir_brutos)
    log.info("coleta: %d recursos no portal, %d novos/modificados", len(recursos), len(novos))
    return novos
