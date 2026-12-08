"""Etapa 5: versionamento dos artefatos (RF12, RNF07).

artefatos/
  ATUAL                       nome da versão em uso (ex.: v2026.12.1)
  versoes/<versao>/           modelo.joblib, agregados.parquet, catalogo.json, metadata.json
  relatorios/<versao>.json    relatório de cada execução do pipeline (promovida ou não)
As versões anteriores ficam guardadas: voltar é só reescrever ATUAL.
"""

from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path

PADRAO_VERSAO = re.compile(r"^v\d{4}\.\d{2}\.\d+$")


def dir_versoes(dir_artefatos) -> Path:
    return Path(dir_artefatos) / "versoes"


def versao_atual(dir_artefatos) -> str | None:
    p = Path(dir_artefatos) / "ATUAL"
    if not p.exists():
        return None
    v = p.read_text(encoding="utf-8").strip()
    return v or None


def listar_versoes(dir_artefatos) -> list[str]:
    d = dir_versoes(dir_artefatos)
    if not d.exists():
        return []
    return sorted((p.name for p in d.iterdir() if p.is_dir() and PADRAO_VERSAO.match(p.name)),
                  key=lambda v: tuple(int(x) for x in v[1:].split(".")))


def proxima_versao(dir_artefatos, hoje: date | None = None) -> str:
    hoje = hoje or date.today()
    prefixo = f"v{hoje.year}.{hoje.month:02d}."
    usados = [int(v.split(".")[-1]) for v in listar_versoes(dir_artefatos) if v.startswith(prefixo)]
    rel = Path(dir_artefatos) / "relatorios"
    if rel.exists():
        usados += [int(p.stem.split(".")[-1]) for p in rel.glob(prefixo + "*.json")]
    return f"{prefixo}{max(usados, default=0) + 1}"


def caminho_versao(dir_artefatos, versao: str) -> Path:
    return dir_versoes(dir_artefatos) / versao


def definir_atual(dir_artefatos, versao: str) -> None:
    if not caminho_versao(dir_artefatos, versao).exists():
        raise FileNotFoundError(f"versão {versao} não existe em {dir_versoes(dir_artefatos)}")
    tmp = Path(dir_artefatos) / "ATUAL.tmp"
    tmp.write_text(versao + "\n", encoding="utf-8")
    tmp.replace(Path(dir_artefatos) / "ATUAL")


def voltar_versao(dir_artefatos, versao: str | None = None) -> str:
    """Restaura a versão indicada ou, sem argumento, a anterior à atual (TM-25)."""
    versoes = listar_versoes(dir_artefatos)
    atual = versao_atual(dir_artefatos)
    if versao is None:
        if atual not in versoes or versoes.index(atual) == 0:
            raise RuntimeError("não há versão anterior para restaurar")
        versao = versoes[versoes.index(atual) - 1]
    definir_atual(dir_artefatos, versao)
    return versao


def ler_metadata(dir_versao) -> dict:
    return json.loads((Path(dir_versao) / "metadata.json").read_text(encoding="utf-8"))


def validar_metadata(meta: dict) -> list[str]:
    """Problemas encontrados no metadata.json (TM-26). Lista vazia = válido."""
    erros = []
    for campo in ("versao", "data_dados", "periodo_dados", "data_treino", "algoritmo", "metricas"):
        if meta.get(campo) in (None, "", {}, []):
            erros.append(f"campo vazio: {campo}")
    if meta.get("versao") and not PADRAO_VERSAO.match(meta["versao"]):
        erros.append(f"versão fora do padrão vAAAA.MM.N: {meta['versao']}")
    for m in ("f1_macro", "recall_alto", "erro_ordinal"):
        if (meta.get("metricas") or {}).get(m) is None:
            erros.append(f"métrica ausente: {m}")
    return erros
