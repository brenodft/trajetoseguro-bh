"""Etapa 9: classificação de risco (RF06, RNF05).

Carrega uma única vez, na inicialização, o modelo aprovado, a tabela de agregados, o catálogo
de locais e os metadados da versão em uso. Cada consulta faz uma inferência de uma linha.
Este módulo só lê artefatos: não importa nada do código de treino (RNF08).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import joblib
import pandas as pd

from trajetoseguro.comum import CLASSES
from trajetoseguro.modelo.explicacao import Explicador
from trajetoseguro.modelo.versionamento import caminho_versao, validar_metadata, versao_atual

log = logging.getLogger("trajetoseguro.inferencia")

ARQUIVOS = ("modelo.joblib", "agregados.parquet", "catalogo.json", "metadata.json")


class ErroArtefato(RuntimeError):
    """Artefato ausente, corrompido ou inconsistente: o servidor não deve subir."""


class Motor:
    def __init__(self, modelo, agregados: pd.DataFrame, catalogo: dict, metadata: dict):
        self.modelo = modelo
        self.metadata = metadata
        self.catalogo = catalogo
        self.atributos_cat = metadata["atributos"]["categoricos"]
        self.atributos_num = metadata["atributos"]["numericos"]
        self.atributos = self.atributos_cat + self.atributos_num
        self.agregados = agregados.set_index(["nivel", "local", "dia", "faixa"]).sort_index()
        self.explicador = Explicador(modelo, self.atributos, metadata.get("referencias", {}))
        # frequência típica (mediana) de cada tipo de local no mesmo dia e faixa, para as frases
        self.tipico = agregados.groupby(["nivel", "dia", "faixa"])["ocorr_ano"].median().to_dict()
        self.carregamentos = 1

    # ------------------------------------------------------------------ carga
    @classmethod
    def carregar(cls, dir_artefatos, versao: str | None = None) -> "Motor":
        versao = versao or versao_atual(dir_artefatos)
        if not versao:
            raise ErroArtefato(f"nenhuma versão em uso em {dir_artefatos} (arquivo ATUAL ausente)")
        d = caminho_versao(dir_artefatos, versao)
        faltando = [a for a in ARQUIVOS if not (d / a).exists()]
        if faltando:
            raise ErroArtefato(f"versão {versao}: artefatos ausentes: {faltando}")
        try:
            metadata = json.loads((d / "metadata.json").read_text(encoding="utf-8"))
            catalogo = json.loads((d / "catalogo.json").read_text(encoding="utf-8"))
            agregados = pd.read_parquet(d / "agregados.parquet")
            modelo = joblib.load(d / "modelo.joblib")
        except Exception as e:
            raise ErroArtefato(f"versão {versao}: artefato corrompido ({type(e).__name__}: {e})") from e
        erros = validar_metadata(metadata)
        if erros:
            raise ErroArtefato(f"versão {versao}: metadata.json inválido: {erros}")
        if not hasattr(modelo, "predict_proba"):
            raise ErroArtefato(f"versão {versao}: modelo.joblib não é um classificador")
        log.info("artefatos carregados: versão %s", versao)
        return cls(modelo, agregados, catalogo, metadata)

    # ------------------------------------------------------------------ consulta
    def linha(self, nivel: str, local: str, dia: int, faixa: int) -> dict | None:
        try:
            r = self.agregados.loc[(nivel, local, dia, faixa)]
        except KeyError:
            return None
        d = r.to_dict()
        d.update({"nivel": nivel, "local": local, "dia": dia, "faixa": faixa,
                  "_tipico_ocorr_ano": self.tipico.get((nivel, dia, faixa))})
        return d

    def _x(self, linha: dict) -> pd.DataFrame:
        x = pd.DataFrame([{a: linha.get(a) for a in self.atributos}])
        for c in self.atributos_cat:
            x[c] = x[c].astype(str)
        for c in self.atributos_num:
            x[c] = pd.to_numeric(x[c], errors="coerce")
        return x

    def prever(self, linha: dict) -> tuple[str, dict[str, float]]:
        x = self._x(linha)
        proba = self.modelo.predict_proba(x)[0]
        probs = {str(c): float(p) for c, p in zip(self.modelo.classes_, proba)}
        probs = {c: probs.get(c, 0.0) for c in CLASSES}
        classe = max(probs, key=probs.get)
        return classe, probs

    def explicar(self, linha: dict, classe: str, n: int = 3) -> list[dict]:
        ano = self.metadata.get("ano_final_dados")
        return self.explicador.explicar(self._x(linha), linha, classe, n=n, ano_dados=ano)
