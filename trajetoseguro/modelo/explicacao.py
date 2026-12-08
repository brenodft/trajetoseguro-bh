"""Etapa 10: explicação do resultado (RF08).

Calcula com SHAP (TreeExplainer) quanto cada atributo empurrou a previsão para a classe
devolvida, soma as colunas one-hot de volta no atributo original, escolhe os três maiores e
os converte em frases. Para modelos que o TreeExplainer não suporta, usa uma explicação por
oclusão (troca o atributo pelo valor de referência e mede a queda da probabilidade).
"""

from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd

from trajetoseguro.modelo.frases import frase

log = logging.getLogger("trajetoseguro.explicacao")

NAO_EXIBIR = {"nivel"}


def _mapa_colunas(pre) -> list[str]:
    """Para cada coluna transformada, o nome do atributo original."""
    origem = []
    for nome, trans, cols in pre.transformers_:
        if nome == "remainder" or trans == "drop":
            continue
        if hasattr(trans, "categories_"):
            for col, cats in zip(cols, trans.categories_):
                origem += [col] * len(cats)
        else:
            origem += list(cols)
    return origem


class Explicador:
    def __init__(self, modelo, atributos: list[str], referencias: dict):
        self.modelo = modelo
        self.atributos = atributos
        self.referencias = referencias
        self.pre = modelo.named_steps["pre"]
        self.clf = modelo.named_steps["clf"]
        self.origem = _mapa_colunas(self.pre)
        self.classes = list(self.clf.classes_)
        self.metodo = "oclusao"
        self.shap = None
        try:
            import shap
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self.shap = shap.TreeExplainer(self.clf)
            self.metodo = "shap"
        except Exception as e:  # modelo sem suporte no TreeExplainer
            log.info("TreeExplainer indisponível (%s); usando oclusão", type(e).__name__)

    def contribuicoes(self, x: pd.DataFrame, classe: str) -> dict[str, float]:
        k = self.classes.index(classe)
        if self.shap is not None:
            xt = self.pre.transform(x)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                sv = self.shap.shap_values(xt, check_additivity=False)
            if isinstance(sv, list):
                vals = np.asarray(sv[k])[0]
            else:
                sv = np.asarray(sv)
                vals = sv[0, :, k] if sv.ndim == 3 else sv[0]
            contrib: dict[str, float] = {}
            for col, v in zip(self.origem, vals):
                contrib[col] = contrib.get(col, 0.0) + float(v)
            return contrib
        base = float(self.modelo.predict_proba(x)[0][k])
        contrib = {}
        for a in self.atributos:
            x2 = x.copy()
            x2[a] = self.referencias.get("_global", {}).get(a, x2[a].iloc[0])
            contrib[a] = base - float(self.modelo.predict_proba(x2)[0][k])
        return contrib

    def explicar(self, x: pd.DataFrame, linha: dict, classe: str, n: int = 3,
                 ano_dados: int | None = None) -> list[dict]:
        contrib = self.contribuicoes(x, classe)
        # "nivel" só diz contra quem o local é comparado (cortes por nível); não explica nada ao usuário
        contrib = {a: v for a, v in contrib.items() if a not in NAO_EXIBIR}
        # atributos redundantes contam uma vez só na frase
        pares = {"pico": "faixa", "fim_de_semana": "dia"}
        juntos: dict[str, float] = {}
        for a, v in contrib.items():
            chave = pares.get(a, a)
            juntos[chave] = juntos.get(chave, 0.0) + v
        ordem = sorted(juntos.items(), key=lambda kv: kv[1], reverse=True)[:n]
        ref = self.referencias.get(linha.get("nivel", "via"), {})
        return [{"atributo": a, "contribuicao": round(v, 5), "frase": frase(a, linha, ref, ano_dados)}
                for a, v in ordem]
