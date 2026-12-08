"""Métricas, robustez, drift e regra de promoção (etapas 4 e 5, RF06, RF12)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, recall_score

from trajetoseguro.comum import CLASSES

ORDEM = {c: i for i, c in enumerate(CLASSES)}


def metricas(y_real, y_prev) -> dict:
    y_real = pd.Series(np.asarray(y_real))
    y_prev = pd.Series(np.asarray(y_prev))
    mc = confusion_matrix(y_real, y_prev, labels=CLASSES)
    n_alto = mc[2].sum()
    return {
        "f1_macro": round(float(f1_score(y_real, y_prev, labels=CLASSES, average="macro", zero_division=0)), 4),
        "recall_alto": round(float(recall_score(y_real, y_prev, labels=["alto"], average="macro",
                                                zero_division=0)), 4),
        "erro_ordinal": round(float((y_real.map(ORDEM) - y_prev.map(ORDEM)).abs().mean()), 4),
        "acuracia": round(float((y_real.values == y_prev.values).mean()), 4),
        "alto_como_baixo": round(float(mc[2, 0] / n_alto) if n_alto else 0.0, 4),
        "matriz_confusao": {"linhas_real_colunas_previsto": CLASSES, "valores": mc.tolist()},
        "n": int(len(y_real)),
    }


def criterios_qualidade(m: dict, m_base: dict) -> dict:
    """Critérios do Plano de Testes (TM-11 a TM-13). Registrados no relatório; não bloqueiam sozinhos
    a promoção (quem decide é a regra da seção 3.6), mas aparecem como alerta para revisão humana."""
    return {
        "TM-11_f1_supera_baseline_5pp": m["f1_macro"] >= m_base["f1_macro"] + 0.05,
        "TM-12_recall_alto_minimo_0.70": m["recall_alto"] >= 0.70,
        "TM-13_alto_como_baixo_max_5pct": m["alto_como_baixo"] <= 0.05,
    }


def decidir_promocao(novo: dict, atual: dict | None) -> tuple[bool, str]:
    """Regra da seção 5.5 da arquitetura: o novo substitui o atual quando o F1 macro é igual ou maior,
    o recall do alto não cai e o erro ordinal não piora, todos medidos no mesmo teste."""
    if atual is None:
        return True, "primeiro modelo: não há versão em uso"
    motivos = []
    if novo["f1_macro"] < atual["f1_macro"]:
        motivos.append(f"F1 macro caiu ({novo['f1_macro']:.4f} < {atual['f1_macro']:.4f})")
    if novo["recall_alto"] < atual["recall_alto"]:
        motivos.append(f"recall do alto caiu ({novo['recall_alto']:.4f} < {atual['recall_alto']:.4f})")
    if novo["erro_ordinal"] > atual["erro_ordinal"]:
        motivos.append(f"erro ordinal piorou ({novo['erro_ordinal']:.4f} > {atual['erro_ordinal']:.4f})")
    if motivos:
        return False, "promoção recusada: " + "; ".join(motivos)
    return True, "novo modelo igual ou melhor nas três métricas"


def com_ruido(X: pd.DataFrame, colunas: list[str], intensidade: float, semente: int) -> pd.DataFrame:
    """Ruído multiplicativo uniforme de ±intensidade nas colunas numéricas (TM-17)."""
    rng = np.random.default_rng(semente)
    Y = X.copy()
    for c in colunas:
        fator = 1 + rng.uniform(-intensidade, intensidade, size=len(Y))
        Y[c] = Y[c] * fator
        if c.startswith("prop_"):
            Y[c] = Y[c].clip(0, 1)
    return Y


def psi(esperado: pd.Series, observado: pd.Series) -> float:
    """Population Stability Index entre duas distribuições categóricas."""
    cats = sorted(set(esperado.dropna().unique()) | set(observado.dropna().unique()), key=str)
    e = esperado.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy() + 1e-4
    o = observado.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy() + 1e-4
    return float(np.sum((o - e) * np.log(o / e)))


def drift(ocorrencias: pd.DataFrame, ano_novo: int, limite: float) -> dict:
    """Compara o ano mais novo com os anteriores (TM-21). Acima do limite: revisão humana."""
    antigo = ocorrencias[ocorrencias["ano"] < ano_novo]
    novo = ocorrencias[ocorrencias["ano"] == ano_novo]
    if antigo.empty or novo.empty:
        return {"psi": {}, "maior": 0.0, "alerta": False, "limite": limite}
    valores = {}
    for col in ["regional", "dia", "faixa", "tipo_acidente", "moto", "pedestre", "ups"]:
        valores[col] = round(psi(antigo[col], novo[col]), 4)
    maior = max(valores.values())
    return {"psi": valores, "maior": maior, "alerta": maior > limite, "limite": limite}
