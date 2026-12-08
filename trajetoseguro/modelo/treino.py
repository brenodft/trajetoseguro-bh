"""Etapa 4: treino e avaliação (RF06, RF12).

Modelos comparados com os mesmos atributos e o mesmo teste temporal:
- linha de base: repete a classe que o grupo teve no último ano do histórico (sem aprendizado);
- Regressão Logística multinomial (interpretável);
- Random Forest (modelo principal);
- Gradient Boosting (HistGradientBoostingClassifier), que pode substituir o Random Forest se o superar
  com folga.
Todos são pipelines do scikit-learn, que aplicam a mesma codificação no treino e nas consultas.
"""

from __future__ import annotations

import time

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from trajetoseguro.dados.agregacao import ATRIBUTOS, ATRIBUTOS_CATEGORICOS, ATRIBUTOS_NUMERICOS, classificar
from trajetoseguro.modelo.avaliacao import metricas


def _pre(escalar: bool) -> ColumnTransformer:
    num = SimpleImputer(strategy="median", keep_empty_features=True)
    if escalar:
        num = make_pipeline(num, StandardScaler())
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ATRIBUTOS_CATEGORICOS),
        ("num", num, ATRIBUTOS_NUMERICOS),
    ])


def construir(nome: str, cfg: dict) -> Pipeline:
    s = cfg["semente"]
    if nome == "random_forest":
        clf = RandomForestClassifier(
            n_estimators=cfg["rf_arvores"], max_depth=cfg["rf_profundidade"],
            min_samples_leaf=cfg["rf_min_folha"], class_weight="balanced_subsample",
            n_jobs=-1, random_state=s)
        return Pipeline([("pre", _pre(False)), ("clf", clf)])
    if nome == "gradient_boosting":
        clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, max_leaf_nodes=31,
                                             class_weight="balanced", random_state=s)
        return Pipeline([("pre", _pre(False)), ("clf", clf)])
    if nome == "regressao_logistica":
        clf = LogisticRegression(max_iter=3000, class_weight="balanced", random_state=s)
        return Pipeline([("pre", _pre(True)), ("clf", clf)])
    raise ValueError(f"modelo desconhecido: {nome}")


def preparar_x(df: pd.DataFrame) -> pd.DataFrame:
    x = df[ATRIBUTOS].copy()
    for c in ATRIBUTOS_CATEGORICOS:
        x[c] = x[c].astype(str)
    return x


def treinar_e_comparar(treino: pd.DataFrame, teste: pd.DataFrame, cortes: dict, cfg: dict,
                       modelos=("regressao_logistica", "random_forest", "gradient_boosting")) -> dict:
    """Treina os candidatos e devolve modelos ajustados e métricas no teste temporal."""
    y_tr = classificar(treino["indice_rotulo"], treino["nivel"], cortes)
    y_te = classificar(teste["indice_rotulo"], teste["nivel"], cortes)
    x_tr, x_te = preparar_x(treino), preparar_x(teste)

    resultado = {"linha_de_base": {"modelo": None,
                                   "metricas": metricas(y_te, classificar(teste["indice_ultimo"],
                                                                          teste["nivel"], cortes)),
                                   "segundos_treino": 0.0}}
    for nome in modelos:
        t0 = time.perf_counter()
        m = construir(nome, cfg).fit(x_tr, y_tr)
        seg = time.perf_counter() - t0
        resultado[nome] = {"modelo": m, "metricas": metricas(y_te, m.predict(x_te)),
                           "segundos_treino": round(seg, 1)}
    return {"candidatos": resultado, "x_teste": x_te, "y_teste": y_te, "y_treino": y_tr}


def escolher_principal(candidatos: dict, cfg: dict) -> tuple[str, str]:
    """Random Forest é o principal. Em modo 'auto', o Gradient Boosting assume se superar o RF em
    pelo menos 2 pontos de F1 macro sem perder recall do alto (seção 5.3 da arquitetura)."""
    escolha = cfg["modelo_principal"]
    if escolha != "auto":
        return escolha, f"definido na configuração ({escolha})"
    rf = candidatos["random_forest"]["metricas"]
    gb = candidatos.get("gradient_boosting", {}).get("metricas")
    if gb and gb["f1_macro"] >= rf["f1_macro"] + 0.02 and gb["recall_alto"] >= rf["recall_alto"]:
        return "gradient_boosting", "Gradient Boosting superou o Random Forest com folga"
    return "random_forest", "Random Forest mantido como principal"
