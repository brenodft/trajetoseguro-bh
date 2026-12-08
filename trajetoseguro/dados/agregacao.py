"""Etapa 3: atributos e rótulo de risco (RF05).

Um grupo é (nível, local, dia da semana, faixa de horário), com nível em via, bairro ou regional.
O índice de severidade de um grupo em um ano é a soma das UPS das ocorrências / 52.
O rótulo do ano Y é o índice de Y convertido em baixo/médio/alto por percentis calculados
somente nos dados de treino, separados por nível (uma regional sempre teria mais ocorrências
que uma rua; comparar níveis diferentes no mesmo corte deixaria toda regional como "alto").

Os atributos de um grupo para o rótulo do ano Y vêm apenas dos anos anteriores a Y.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from trajetoseguro.comum import CLASSES, NIVEIS
from trajetoseguro.dados.limpeza import ErroPipeline, TIPOS_ACIDENTE

ENVOLVIDOS = ["moto", "bicicleta", "pedestre", "pesado"]

ATRIBUTOS_CATEGORICOS = ["nivel", "regional", "dia", "faixa"]
ATRIBUTOS_NUMERICOS = (
    ["pico", "fim_de_semana", "ocorr_ano", "indice_hist", "indice_ultimo", "tendencia",
     "indice_local", "indice_regional_ctx"]
    + [f"prop_{t}" for t in TIPOS_ACIDENTE if t != "outros"]
    + [f"prop_{e}" for e in ENVOLVIDOS]
    + ["prop_fatal", "prop_asfalto", "vel_media", "prop_chuva"]
)
ATRIBUTOS = ATRIBUTOS_CATEGORICOS + ATRIBUTOS_NUMERICOS


# ---------------------------------------------------------------- catálogo de locais
def montar_catalogo(df: pd.DataFrame, cfg: dict) -> dict:
    """Locais consultáveis: todas as regionais, bairros e vias com histórico mínimo."""
    def moda(s):
        return s.value_counts().index[0]

    bairros = df.dropna(subset=["bairro"]).groupby("bairro").agg(
        n=("ups", "size"), regional=("regional", moda))
    bairros = bairros[bairros["n"] >= cfg["min_ocorrencias_bairro_catalogo"]]
    vias = df.dropna(subset=["via"]).groupby("via").agg(
        n=("ups", "size"), regional=("regional", moda),
        bairro=("bairro", lambda s: moda(s.dropna()) if s.notna().any() else None))
    vias = vias[vias["n"] >= cfg["min_ocorrencias_via_catalogo"]]
    vias.loc[~vias["bairro"].isin(bairros.index), "bairro"] = None
    regionais = df.groupby("regional").size()
    return {
        "regional": {r: {"regional": r, "n": int(n)} for r, n in regionais.items()},
        "bairro": {b: {"regional": v.regional, "n": int(v.n)} for b, v in bairros.iterrows()},
        "via": {v: {"regional": x.regional, "bairro": x.bairro, "n": int(x.n)} for v, x in vias.iterrows()},
    }


# ---------------------------------------------------------------- base anual por grupo
SOMAS = ["n", "ups_soma", "fatal", "asfalto_s", "asfalto_c", "vel_s", "vel_c", "chuva_s", "chuva_c"] + \
        [f"t_{t}" for t in TIPOS_ACIDENTE] + [f"e_{e}" for e in ENVOLVIDOS]


def base_anual(df: pd.DataFrame, catalogo: dict) -> pd.DataFrame:
    """Somas por (nível, local, dia, faixa, ano). Grupos sem ocorrência ficam implícitos (zero)."""
    x = df.copy()
    x["n"] = 1
    x["ups_soma"] = x["ups"]
    x["fatal"] = (x["ups"] == 13).astype(int)
    for t in TIPOS_ACIDENTE:
        x[f"t_{t}"] = (x["tipo_acidente"] == t).astype(int)
    for e in ENVOLVIDOS:
        x[f"e_{e}"] = x[e].astype(int)
    for col, nome in (("asfalto", "asfalto"), ("velocidade", "vel"), ("chuva", "chuva")):
        x[f"{nome}_s"] = x[col].fillna(0)
        x[f"{nome}_c"] = x[col].notna().astype(int)

    partes = []
    for nivel in NIVEIS:
        locais = set(catalogo[nivel])
        y = x[x[nivel].isin(locais)]
        g = y.groupby([nivel, "dia", "faixa", "ano"])[SOMAS].sum().reset_index()
        g = g.rename(columns={nivel: "local"})
        g.insert(0, "nivel", nivel)
        partes.append(g)
    return pd.concat(partes, ignore_index=True)


def grade(catalogo: dict, n_faixas: int) -> pd.DataFrame:
    linhas = [(nivel, local, dia, faixa)
              for nivel in NIVEIS for local in catalogo[nivel]
              for dia in range(7) for faixa in range(n_faixas)]
    g = pd.DataFrame(linhas, columns=["nivel", "local", "dia", "faixa"])
    g["regional"] = [catalogo[n][l]["regional"] for n, l in zip(g["nivel"], g["local"])]
    return g


CHAVE = ["nivel", "local", "dia", "faixa"]


def atributos(base: pd.DataFrame, anos: list[int], catalogo: dict, cfg: dict) -> pd.DataFrame:
    """Atributos de todos os grupos usando somente os anos informados."""
    if not anos:
        raise ErroPipeline("janela de atributos vazia")
    n_faixas = 24 // cfg["faixas_horas"]
    semanas = cfg["semanas_ano"]
    n_anos = len(anos)
    b = base[base["ano"].isin(anos)]
    soma = b.groupby(CHAVE)[SOMAS].sum()
    ultimo = b[b["ano"] == max(anos)].groupby(CHAVE)["ups_soma"].sum().rename("ups_ultimo")

    g = grade(catalogo, n_faixas).set_index(CHAVE)
    g = g.join(soma).join(ultimo)
    g[SOMAS + ["ups_ultimo"]] = g[SOMAS + ["ups_ultimo"]].fillna(0)
    g = g.reset_index()

    n = g["n"]
    seguro = n.where(n > 0, 1)
    g["n_hist"] = n.astype(int)
    g["ocorr_ano"] = n / n_anos
    g["indice_hist"] = g["ups_soma"] / semanas / n_anos
    g["indice_ultimo"] = g["ups_ultimo"] / semanas
    g["tendencia"] = g["indice_ultimo"] - g["indice_hist"]
    for t in TIPOS_ACIDENTE:
        if t != "outros":
            g[f"prop_{t}"] = g[f"t_{t}"] / seguro
    for e in ENVOLVIDOS:
        g[f"prop_{e}"] = g[f"e_{e}"] / seguro
    g["prop_fatal"] = g["fatal"] / seguro
    g["prop_asfalto"] = (g["asfalto_s"] / g["asfalto_c"]).where(g["asfalto_c"] > 0)
    g["vel_media"] = (g["vel_s"] / g["vel_c"]).where(g["vel_c"] > 0)
    g["prop_chuva"] = (g["chuva_s"] / g["chuva_c"]).where(g["chuva_c"] > 0)
    g["pico"] = (g["faixa"].isin(cfg["faixas_pico"]) & (g["dia"] < 5)).astype(int)
    g["fim_de_semana"] = (g["dia"] >= 5).astype(int)

    # contexto: intensidade média do local (todas as faixas) e da regional no mesmo dia/faixa
    g["indice_local"] = g.groupby(["nivel", "local"])["indice_hist"].transform("mean")
    reg = g[g["nivel"] == "regional"].set_index(["local", "dia", "faixa"])["indice_hist"]
    idx = pd.MultiIndex.from_arrays([g["regional"], g["dia"], g["faixa"]])
    g["indice_regional_ctx"] = reg.reindex(idx).to_numpy()

    return g[CHAVE + ["regional", "n_hist"] + ATRIBUTOS_NUMERICOS]


# ---------------------------------------------------------------- rótulo
def indice_ano(base: pd.DataFrame, ano: int, catalogo: dict, cfg: dict) -> pd.Series:
    n_faixas = 24 // cfg["faixas_horas"]
    g = grade(catalogo, n_faixas).set_index(CHAVE)
    soma = base[base["ano"] == ano].groupby(CHAVE)["ups_soma"].sum()
    return (soma.reindex(g.index).fillna(0) / cfg["semanas_ano"]).rename("indice_rotulo")


def calcular_cortes(indices: pd.DataFrame, cfg: dict) -> dict:
    """Percentis por nível, calculados só no treino. Se P50 empata com P85 (muitos zeros),
    os cortes passam a ser calculados entre os grupos com ocorrência, e a decisão é registrada."""
    cortes = {}
    for nivel, s in indices.groupby("nivel")["indice_rotulo"]:
        p_m, p_a = np.percentile(s, [cfg["percentil_medio"], cfg["percentil_alto"]])
        base = "todos os grupos"
        if p_a <= p_m:
            pos = s[s > 0]
            p_m, p_a = np.percentile(pos, [cfg["percentil_medio"], cfg["percentil_alto"]])
            base = "grupos com ocorrência"
        cortes[nivel] = {"p_medio": float(p_m), "p_alto": float(p_a), "base": base}
    return cortes


def classificar(indice: pd.Series, nivel: pd.Series, cortes: dict) -> pd.Series:
    """baixo: índice <= P50; médio: P50 < índice <= P85; alto: índice > P85."""
    p_m = nivel.map({k: v["p_medio"] for k, v in cortes.items()})
    p_a = nivel.map({k: v["p_alto"] for k, v in cortes.items()})
    cls = np.where(indice > p_a, "alto", np.where(indice > p_m, "medio", "baixo"))
    return pd.Series(cls, index=indice.index)


def montar_exemplos(base: pd.DataFrame, anos_rotulo: list[int], catalogo: dict, cfg: dict,
                    anos_disponiveis: list[int]) -> pd.DataFrame:
    """Uma linha por (grupo, ano do rótulo): atributos dos anos < rótulo + índice do ano do rótulo."""
    partes = []
    for ano in anos_rotulo:
        anos_attr = [a for a in anos_disponiveis if a < ano]
        verificar_sem_vazamento(anos_attr, ano)
        x = atributos(base, anos_attr, catalogo, cfg).set_index(CHAVE)
        x = x.join(indice_ano(base, ano, catalogo, cfg)).reset_index()
        x["ano_rotulo"] = ano
        partes.append(x)
    return pd.concat(partes, ignore_index=True)


def verificar_sem_vazamento(anos_atributos: list[int], ano_rotulo: int) -> None:
    if not anos_atributos:
        raise ErroPipeline(f"sem anos de histórico antes de {ano_rotulo}")
    if max(anos_atributos) >= ano_rotulo:
        raise ErroPipeline(f"vazamento: atributos de {max(anos_atributos)} usados para rótulo de {ano_rotulo}")


def distribuicao(cls: pd.Series) -> dict:
    vc = cls.value_counts(normalize=True)
    return {c: round(float(vc.get(c, 0.0)), 4) for c in CLASSES}
