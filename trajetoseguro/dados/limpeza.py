"""Etapa 2: limpeza e anonimização (RNF10, RNF04).

Entrada: CSV anuais si-bol, si-log e si_env (formato do Portal de Dados Abertos da PBH).
Saída: uma linha por ocorrência, sem número de boletim nem dado pessoal, com os campos
que entram na agregação.

Decisões tiradas da análise exploratória dos dados reais (2016 a 2024):
- VALOR_UPS vem zerado em quase todos os registros publicados. Quando o valor original não é
  1, 5 ou 13, o peso é reconstruído pela mesma regra da UPS a partir da severidade dos
  envolvidos (si_env) e do INDICADOR_FATALIDADE: 13 se houve vítima fatal, 5 se houve vítima
  não fatal, 1 nos demais casos.
- Coordenada 0 significa "não informada" e não descarta o registro (o local vem de si-log);
  coordenada informada fora do município descarta o registro.
- A regional HIPERCENTRO, criada nos anos recentes, é incorporada à CENTRO-SUL para manter a
  mesma divisão em todos os anos.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from trajetoseguro.comum import TIPOS_LOGRADOURO, normalizar, sem_acentos

log = logging.getLogger("trajetoseguro.limpeza")


class ErroPipeline(RuntimeError):
    """Falha explícita do pipeline: dados não são confiáveis para treino."""


# ---------------------------------------------------------------- padronização de colunas
ALIASES = {
    "numero_boletim": "boletim", "num_boletim": "boletim", "n_boletim": "boletim",
    "no_boletim": "boletim", "nr_boletim": "boletim", "n_o_boletim": "boletim",
    "data_hora_boletim": "data_hora", "data_boletim": "data_hora", "datahora_boletim": "data_hora",
    "data_hora": "data_hora",
}

# Campos pessoais de si_env que nunca passam da leitura (RNF04)
CAMPOS_PESSOAIS = {
    "nascimento", "declaracao_obito", "categoria_habilitacao", "descricao_habilitacao", "sexo",
    "idade", "cinto_seguranca", "embreagues", "embriaguez", "condutor", "passageiro",
    "n_envolvido", "cod_severidade_antiga",
}

COLUNAS_NECESSARIAS = {
    "si-bol": ["boletim", "data_hora", "desc_tipo_acidente", "desc_regional", "valor_ups",
               "indicador_fatalidade", "coordenada_x", "coordenada_y"],
    "si-log": ["boletim", "seq_logradouros", "tipo_logradouro", "nome_logradouro", "nome_bairro"],
    "si_env": ["boletim", "desc_severidade", "especie_veiculo", "pedestre"],
}

VALORES_UPS_ORIGINAIS = {0, 1, 5, 13}   # 0 = não preenchido pela BHTRANS
VALORES_UPS = (1, 5, 13)

VEICULOS = {
    "moto": {"MOTOCICLETA", "MOTONETA", "CICLOMOTOR", "TRICICLO"},
    "bicicleta": {"BICICLETA"},
    "pesado": {"ONIBUS", "MICROONIBUS", "CAMINHAO", "CAMINHAO-TRATOR", "REBOQUE", "SEMI-REBOQUE"},
    "automovel": {"AUTOMOVEL", "CAMINHONETE", "CAMIONETA", "VAN", "KOMBI", "UTILITARIO"},
}

TIPOS_ACIDENTE = ["atropelamento", "colisao", "choque", "capotamento", "queda", "outros"]


def padronizar_nome_coluna(nome: str) -> str:
    n = sem_acentos(str(nome)).strip().lower()
    n = n.replace("nº", "n").replace("n°", "n").replace("º", "")
    n = re.sub(r"[^a-z0-9]+", "_", n).strip("_")
    n = re.sub(r"^n_?o_", "n_", n)
    return ALIASES.get(n, n)


def padronizar_colunas(df: pd.DataFrame, conjunto: str) -> pd.DataFrame:
    df = df.rename(columns={c: padronizar_nome_coluna(c) for c in df.columns})
    df = df.loc[:, ~df.columns.duplicated()]
    faltando = [c for c in COLUNAS_NECESSARIAS[conjunto] if c not in df.columns]
    if faltando:
        raise ErroPipeline(f"{conjunto}: colunas esperadas ausentes após padronização: {faltando}")
    # Anonimização na leitura: campos pessoais são descartados imediatamente (RNF04)
    pessoais = [c for c in df.columns if c in CAMPOS_PESSOAIS]
    return df.drop(columns=pessoais)


def ler_csv(caminho: Path, conjunto: str) -> pd.DataFrame:
    for enc in ("utf-8", "latin1"):
        try:
            df = pd.read_csv(caminho, sep=";", dtype=str, encoding=enc, keep_default_na=False)
            break
        except UnicodeDecodeError:
            continue
    df = padronizar_colunas(df, conjunto)
    for c in df.columns:
        df[c] = df[c].str.strip()
    return df


def arquivos_por_ano(dir_brutos: Path, cfg: dict) -> dict[int, dict[str, Path]]:
    """Encontra si-bol/si-log/si_env por ano, aceitando variações como si-bol_2012."""
    achados: dict[int, dict[str, Path]] = {}
    for p in Path(dir_brutos).glob("*.csv"):
        nome = p.name.lower()
        m = re.search(r"(20\d{2})", nome)
        if not m:
            continue
        ano = int(m.group(1))
        if ano < cfg["ano_inicial"] or (cfg.get("ano_final") and ano > cfg["ano_final"]):
            continue
        for conjunto in ("si-bol", "si-log", "si_env"):
            prefixos = {conjunto, conjunto.replace("-", "_"), conjunto.replace("_", "-")}
            if any(nome.startswith(px) for px in prefixos):
                achados.setdefault(ano, {})[conjunto] = p
    return {a: c for a, c in sorted(achados.items()) if len(c) == 3}


# ---------------------------------------------------------------- limpeza de cada tabela
def _categoria_acidente(desc: pd.Series) -> pd.Series:
    d = desc.fillna("").map(normalizar)
    cat = np.select(
        [d.str.contains("ATROPELAMENTO DE PESSOA"), d.str.contains("COLISAO|ABALROAMENTO"),
         d.str.contains("CHOQUE"), d.str.contains("CAPOTAMENTO|TOMBAMENTO"), d.str.contains("QUEDA")],
        ["atropelamento", "colisao", "choque", "capotamento", "queda"], default="outros")
    return pd.Series(cat, index=desc.index)


def limpar_bol(df: pd.DataFrame, ano: int, cfg: dict, hoje: datetime, rel: dict) -> pd.DataFrame:
    n0 = len(df)
    df = df[df["boletim"] != ""].drop_duplicates("boletim")
    rel["duplicados"] += n0 - len(df)

    dt = pd.to_datetime(df["data_hora"], format="%d/%m/%Y %H:%M", errors="coerce")
    sem_data = dt.isna()
    rel["sem_data_ou_hora_invalida"] += int(sem_data.sum())
    df, dt = df[~sem_data].copy(), dt[~sem_data]
    df["dt"] = dt

    futuro = df["dt"] > pd.Timestamp(hoje)
    anterior = df["dt"].dt.year < cfg["ano_inicial"]
    rel["data_futura"] += int(futuro.sum())
    rel["ano_anterior_janela"] += int(anterior.sum())

    ups_txt = pd.to_numeric(df["valor_ups"].replace("", "0"), errors="coerce")
    ups_invalido = ~ups_txt.isin(list(VALORES_UPS_ORIGINAIS))
    rel["ups_invalido"] += int(ups_invalido.sum())
    df["ups_original"] = ups_txt

    invalidos = futuro | ups_invalido
    rel["invalidos"] += int(invalidos.sum())
    df = df[~(invalidos | anterior)].copy()

    x = pd.to_numeric(df["coordenada_x"].str.replace(",", "."), errors="coerce").fillna(0)
    y = pd.to_numeric(df["coordenada_y"].str.replace(",", "."), errors="coerce").fillna(0)
    informada = (x != 0) & (y != 0)
    dentro = x.between(*cfg["bh_utm_x"]) & y.between(*cfg["bh_utm_y"])
    fora = informada & ~dentro
    rel["coordenada_fora_bh"] += int(fora.sum())
    rel["coordenada_nao_informada"] += int((~informada).sum())
    df = df[~fora].copy()

    reg = df["desc_regional"].map(normalizar).replace({"HIPERCENTRO": "CENTRO-SUL", "": np.nan,
                                                        "NAO INFORMADO": np.nan})
    df["regional"] = reg
    df["tipo_acidente"] = _categoria_acidente(df["desc_tipo_acidente"])
    df["fatal_bol"] = df["indicador_fatalidade"].map(normalizar).eq("SIM")

    pav = df.get("pavimento", pd.Series("", index=df.index)).map(normalizar)
    df["asfalto"] = np.where(pav.isin(["", "NAO INFORMADO"]), np.nan, pav.eq("ASFALTO").astype(float))
    tempo = df.get("desc_tempo", pd.Series("", index=df.index)).map(normalizar)
    df["chuva"] = np.where(tempo.isin(["", "NAO INFORMADO"]), np.nan,
                           tempo.isin(["CHUVA", "NEBLINA"]).astype(float))
    vel = pd.to_numeric(df.get("velocidade_permitida", pd.Series("", index=df.index)), errors="coerce")
    df["velocidade"] = vel.where(vel > 0)
    sin = df.get("local_sinalizado", pd.Series("", index=df.index)).map(normalizar)
    df["sinalizado"] = np.where(sin.isin(["SIM", "NAO"]), sin.eq("SIM").astype(float), np.nan)
    df["ano_arquivo"] = ano
    return df[["boletim", "ano_arquivo", "dt", "regional", "tipo_acidente", "fatal_bol", "ups_original",
               "asfalto", "chuva", "velocidade", "sinalizado"]]


def limpar_log(df: pd.DataFrame) -> pd.DataFrame:
    df = df[df["boletim"] != ""].copy()
    df["seq"] = pd.to_numeric(df["seq_logradouros"], errors="coerce").fillna(99)
    df = df.sort_values(["boletim", "seq"]).drop_duplicates("boletim")   # logradouro principal
    tipo = df["tipo_logradouro"].map(normalizar)
    nome = df["nome_logradouro"].map(normalizar)
    via = tipo.map(lambda t: normalizar(TIPOS_LOGRADOURO.get(t, t))) + " " + nome
    df["via"] = via.where(nome.ne("") & ~nome.str.contains("NAO INFORMADO")).str.strip()
    bairro = df["nome_bairro"].map(normalizar)
    df["bairro"] = bairro.where(bairro.ne("") & ~bairro.str.contains("NAO INFORMADO"))
    return df[["boletim", "via", "bairro"]]


def limpar_env(df: pd.DataFrame) -> pd.DataFrame:
    df = df[df["boletim"] != ""].copy()
    esp = df["especie_veiculo"].map(normalizar)
    sev = df["desc_severidade"].map(normalizar)
    ped = df["pedestre"].map(normalizar)
    flags = pd.DataFrame({"boletim": df["boletim"]})
    for nome, conj in VEICULOS.items():
        flags[nome] = esp.isin(conj)
    flags["pedestre"] = ped.isin(["S", "SIM", "1"])
    flags["fatal"] = sev.eq("FATAL")
    flags["vitima"] = sev.eq("NAO FATAL")
    return flags.groupby("boletim", sort=False).any().reset_index()


# ---------------------------------------------------------------- união e consolidação
def ups_final(df: pd.DataFrame) -> pd.Series:
    derivado = np.where(df["fatal"] | df["fatal_bol"], 13, np.where(df["vitima"], 5, 1))
    original = df["ups_original"]
    return pd.Series(np.where(original.isin(VALORES_UPS), original, derivado), index=df.index).astype(int)


def limpar_ano(ano: int, arquivos: dict[str, Path], cfg: dict, hoje: datetime, rel: dict) -> pd.DataFrame:
    bol = limpar_bol(ler_csv(arquivos["si-bol"], "si-bol"), ano, cfg, hoje, rel)
    lg = limpar_log(ler_csv(arquivos["si-log"], "si-log"))
    env = limpar_env(ler_csv(arquivos["si_env"], "si_env"))
    rel["registros_lidos"] += len(bol)

    # União pelo número do boletim dentro do mesmo ano (nunca entre anos diferentes)
    df = bol.merge(lg, on="boletim", how="left").merge(env, on="boletim", how="left")
    sem_log = df["via"].isna() & df["bairro"].isna()
    sem_env = df["fatal"].isna()
    taxa = float(max(sem_log.mean(), sem_env.mean())) if len(df) else 0.0
    rel["taxa_sem_uniao"][str(ano)] = round(taxa, 4)
    if taxa > cfg["limite_sem_uniao"]:
        raise ErroPipeline(f"{ano}: {taxa:.1%} dos boletins sem correspondência entre as tabelas "
                           f"(limite {cfg['limite_sem_uniao']:.0%})")
    for c in ["moto", "bicicleta", "pesado", "automovel", "pedestre", "fatal", "vitima"]:
        df[c] = df[c].fillna(False).astype(bool)
    df["pedestre"] = df["pedestre"] | df["tipo_acidente"].eq("atropelamento")
    df["ups"] = ups_final(df)
    rel["ups_reconstruida"] += int((~df["ups_original"].isin(VALORES_UPS)).sum())
    return df.drop(columns=["boletim", "ups_original", "fatal_bol", "vitima"])   # identificador descartado


def preencher_regional(df: pd.DataFrame, rel: dict) -> pd.DataFrame:
    """Regional ausente é preenchida pela regional mais frequente do bairro."""
    moda = (df.dropna(subset=["regional", "bairro"]).groupby("bairro")["regional"]
            .agg(lambda s: s.value_counts().index[0]))
    falta = df["regional"].isna()
    df.loc[falta, "regional"] = df.loc[falta, "bairro"].map(moda)
    ainda = df["regional"].isna()
    rel["regional_preenchida_pelo_bairro"] = int(falta.sum() - ainda.sum())
    rel["sem_regional_descartado"] = int(ainda.sum())
    return df[~ainda]


def limpar(dir_brutos: Path, cfg: dict, hoje: datetime | None = None) -> tuple[pd.DataFrame, dict]:
    hoje = hoje or datetime.now()
    rel = {"registros_lidos": 0, "duplicados": 0, "sem_data_ou_hora_invalida": 0, "data_futura": 0,
           "ano_anterior_janela": 0, "ups_invalido": 0, "invalidos": 0, "coordenada_fora_bh": 0,
           "coordenada_nao_informada": 0, "ups_reconstruida": 0, "taxa_sem_uniao": {}}
    arquivos = arquivos_por_ano(dir_brutos, cfg)
    if not arquivos:
        raise ErroPipeline(f"nenhum ano completo (si-bol, si-log e si_env) em {dir_brutos}")
    partes = [limpar_ano(ano, arqs, cfg, hoje, rel) for ano, arqs in arquivos.items()]
    df = pd.concat(partes, ignore_index=True)

    total = rel["registros_lidos"] + rel["invalidos"]
    if total and rel["invalidos"] / total > cfg["limite_registros_invalidos"]:
        raise ErroPipeline(
            f"{rel['invalidos']} registros com UPS fora de {sorted(VALORES_UPS_ORIGINAIS)} ou data futura "
            f"({rel['invalidos'] / total:.1%}); possível dado corrompido ou envenenado, treino interrompido")

    df = preencher_regional(df, rel)
    df["ano"] = df["dt"].dt.year.astype(int)
    df["dia"] = df["dt"].dt.dayofweek.astype(int)                # 0 = segunda
    df["faixa"] = (df["dt"].dt.hour // cfg["faixas_horas"]).astype(int)
    df["data"] = df["dt"].dt.date
    df = df.drop(columns=["dt", "ano_arquivo"])
    rel["registros_finais"] = len(df)
    rel["anos"] = sorted(int(a) for a in df["ano"].unique())
    rel["data_mais_recente"] = str(max(df["data"]))
    log.info("limpeza: %s", rel)
    return df, rel
