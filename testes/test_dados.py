"""Seção 3.3 do Plano de Testes: dados e rótulo (TM-01 a TM-10)."""

from __future__ import annotations

import shutil

import numpy as np
import pandas as pd
import pytest

import gerador
from conftest import HOJE, cfg_teste
from trajetoseguro.comum import chave_busca, normalizar, titulo
from trajetoseguro.dados import agregacao as ag
from trajetoseguro.dados import coleta, limpeza
from trajetoseguro.dados.limpeza import CAMPOS_PESSOAIS, ErroPipeline


def test_tm01_duplicados_removidos(brutos, tmp_path):
    cfg = cfg_teste(tmp_path, brutos)
    rel = {"duplicados": 0, "sem_data_ou_hora_invalida": 0, "data_futura": 0, "ano_anterior_janela": 0,
           "ups_invalido": 0, "invalidos": 0, "coordenada_fora_bh": 0, "coordenada_nao_informada": 0}
    arq = limpeza.arquivos_por_ano(brutos, cfg)[2016]["si-bol"]
    bruto = limpeza.ler_csv(arq, "si-bol")
    assert bruto["boletim"].duplicated().sum() >= 15          # a massa tem duplicados de propósito
    limpo = limpeza.limpar_bol(bruto, 2016, cfg, HOJE, rel)
    assert not limpo["boletim"].duplicated().any()
    assert rel["duplicados"] >= 15


def test_tm02_data_hora_e_coordenadas_invalidas_descartadas(ocorrencias):
    df, rel = ocorrencias
    anos = 6
    assert rel["sem_data_ou_hora_invalida"] == 6 * anos       # data vazia ou 25:61
    assert rel["coordenada_fora_bh"] == 4 * anos
    assert rel["coordenada_nao_informada"] > 0                # coordenada 0 não descarta (decisão documentada)
    assert df["data"].notna().all()


def test_tm03_nomes_de_coluna_padronizados(tmp_path):
    # 2017 tem colunas com outro padrão de nome e arquivo "si-bol_2017"
    d = gerador.gerar(tmp_path / "b", anos=[2016, 2017])
    cfg = cfg_teste(tmp_path, d)
    arquivos = limpeza.arquivos_por_ano(d, cfg)
    assert set(arquivos) == {2016, 2017}
    assert arquivos[2017]["si-bol"].name == "si-bol_2017.csv"
    for conjunto in ("si-bol", "si-log", "si_env"):
        a = limpeza.ler_csv(arquivos[2016][conjunto], conjunto)
        b = limpeza.ler_csv(arquivos[2017][conjunto], conjunto)
        for col in limpeza.COLUNAS_NECESSARIAS[conjunto]:
            assert col in a.columns and col in b.columns
    df, _ = limpeza.limpar(d, cfg, hoje=HOJE)
    assert set(df["ano"]) == {2016, 2017}


def test_tm03_coluna_obrigatoria_ausente_falha_explicitamente():
    df = pd.DataFrame({"NUMERO_BOLETIM": ["1"], "DATA HORA_BOLETIM": ["01/01/2020 10:00"]})
    with pytest.raises(ErroPipeline, match="ausentes"):
        limpeza.padronizar_colunas(df, "si-bol")


def test_tm04_sem_campos_pessoais_nem_boletim(ocorrencias, pipeline_executado):
    df, _ = ocorrencias
    proibidos = CAMPOS_PESSOAIS | {"boletim", "numero_boletim", "num_boletim"}
    assert not (set(df.columns) & proibidos)
    cfg, rel = pipeline_executado
    from trajetoseguro.modelo.versionamento import caminho_versao, versao_atual
    d = caminho_versao(cfg["dir_artefatos"], versao_atual(cfg["dir_artefatos"]))
    agregados = pd.read_parquet(d / "agregados.parquet")
    assert not (set(agregados.columns) & proibidos)
    texto = (d / "catalogo.json").read_text(encoding="utf-8") + (d / "metadata.json").read_text(encoding="utf-8")
    assert "01/01/1980" not in texto and "-001" not in texto     # nascimento e nº de boletim da massa


def test_tm05_indice_de_severidade_calculado_a_mao():
    catalogo = {"regional": {"OESTE": {"regional": "OESTE"}}, "bairro": {}, "via": {}}
    base = pd.DataFrame([
        {"nivel": "regional", "local": "OESTE", "dia": 0, "faixa": 2, "ano": 2020, "ups_soma": 1 + 5 + 13},
    ])
    cfg = {"faixas_horas": 3, "semanas_ano": 52}
    idx = ag.indice_ano(base, 2020, catalogo, cfg)
    assert idx.loc[("regional", "OESTE", 0, 2)] == pytest.approx(19 / 52)
    assert idx.loc[("regional", "OESTE", 1, 2)] == 0


def test_tm05_ups_reconstruida_pela_severidade():
    df = pd.DataFrame({"ups_original": [0, 0, 0, 5, 13], "fatal": [True, False, False, False, False],
                       "fatal_bol": [False, False, True, False, False], "vitima": [True, True, False, False, False]})
    assert limpeza.ups_final(df).tolist() == [13, 5, 13, 5, 13]
    df2 = pd.DataFrame({"ups_original": [0], "fatal": [False], "fatal_bol": [False], "vitima": [False]})
    assert limpeza.ups_final(df2).tolist() == [1]


def test_tm06_classes_nos_cortes_exatos():
    cortes = {"via": {"p_medio": 0.1, "p_alto": 0.3, "base": "todos"}}
    indice = pd.Series([0.0, 0.1, 0.1000001, 0.3, 0.3000001])
    nivel = pd.Series(["via"] * 5)
    # regra documentada: baixo <= P50 < médio <= P85 < alto
    assert ag.classificar(indice, nivel, cortes).tolist() == ["baixo", "baixo", "medio", "medio", "alto"]
    assert ag.classificar(indice, nivel, cortes).tolist() == ag.classificar(indice, nivel, cortes).tolist()


def test_tm06_cortes_degenerados_usam_grupos_com_ocorrencia():
    idx = pd.DataFrame({"nivel": ["via"] * 100, "indice_rotulo": [0.0] * 90 + list(np.linspace(0.1, 1, 10))})
    c = ag.calcular_cortes(idx, {"percentil_medio": 50, "percentil_alto": 85})
    assert c["via"]["p_alto"] > c["via"]["p_medio"] and c["via"]["base"] == "grupos com ocorrência"


def test_tm07_vazamento_recusado():
    with pytest.raises(ErroPipeline, match="vazamento"):
        ag.verificar_sem_vazamento([2018, 2019, 2020], 2020)
    ag.verificar_sem_vazamento([2018, 2019], 2020)


def test_tm07_atributos_so_de_anos_anteriores(ocorrencias, tmp_path, brutos):
    df, rel = ocorrencias
    cfg = cfg_teste(tmp_path, brutos)
    cat = ag.montar_catalogo(df, cfg)
    base = ag.base_anual(df, cat)
    ex = ag.montar_exemplos(base, [2020], cat, cfg, rel["anos"])
    # recalculando só com 2016-2019 tem que dar exatamente o mesmo atributo
    esperado = ag.atributos(base[base["ano"] < 2020], [2016, 2017, 2018, 2019], cat, cfg)
    pd.testing.assert_series_equal(ex["ocorr_ano"].reset_index(drop=True),
                                   esperado["ocorr_ano"].reset_index(drop=True), check_names=False)
    # mudar os dados de 2020 não muda os atributos do rótulo 2020
    base2 = base.copy()
    base2.loc[base2["ano"] == 2020, "n"] *= 10
    ex2 = ag.montar_exemplos(base2, [2020], cat, cfg, rel["anos"])
    assert np.allclose(ex["ocorr_ano"], ex2["ocorr_ano"])


def test_tm08_particao_temporal(pipeline_executado):
    _, rel = pipeline_executado
    e3 = rel["etapas"]["3_atributos"]
    assert e3["ano_teste"] == 2021
    assert all(a < e3["ano_teste"] for a in e3["anos_rotulo_treino"])
    assert e3["ano_teste"] not in e3["anos_rotulo_treino"]


def test_tm09_distribuicao_de_classes_registrada(pipeline_executado):
    _, rel = pipeline_executado
    e3 = rel["etapas"]["3_atributos"]
    for chave in ("distribuicao_treino", "distribuicao_teste"):
        assert set(e3[chave]) == {"baixo", "medio", "alto"}
        assert sum(e3[chave].values()) == pytest.approx(1, abs=1e-3)
    assert "classe_abaixo_de_5pct" in e3


def test_tm10_coleta_detecta_ano_novo(tmp_path):
    def falso_ckan(arquivos_por_conjunto):
        def obter(url):
            pacote = url.split("id=")[1]
            conj = {v: k for k, v in cfg["conjuntos"].items()}[pacote]
            return {"result": {"resources": [
                {"name": f"{conj}-{a}", "format": "CSV", "url": f"http://x/{conj}-{a}.csv",
                 "last_modified": m, "id": f"{conj}{a}"} for a, m in arquivos_por_conjunto
            ] + [{"name": "dicionario-tabela", "format": "CSV", "url": "u", "last_modified": "", "id": "d"}]}}
        return obter

    cfg = cfg_teste(tmp_path, tmp_path / "brutos")
    antes = coleta.listar_recursos(cfg, falso_ckan([(2015, "a"), (2016, "a"), (2017, "a")]))
    assert {r.ano for r in antes} == {2016, 2017}                    # 2015 fica fora da janela
    estado = {r.arquivo: {"modificado": r.modificado} for r in antes}
    (tmp_path / "brutos").mkdir()
    for r in antes:
        (tmp_path / "brutos" / r.arquivo).write_text("x")
    assert coleta.detectar_novidades(antes, estado, tmp_path / "brutos") == []
    depois = coleta.listar_recursos(cfg, falso_ckan([(2016, "a"), (2017, "b"), (2018, "a")]))
    novos = coleta.detectar_novidades(depois, estado, tmp_path / "brutos")
    assert {(r.conjunto, r.ano) for r in novos} == {(c, a) for c in ("si-bol", "si-log", "si_env")
                                                    for a in (2017, 2018)}


def test_tm10_ano_novo_gera_novos_artefatos(tmp_path):
    from trajetoseguro import pipeline
    from trajetoseguro.modelo import versionamento as ver
    d = gerador.gerar(tmp_path / "b", anos=range(2016, 2021), ano_colunas_alternativas=None)
    cfg = cfg_teste(tmp_path, d, rf_arvores=15)
    r1 = pipeline.executar(cfg, hoje=HOJE)
    assert r1["etapas"]["3_atributos"]["ano_teste"] == 2020
    gerador.gerar(tmp_path / "novo", anos=[2021], ano_colunas_alternativas=None)
    for p in (tmp_path / "novo").glob("*.csv"):
        shutil.copy(p, d / p.name)
    r2 = pipeline.executar(cfg, hoje=HOJE)
    assert r2["etapas"]["3_atributos"]["ano_teste"] == 2021
    assert r2["etapas"]["5_versionamento"]["versao_candidata"] != r1["etapas"]["5_versionamento"]["versao_candidata"]
    assert len(list((tmp_path / "artefatos" / "relatorios").glob("*.json"))) == 2
    if r2["etapas"]["5_versionamento"]["promovido"]:
        meta = ver.ler_metadata(ver.caminho_versao(cfg["dir_artefatos"], ver.versao_atual(cfg["dir_artefatos"])))
        assert meta["periodo_dados"] == "2016 a 2021"


def test_normalizacao_de_texto():
    assert normalizar("  Santa  Lúcia ") == "SANTA LUCIA"
    assert chave_busca("Av. Afonso Pena") == "avenida afonso pena"
    assert titulo("AVENIDA DO CONTORNO") == "Avenida do Contorno"
    assert titulo("CENTRO-SUL") == "Centro-Sul"
