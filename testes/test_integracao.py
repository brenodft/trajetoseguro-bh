"""Seção 4 do Plano de Testes: integração do modelo com a aplicação (TI-01 a TI-21)."""

from __future__ import annotations

import ast
import json
import logging
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from conftest import RAIZ, cfg_teste, consulta_valida
from trajetoseguro.comum import CLASSES, DIAS
from trajetoseguro.dados import agregacao as ag
from trajetoseguro.interface.app import criar_app
from trajetoseguro.modelo import versionamento as ver
from trajetoseguro.modelo.frases import frase
from trajetoseguro.modelo.inferencia import ErroArtefato, Motor


class Duble:
    """Modelo dublê: mesma interface do pipeline real, retorno fixo e controlado."""

    def __init__(self, real, classe="alto"):
        self.named_steps = {"pre": real.named_steps["pre"], "clf": self}
        self.classes_ = np.array(["alto", "baixo", "medio"])
        self.fixo = {"alto": [0.7, 0.1, 0.2], "baixo": [0.1, 0.8, 0.1], "medio": [0.2, 0.2, 0.6]}[classe]
        self.chamadas = 0
        self.xs = []

    def predict_proba(self, x):
        self.chamadas += 1
        self.xs.append(x)
        return np.array([self.fixo] * len(x))

    def predict(self, x):
        return np.array([self.classes_[int(np.argmax(self.fixo))]] * len(x))


def motor_com(motor_real: Motor, modelo, agregados=None) -> Motor:
    ag_df = motor_real.agregados.reset_index() if agregados is None else agregados
    return Motor(modelo, ag_df, motor_real.catalogo, motor_real.metadata)


def app_com(cfg, motor, **extra):
    c = dict(cfg)
    c.update(extra)
    return TestClient(criar_app(cfg=c, motor=motor))


def dia_txt(i):
    return DIAS[int(i)]


def achar_fallback(motor, alvo: str):
    """Procura (via, dia, faixa, minimo) em que a via não atinge o mínimo e o nível `alvo` atinge,
    com os níveis intermediários abaixo do mínimo."""
    agr = motor.agregados
    for via, info in motor.catalogo["via"].items():
        for dia in range(7):
            for faixa in range(8):
                nv = agr.loc[("via", via, dia, faixa), "n_hist"]
                nb = agr.loc[("bairro", info["bairro"], dia, faixa), "n_hist"] if info.get("bairro") else -1
                nr = agr.loc[("regional", info["regional"], dia, faixa), "n_hist"]
                if alvo == "bairro" and nb > nv:
                    return via, dia, faixa, int(nb)
                if alvo == "regional" and nr > max(nv, nb):
                    return via, dia, faixa, int(nr)
                if alvo == "nenhum" and nr > 0:
                    return via, dia, faixa, int(max(nv, nb, nr)) + 1
    pytest.skip("massa sem caso de fallback")


# ------------------------------------------------------------------ TI-01 / TI-02
def test_ti01_artefatos_carregados_uma_vez(pipeline_executado, motor, monkeypatch):
    cfg, _ = pipeline_executado
    c = TestClient(criar_app(cfg=cfg, motor=motor))
    import joblib
    import pandas as pd
    monkeypatch.setattr(joblib, "load", lambda *a, **k: (_ for _ in ()).throw(AssertionError("recarregou")))
    monkeypatch.setattr(pd, "read_parquet", lambda *a, **k: (_ for _ in ()).throw(AssertionError("recarregou")))
    r = c.post("/api/risco", json=consulta_valida(motor))
    assert r.status_code == 200 and motor.carregamentos == 1


@pytest.mark.parametrize("estrago", ["ausente", "corrompido", "atual_inexistente"])
def test_ti02_artefato_ausente_ou_corrompido_impede_subida(pipeline_executado, tmp_path, estrago):
    cfg, _ = pipeline_executado
    dest = tmp_path / "art"
    shutil.copytree(cfg["dir_artefatos"], dest)
    v = ver.versao_atual(dest)
    m = ver.caminho_versao(dest, v) / "modelo.joblib"
    if estrago == "ausente":
        m.unlink()
    elif estrago == "corrompido":
        m.write_bytes(b"nao sou um modelo")
    else:
        (dest / "ATUAL").write_text("v2000.01.1")
    with pytest.raises(ErroArtefato):
        criar_app(dir_artefatos=dest, cfg={**cfg, "dir_artefatos": str(dest)})


# ------------------------------------------------------------------ TI-03 a TI-06
def test_ti03_consulta_valida_modelo_real(cliente, motor):
    r = cliente.post("/api/risco", json=consulta_valida(motor))
    assert r.status_code == 200
    j = r.json()
    assert j["status"] == "ok" and j["risco"]["classe"] in CLASSES
    assert sum(j["risco"]["probabilidades"].values()) == pytest.approx(1, abs=1e-3)
    assert len(j["motivos"]) == 3
    assert j["modelo"]["versao"] and j["modelo"]["data_dados"]


def test_ti04_determinismo(cliente, motor):
    q = consulta_valida(motor)
    respostas = [cliente.post("/api/risco", json=q).json() for _ in range(10)]
    assert all(r["risco"] == respostas[0]["risco"] for r in respostas)
    assert all(r["motivos"] == respostas[0]["motivos"] for r in respostas)


def test_ti05_classe_e_a_de_maior_probabilidade(cliente, motor):
    agr = motor.agregados.reset_index()
    amostra = agr[agr["n_hist"] >= 8].sample(30, random_state=1)
    for _, l in amostra.iterrows():
        q = {"tipo_local": l["nivel"], "local": motor.catalogo[l["nivel"]][l["local"]]["nome"],
             "dia": dia_txt(l["dia"]), "faixa": int(l["faixa"])}
        j = cliente.post("/api/risco", json=q).json()
        probs = j["risco"]["probabilidades"]
        assert j["risco"]["classe"] == max(probs, key=probs.get)


@pytest.mark.parametrize("classe,rotulo", [("alto", "Alto"), ("medio", "Médio"), ("baixo", "Baixo")])
def test_ti06_duble_classe_nao_e_transformada(pipeline_executado, motor, classe, rotulo):
    cfg, _ = pipeline_executado
    c = app_com(cfg, motor_com(motor, Duble(motor.modelo, classe)))
    j = c.post("/api/risco", json=consulta_valida(motor)).json()
    assert j["risco"]["classe"] == classe and j["risco"]["rotulo"] == rotulo
    css = (RAIZ / "trajetoseguro/interface/static/estilo.css").read_text(encoding="utf-8")
    assert f".risco-{classe} .selo" in css


# ------------------------------------------------------------------ TI-07 a TI-12: suficiência de dados
def test_ti07_via_sobe_para_bairro(pipeline_executado, motor):
    cfg, _ = pipeline_executado
    via, dia, faixa, minimo = achar_fallback(motor, "bairro")
    c = app_com(cfg, motor, min_ocorrencias=minimo)
    j = c.post("/api/risco", json={"tipo_local": "via", "local": motor.catalogo["via"][via]["nome"],
                                   "dia": dia_txt(dia), "faixa": faixa}).json()
    assert j["status"] == "ok" and j["nivel_usado"] == "bairro" and j["subiu_nivel"]
    assert "bairro" in j["aviso_nivel"]


def test_ti08_via_e_bairro_sobem_para_regional(pipeline_executado, motor):
    cfg, _ = pipeline_executado
    via, dia, faixa, minimo = achar_fallback(motor, "regional")
    c = app_com(cfg, motor, min_ocorrencias=minimo)
    j = c.post("/api/risco", json={"tipo_local": "via", "local": motor.catalogo["via"][via]["nome"],
                                   "dia": dia_txt(dia), "faixa": faixa}).json()
    assert j["status"] == "ok" and j["nivel_usado"] == "regional" and "regional" in j["aviso_nivel"]


def test_ti09_dados_insuficientes_sem_chamar_modelo(pipeline_executado, motor):
    cfg, _ = pipeline_executado
    via, dia, faixa, minimo = achar_fallback(motor, "nenhum")
    duble = Duble(motor.modelo)
    c = app_com(cfg, motor_com(motor, duble), min_ocorrencias=minimo)
    j = c.post("/api/risco", json={"tipo_local": "via", "local": motor.catalogo["via"][via]["nome"],
                                   "dia": dia_txt(dia), "faixa": faixa}).json()
    assert j["status"] == "dados_insuficientes"
    assert "risco" not in j and "motivos" not in j
    assert duble.chamadas == 0


def test_ti10_limite_minimo_vem_da_configuracao(pipeline_executado, motor):
    cfg, _ = pipeline_executado
    q = consulta_valida(motor, "via")
    linha = motor.agregados.loc[("via", next(k for k, v in motor.catalogo["via"].items() if v["nome"] == q["local"]),
                                 DIAS.index(q["dia"]), q["faixa"])]
    n = int(linha["n_hist"])
    assert app_com(cfg, motor, min_ocorrencias=n).post("/api/risco", json=q).json()["nivel_usado"] == "via"
    j = app_com(cfg, motor, min_ocorrencias=n + 1).post("/api/risco", json=q).json()
    assert j.get("nivel_usado") != "via"


def test_ti10_limite_por_variavel_de_ambiente(monkeypatch):
    from trajetoseguro import config
    monkeypatch.setenv("TS_MIN_OCORRENCIAS", "23")
    assert config.carregar()["min_ocorrencias"] == 23


def test_ti11_atributos_entregues_sao_os_do_grupo(pipeline_executado, motor):
    cfg, _ = pipeline_executado
    duble = Duble(motor.modelo)
    c = app_com(cfg, motor_com(motor, duble))
    q = consulta_valida(motor, "bairro")
    c.post("/api/risco", json=q)
    chave = next(k for k, v in motor.catalogo["bairro"].items() if v["nome"] == q["local"])
    esperado = motor.agregados.loc[("bairro", chave, DIAS.index(q["dia"]), q["faixa"])]
    x = duble.xs[0].iloc[0]          # 1ª chamada = inferência (as seguintes são da explicação)
    assert x["nivel"] == "bairro" and int(x["dia"]) == DIAS.index(q["dia"]) and int(x["faixa"]) == q["faixa"]
    for a in ag.ATRIBUTOS_NUMERICOS:
        if np.isnan(esperado[a]):
            assert np.isnan(x[a])
        else:
            assert x[a] == pytest.approx(esperado[a])


def test_ti12_grupo_inexistente_vira_dados_insuficientes(pipeline_executado, motor):
    cfg, _ = pipeline_executado
    q = consulta_valida(motor, "regional")
    agr = motor.agregados.reset_index()
    agr = agr[~((agr["dia"] == DIAS.index(q["dia"])) & (agr["faixa"] == q["faixa"]))]
    c = app_com(cfg, motor_com(motor, motor.modelo, agr))
    r = c.post("/api/risco", json=q)
    assert r.status_code == 200 and r.json()["status"] == "dados_insuficientes"


# ------------------------------------------------------------------ TI-13 a TI-15: explicação
def test_ti13_tres_fatores_ordenados_e_validos(motor):
    linha = motor.linha(*motor.agregados.reset_index().sort_values("n_hist").iloc[-1][["nivel", "local", "dia", "faixa"]])
    classe, _ = motor.prever(linha)
    fatores = motor.explicar(linha, classe)
    assert len(fatores) == 3
    contrib = [f["contribuicao"] for f in fatores]
    assert contrib == sorted(contrib, reverse=True)
    assert all(f["atributo"] in ag.ATRIBUTOS for f in fatores)
    assert motor.explicador.metodo == "shap"


def test_ti14_fatores_empurram_para_a_classe(motor):
    agr = motor.agregados.reset_index()
    vistos = 0
    for _, l in agr[agr["n_hist"] >= 8].iterrows():
        linha = motor.linha(l["nivel"], l["local"], int(l["dia"]), int(l["faixa"]))
        classe, _ = motor.prever(linha)
        if classe != "alto":
            continue
        assert motor.explicar(linha, classe)[0]["contribuicao"] > 0
        assert all(f["contribuicao"] > 0 for f in motor.explicar(linha, classe)[:2])
        vistos += 1
        if vistos >= 10:
            break
    assert vistos > 0


def test_ti15_toda_chave_tem_frase_sem_nome_tecnico(motor, cliente):
    linha = motor.agregados.reset_index().iloc[0].to_dict()
    ref = motor.metadata["referencias"]["via"]
    for a in ag.ATRIBUTOS:
        txt = frase(a, linha, ref, 2024)
        assert txt and not re.search(r"[a-z]+_[a-z]+", txt), (a, txt)
    j = cliente.post("/api/risco", json=consulta_valida(motor)).json()
    tecnicos = set(ag.ATRIBUTOS) | {"n_hist", "indice_rotulo"}
    for m in j["motivos"]:
        assert not any(t in m for t in tecnicos if "_" in t)


# ------------------------------------------------------------------ TI-16 / TI-17: tempo
def test_ti16_p95_ate_3s_em_50_consultas(cliente, motor):
    agr = motor.agregados.reset_index()
    amostra = agr[agr["n_hist"] >= 8].sample(50, random_state=2, replace=True)
    tempos = []
    for _, l in amostra.iterrows():
        q = {"tipo_local": l["nivel"], "local": motor.catalogo[l["nivel"]][l["local"]]["nome"],
             "dia": dia_txt(l["dia"]), "faixa": int(l["faixa"])}
        t0 = time.perf_counter()
        assert cliente.post("/api/risco", json=q).status_code == 200
        tempos.append(time.perf_counter() - t0)
    p95 = float(np.percentile(tempos, 95))
    print(f"\nTI-16 p95={p95 * 1000:.0f} ms, mediana={np.median(tempos) * 1000:.0f} ms")
    assert p95 <= 3.0


def test_ti17_primeiro_acesso_registrado(pipeline_executado, motor):
    cfg, _ = pipeline_executado
    t0 = time.perf_counter()
    c = TestClient(criar_app(cfg=cfg))
    r = c.post("/api/risco", json=consulta_valida(motor))
    total = time.perf_counter() - t0
    print(f"\nTI-17 inicialização + primeira consulta = {total:.2f} s")
    assert r.status_code == 200 and total < 60


# ------------------------------------------------------------------ TI-19 / TI-20 / TI-21
MODULOS_PROIBIDOS = {"trajetoseguro.modelo.treino", "trajetoseguro.modelo.avaliacao", "trajetoseguro.pipeline",
                     "trajetoseguro.dados.coleta", "trajetoseguro.dados.limpeza", "trajetoseguro.dados.agregacao"}


def test_ti19_interface_nao_importa_treino():
    arquivos = list((RAIZ / "trajetoseguro" / "interface").glob("*.py")) + [
        RAIZ / "trajetoseguro" / "modelo" / n for n in ("inferencia.py", "explicacao.py", "frases.py",
                                                       "versionamento.py")]
    for arq in arquivos:
        for no in ast.walk(ast.parse(arq.read_text(encoding="utf-8"))):
            if isinstance(no, ast.ImportFrom) and no.module:
                assert no.module not in MODULOS_PROIBIDOS, f"{arq.name} importa {no.module}"
            if isinstance(no, ast.Import):
                assert not any(a.name in MODULOS_PROIBIDOS for a in no.names), arq.name
    codigo = ("import sys; import trajetoseguro.interface.app; "
              f"bad = sorted(m for m in {sorted(MODULOS_PROIBIDOS)!r} if m in sys.modules); print(bad); "
              "sys.exit(1 if bad else 0)")
    r = subprocess.run([sys.executable, "-c", codigo], cwd=RAIZ, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_ti20_sem_dado_pessoal_em_resposta_e_log(cliente, motor, caplog):
    caplog.set_level(logging.INFO, logger="trajetoseguro.consultas")
    j = cliente.post("/api/risco", json=consulta_valida(motor)).json()
    texto = json.dumps(j, ensure_ascii=False) + "\n".join(r.getMessage() for r in caplog.records)
    assert caplog.records, "a consulta deve ser registrada no log"
    assert not re.search(r"\d{4}-\d{6,}-\d{3}", texto)            # número de boletim
    assert not re.search(r"\d{2}/\d{2}/(19|20)\d{2}", texto)       # datas de nascimento
    for proibido in ("nascimento", "placa", "cpf", "declaracao_obito", "sexo"):
        assert proibido not in texto.lower()
    registro = json.loads(caplog.records[-1].getMessage())
    assert set(registro) <= {"tipo", "local", "dia", "faixa", "nivel_usado", "classe", "resultado", "duracao_ms"}


def test_ti21_gradient_boosting_com_os_mesmos_artefatos(pipeline_executado, motor, brutos, tmp_path):
    from conftest import HOJE
    from trajetoseguro.dados import limpeza
    from trajetoseguro.modelo import treino
    cfg, _ = pipeline_executado
    c2 = cfg_teste(tmp_path, brutos)
    df, rel = limpeza.limpar(brutos, c2, hoje=HOJE)
    cat = ag.montar_catalogo(df, c2)
    ex = ag.montar_exemplos(ag.base_anual(df, cat), [2019, 2020], cat, c2, rel["anos"])
    y = ag.classificar(ex["indice_rotulo"], ex["nivel"], ag.calcular_cortes(ex, c2))
    hgb = treino.construir("gradient_boosting", c2).fit(treino.preparar_x(ex), y)
    c = app_com(cfg, motor_com(motor, hgb))
    for nivel in ("via", "bairro", "regional"):
        j = c.post("/api/risco", json=consulta_valida(motor, nivel)).json()
        assert j["status"] == "ok" and j["risco"]["classe"] in CLASSES and len(j["motivos"]) == 3
        probs = j["risco"]["probabilidades"]
        assert j["risco"]["classe"] == max(probs, key=probs.get)
