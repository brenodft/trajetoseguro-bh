"""Seção 5 do Plano de Testes: interação dos usuários (TU automatizáveis).

TU-16, TU-17, TU-18 (usabilidade com 5 pessoas) e TU-22 (celular real) são manuais: o
protocolo e a planilha de registro estão em testes/MANUAIS.md. O fluxo no navegador (TU-21,
TU-23, TU-25) também roda com Playwright em test_e2e.py, quando instalado.
"""

from __future__ import annotations

import json
import re
import time

import numpy as np
import pytest

from conftest import RAIZ, consulta_valida
from test_integracao import Duble, app_com, motor_com
from trajetoseguro.comum import DIAS

ESTATICOS = RAIZ / "trajetoseguro" / "interface" / "static"
HTML = (ESTATICOS / "index.html").read_text(encoding="utf-8")
CSS = (ESTATICOS / "estilo.css").read_text(encoding="utf-8")
JS = (ESTATICOS / "app.js").read_text(encoding="utf-8")
JS_CODIGO = re.sub(r"//[^\n]*", "", JS)          # sem comentários


def test_tu01_pagina_publica_sem_login(cliente):
    r = cliente.get("/")
    assert r.status_code == 200 and "text/html" in r.headers["content-type"]
    assert 'type="password"' not in r.text and "login" not in r.text.lower()
    assert cliente.get("/api/opcoes").status_code == 200


def test_tu02_consulta_por_regional(cliente, motor):
    q = consulta_valida(motor, "regional")
    j = cliente.post("/api/risco", json=q).json()
    assert j["status"] == "ok" and j["consulta"]["tipo_local"] == "regional"
    op = cliente.get("/api/opcoes").json()
    assert [d["valor"] for d in op["dias"]] == DIAS and len(op["faixas"]) == 8


@pytest.mark.parametrize("nivel", ["bairro", "via"])
def test_tu03_bairro_e_via(cliente, motor, nivel):
    j = cliente.post("/api/risco", json=consulta_valida(motor, nivel)).json()
    assert j["status"] == "ok" and j["consulta"]["tipo_local"] == nivel and j["nivel_usado"] == nivel


@pytest.mark.parametrize("faltando", ["local", "dia", "faixa", "tipo_local"])
def test_tu04_campo_vazio(pipeline_executado, motor, faltando):
    cfg, _ = pipeline_executado
    duble = Duble(motor.modelo)
    c = app_com(cfg, motor_com(motor, duble))
    q = consulta_valida(motor)
    q[faltando] = ""
    r = c.post("/api/risco", json=q)
    assert r.status_code == 422
    erro = r.json()["erro"]
    assert erro["campo"] == faltando and erro["mensagem"].startswith("Preencha")
    assert duble.chamadas == 0


def test_tu05_local_inexistente(cliente, motor):
    q = consulta_valida(motor)
    q["local"] = "Rua Inventada 123"
    r = cliente.post("/api/risco", json=q)
    assert r.status_code == 422 and r.json()["erro"]["campo"] == "local"
    assert "risco" not in r.json()


def test_tu06_erro_de_grafia_e_sem_acento(cliente, motor):
    q = consulta_valida(motor, "via")
    q["local"] = "av afonso pena"
    assert cliente.post("/api/risco", json=q).json()["consulta"]["local"] == "Avenida Afonso Pena"
    q["local"] = "afonso pena"                         # sem o tipo de logradouro
    assert cliente.post("/api/risco", json=q).status_code == 200
    q["local"] = "Avenida Afonso Pna"                  # erro de digitação
    r = cliente.post("/api/risco", json=q)
    assert r.status_code == 422
    assert "Avenida Afonso Pena" in [s["nome"] for s in r.json()["erro"]["sugestoes"]]
    q.update(tipo_local="bairro", local="Pampula")
    sug = cliente.post("/api/risco", json=q).json()["erro"]["sugestoes"]
    assert {"nivel": "regional", "nome": "Pampulha"} in sug
    # escolher a sugestão leva à consulta correta
    q.update(tipo_local="regional", local="Pampulha")
    assert cliente.post("/api/risco", json=q).json()["consulta"]["local"] == "Pampulha"
    assert any(s["nome"] == "Avenida Afonso Pena" for s in
               cliente.get("/api/locais", params={"tipo": "via", "q": "afonso"}).json()["sugestoes"])


@pytest.mark.parametrize("campo,valor", [("dia", "feriado"), ("dia", 3), ("faixa", 8), ("faixa", -1),
                                         ("faixa", "manha"), ("tipo_local", "cidade")])
def test_tu07_valores_fora_do_permitido(cliente, motor, campo, valor):
    q = consulta_valida(motor)
    q[campo] = valor
    r = cliente.post("/api/risco", json=q)
    assert r.status_code == 422 and r.json()["erro"]["campo"] == campo


@pytest.mark.parametrize("texto", ["<script>alert(1)</script>", "'; DROP TABLE acidentes; --",
                                   "A" * 5000, "<img src=x onerror=alert(1)>", "\x00\x01", "😀" * 10])
def test_tu08_texto_longo_html_sql(cliente, motor, texto):
    q = consulta_valida(motor)
    q["local"] = texto
    r = cliente.post("/api/risco", json=q)
    assert r.status_code == 422
    assert "<script" not in r.text and "onerror" not in r.text
    assert cliente.post("/api/risco", content=b"{nao e json", headers={"content-type": "application/json"}
                        ).status_code == 422
    assert cliente.post("/api/risco", json=["lista"]).status_code == 422


def test_tu08_front_nao_interpreta_html_e_tem_csp(cliente):
    assert "innerHTML" not in JS_CODIGO and "insertAdjacentHTML" not in JS_CODIGO and "eval(" not in JS_CODIGO
    csp = cliente.get("/").headers["content-security-policy"]
    assert "script-src 'self'" in csp


def test_tu09_mudar_so_a_faixa(cliente, motor):
    q = consulta_valida(motor, "regional")
    a = cliente.post("/api/risco", json=q).json()
    q["faixa"] = (q["faixa"] + 3) % 8
    b = cliente.post("/api/risco", json=q).json()
    assert a["consulta"]["faixa"] != b["consulta"]["faixa"]
    assert b["consulta"]["faixa"].startswith(f"{q['faixa'] * 3:02d}h")


def test_tu10_nivel_em_texto_e_cor_e_forma():
    assert "Risco ${r.risco.rotulo.toLowerCase()}" in JS               # texto sempre presente
    for c in ("baixo", "medio", "alto"):
        assert f".risco-{c} .selo " in CSS and f".risco-{c} .selo-icone" in CSS
    assert 'baixo: "✓"' in JS and 'medio: "!"' in JS and 'alto: "!!"' in JS  # ícone diferente por nível


def test_tu11_tu12_tu13_motivos_aviso_procedencia(cliente, motor):
    agr = motor.agregados.reset_index()
    for _, l in agr[agr["n_hist"] >= 8].sample(15, random_state=3).iterrows():
        q = {"tipo_local": l["nivel"], "local": motor.catalogo[l["nivel"]][l["local"]]["nome"],
             "dia": DIAS[int(l["dia"])], "faixa": int(l["faixa"])}
        j = cliente.post("/api/risco", json=q).json()
        assert 1 <= len(j["motivos"]) <= 3
        assert all("_" not in m for m in j["motivos"])
        aviso = j["aviso_estimativa"].lower()
        assert "estimativa" in aviso and "não é garantia" in aviso and "previsão" in aviso
        assert j["modelo"]["versao"].startswith("v") and re.match(r"\d{4}-\d{2}-\d{2}", j["modelo"]["data_dados"])


def test_tu14_dados_insuficientes_sem_nivel_de_risco(pipeline_executado, motor):
    from test_integracao import achar_fallback
    cfg, _ = pipeline_executado
    via, dia, faixa, minimo = achar_fallback(motor, "nenhum")
    j = app_com(cfg, motor, min_ocorrencias=minimo).post("/api/risco", json={
        "tipo_local": "via", "local": motor.catalogo["via"][via]["nome"], "dia": DIAS[dia], "faixa": faixa}).json()
    assert j["status"] == "dados_insuficientes"
    assert "risco" not in j and "motivos" not in j
    assert "NÃO quer dizer que o risco seja baixo" in j["mensagem"]
    assert j["modelo"]["versao"]
    corpo = JS[JS.index("function mostrarInsuficiente"):JS.index("function mostrarFalha")]
    assert "motivos" not in corpo and "Dados insuficientes" in corpo


def test_tu15_aviso_de_nivel_compreensivel(pipeline_executado, motor):
    from test_integracao import achar_fallback
    cfg, _ = pipeline_executado
    via, dia, faixa, minimo = achar_fallback(motor, "bairro")
    j = app_com(cfg, motor, min_ocorrencias=minimo).post("/api/risco", json={
        "tipo_local": "via", "local": motor.catalogo["via"][via]["nome"], "dia": DIAS[dia], "faixa": faixa}).json()
    assert "poucos registros" in j["aviso_nivel"] and "usamos o bairro" in j["aviso_nivel"]
    assert "aviso-nivel" in HTML


def test_tu19_nenhum_dado_pessoal_nas_telas(cliente, motor):
    respostas = json.dumps(cliente.get("/api/opcoes").json(), ensure_ascii=False)
    respostas += json.dumps(cliente.post("/api/risco", json=consulta_valida(motor)).json(), ensure_ascii=False)
    for termo in ("placa", "cpf", "nascimento", "habilitação", "condutor", "idade", "sexo"):
        assert not re.search(rf"\b{termo}\b", respostas.lower()), termo
    for texto in (respostas, HTML, JS):
        assert not re.search(r"\b[A-Z]{3}-?\d[A-Z0-9]\d{2}\b", texto)     # placa de veículo
        assert not re.search(r"\d{2}/\d{2}/(19|20)\d{2}", texto)           # data de nascimento
    # a página só menciona dados pessoais para dizer que não os usa
    assert "Nenhum dado pessoal (nome, placa, documento) é usado ou mostrado" in HTML


def test_tu20_tempo_e_indicador_de_carregamento(cliente, motor):
    tempos = []
    for _ in range(20):
        t0 = time.perf_counter()
        cliente.post("/api/risco", json=consulta_valida(motor))
        tempos.append(time.perf_counter() - t0)
    assert np.percentile(tempos, 95) <= 3.0
    assert 'id="carregando"' in HTML and "carregando.hidden = false" in JS


def test_tu21_responsivo():
    assert 'name="viewport" content="width=device-width, initial-scale=1"' in HTML
    assert "@media (max-width: 520px)" in CSS
    larguras = [int(w) for w in re.findall(r"(?<!max-)width:\s*(\d+)px", CSS)]
    assert all(w <= 360 for w in larguras), larguras          # nada fixo mais largo que um celular


def test_tu22_alvos_de_toque_44px():
    for seletor in ("input[type=\"text\"], select", ".segmentos label", ".botao", ".sugestoes button"):
        bloco = CSS[CSS.index(seletor):]
        bloco = bloco[: bloco.index("}")]
        altura = int(re.search(r"min-height:\s*(\d+)px", bloco).group(1))
        assert altura >= 44, seletor


def test_tu23_teclado():
    # só controles nativos (focáveis por Tab), com rótulo e foco visível
    for campo in ("local", "dia", "faixa"):
        assert f'<label for="{campo}"' in HTML or f'id="rotulo-{campo}"' in HTML
    assert ":focus-visible" in CSS and "outline" in CSS
    assert "tabindex=\"-1\"" not in HTML and 'class="pular"' in HTML


def _lum(hexcor):
    rgb = [int(hexcor[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    lin = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def _contraste(a, b):
    la, lb = sorted((_lum(a), _lum(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


def test_tu24_contraste_minimo():
    var = dict(re.findall(r"--([a-z-]+):\s*(#[0-9a-fA-F]{6})", CSS))
    for nome in ("baixo", "medio", "alto", "neutro", "primaria"):
        assert _contraste(var[nome], "#ffffff") >= 4.5, nome
    assert _contraste(var["texto"], var["fundo"]) >= 4.5
    assert _contraste(var["suave"], "#ffffff") >= 4.5


def test_tu25_falha_de_conexao_tem_mensagem_e_nova_tentativa():
    assert "Não foi possível falar com o servidor" in JS and "Tentar de novo" in JS
    assert "AbortController" in JS


def test_tu11_frequencia_explicada_com_dia_horario_e_comparacao(cliente, motor):
    q = consulta_valida(motor, "bairro")
    j = cliente.post("/api/risco", json=q).json()
    base = j["base_estimativa"]
    assert "acidente" in base and "por ano" in base and "de 2016 a 2021" in base
    assert any(p in base for p in ("às segundas", "às terças", "às quartas", "às quintas", "às sextas",
                                    "aos sábados", "aos domingos"))
    assert "neste bairro" in base and j["consulta"]["faixa"].split(" ")[0] in base
    assert j["comparacao_tipica"] and "típico" in j["comparacao_tipica"] or "maioria" in j["comparacao_tipica"]
    assert "Para comparar" in JS
