"""Testes de interface no navegador com Playwright (TU-02, TU-06, TU-10, TU-14, TU-21, TU-23, TU-25).

Rodam só se o Playwright e o Chromium estiverem instalados:
  pip install playwright && python -m playwright install chromium
"""

from __future__ import annotations

import socket
import threading
import time

import pytest

playwright = pytest.importorskip("playwright.sync_api")

from conftest import consulta_valida  # noqa: E402

DESKTOP = {"width": 1366, "height": 768}
CELULAR = {"width": 360, "height": 640}


def _porta_livre() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def servidor(pipeline_executado, motor):
    import uvicorn
    from trajetoseguro.interface.app import criar_app
    cfg, _ = pipeline_executado
    porta = _porta_livre()
    srv = uvicorn.Server(uvicorn.Config(criar_app(cfg=cfg, motor=motor), host="127.0.0.1", port=porta,
                                        log_level="warning"))
    t = threading.Thread(target=srv.run, daemon=True)
    t.start()
    for _ in range(100):
        if srv.started:
            break
        time.sleep(0.05)
    yield f"http://127.0.0.1:{porta}"
    srv.should_exit = True
    t.join(timeout=5)


@pytest.fixture(scope="module")
def navegador():
    with playwright.sync_playwright() as p:
        try:
            b = p.chromium.launch()
        except Exception as e:  # navegador não instalado
            pytest.skip(f"Chromium indisponível: {e}")
        yield b
        b.close()


def _preencher(page, q):
    page.check(f"input[name=tipo_local][value={q['tipo_local']}]", force=True)
    page.fill("#local", q["local"])
    page.select_option("#dia", q["dia"])
    page.select_option("#faixa", str(q["faixa"]))


@pytest.mark.parametrize("viewport", [DESKTOP, CELULAR], ids=["desktop", "celular"])
def test_tu02_tu21_fluxo_completo(servidor, navegador, motor, viewport):
    page = navegador.new_page(viewport=viewport)
    erros = []
    page.on("pageerror", lambda e: erros.append(str(e)))
    page.goto(servidor)
    page.wait_for_selector("#dia option[value=segunda]", state="attached")
    _preencher(page, consulta_valida(motor, "regional"))
    page.click("#enviar")
    page.wait_for_selector("#resultado:not([hidden]) .selo-texto")
    texto = page.inner_text("#resultado")
    assert "Risco" in texto and "estimativa" in texto.lower() and "Modelo v" in texto
    assert page.locator(".motivos li").count() == 3
    # sem rolagem horizontal
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
    assert not erros
    page.close()


def test_tu06_sugestao_clicavel(servidor, navegador, motor):
    page = navegador.new_page(viewport=CELULAR)
    page.goto(servidor)
    page.wait_for_selector("#dia option[value=segunda]", state="attached")
    q = consulta_valida(motor, "via")
    q["local"] = "Avenida Afonso Pna"
    _preencher(page, q)
    page.click("#enviar")
    page.wait_for_selector("#sugestoes:not([hidden]) button")
    assert page.is_visible("#erro-local")
    page.click("#sugestoes button:has-text('Avenida Afonso Pena')")
    page.wait_for_selector("#resultado:not([hidden]) .selo-texto")
    assert "Avenida Afonso Pena" in page.inner_text(".consulta-resumo")
    page.close()


def test_tu04_campo_vazio_no_navegador(servidor, navegador):
    page = navegador.new_page(viewport=DESKTOP)
    page.goto(servidor)
    page.wait_for_selector("#dia option[value=segunda]", state="attached")
    page.click("#enviar")
    assert page.is_visible("#erro-local") and "local" in page.inner_text("#erro-local").lower()
    assert page.get_attribute("#local", "aria-invalid") == "true"
    page.close()


def test_tu23_somente_teclado(servidor, navegador, motor):
    page = navegador.new_page(viewport=DESKTOP)
    page.goto(servidor)
    page.wait_for_selector("#dia option[value=segunda]", state="attached")
    q = consulta_valida(motor, "regional")
    vistos = []
    for _ in range(12):
        page.keyboard.press("Tab")
        vistos.append(page.evaluate("document.activeElement.id || document.activeElement.name || "
                                    "document.activeElement.className"))
    for alvo in ("tipo_local", "local", "dia", "faixa", "enviar"):
        assert alvo in vistos, (alvo, vistos)
    # preenche e envia só com teclado
    page.focus("input[name=tipo_local][value=via]")
    page.keyboard.press("ArrowRight")
    page.keyboard.press("ArrowRight")                 # regional
    page.keyboard.press("Tab")
    page.keyboard.type(q["local"])
    page.keyboard.press("Tab")
    page.select_option("#dia", q["dia"])
    page.select_option("#faixa", str(q["faixa"]))
    page.focus("#enviar")
    page.keyboard.press("Enter")
    page.wait_for_selector("#resultado:not([hidden]) .selo-texto")
    assert "regional" in page.inner_text(".consulta-resumo")
    page.close()


def test_tu25_queda_de_conexao(servidor, navegador, motor):
    page = navegador.new_page(viewport=CELULAR)
    page.goto(servidor)
    page.wait_for_selector("#dia option[value=segunda]", state="attached")
    _preencher(page, consulta_valida(motor, "regional"))
    page.route("**/api/risco", lambda rota: rota.abort())
    page.click("#enviar")
    page.wait_for_selector("text=Não foi possível falar com o servidor")
    page.unroute("**/api/risco")
    page.click("text=Tentar de novo")
    page.wait_for_selector("#resultado .selo-texto")
    page.close()


def test_tu14_dados_insuficientes_na_tela(servidor, navegador, motor, monkeypatch):
    page = navegador.new_page(viewport=DESKTOP)
    page.goto(servidor)
    page.wait_for_selector("#dia option[value=segunda]", state="attached")
    resposta = ('{"status":"dados_insuficientes","consulta":{"tipo_local":"via","local":"Rua X","dia":"Domingo",'
                '"faixa":"03h às 06h"},"modelo":{"versao":"v2026.12.1","data_dados":"2024-12-31",'
                '"periodo_dados":"2016 a 2024"},"mensagem":"Não há registros suficientes. Isso NÃO quer dizer '
                'que o risco seja baixo."}')
    page.route("**/api/risco", lambda rota: rota.fulfill(status=200, body=resposta,
                                                         content_type="application/json"))
    _preencher(page, consulta_valida(motor, "regional"))
    page.click("#enviar")
    page.wait_for_selector("text=Dados insuficientes")
    texto = page.inner_text("#resultado")
    assert "Risco" not in texto and page.locator(".motivos").count() == 0
    page.close()
