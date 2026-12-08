"""Aplicação web (etapas 6 a 11 da Figura 1).

Rotas:
  GET  /               página única (formulário e resultado)
  GET  /api/opcoes     dias, faixas, tipos de local e procedência do modelo
  GET  /api/locais     sugestões de nomes de local (autocompletar)
  POST /api/risco      consulta de risco
  GET  /saude          verificação de saúde (deploy e monitor externo)

Executar localmente:  uvicorn trajetoseguro.interface.app:app --port 7860
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from trajetoseguro import config as config_mod
from trajetoseguro.comum import (CLASSES, DIAS, NIVEIS, ROTULOS_CLASSE, ROTULOS_DIA, faixas_validas,
                                 nome_faixa)
from trajetoseguro.interface.suficiencia import resolver
from trajetoseguro.interface.validacao import EntradaInvalida, IndiceLocais, validar
from trajetoseguro.modelo.frases import NESTE, comparacao_tipica, quando
from trajetoseguro.modelo.inferencia import Motor

ESTATICOS = Path(__file__).parent / "static"
log_consultas = logging.getLogger("trajetoseguro.consultas")

AVISO_ESTIMATIVA = (
    "Esta é uma estimativa baseada no histórico de acidentes com vítima registrados pela BHTRANS "
    "({periodo}). Não é garantia de segurança nem previsão de que um acidente vá acontecer. "
    "A base não tem dados de volume de tráfego: o risco reflete o histórico de ocorrências do local, "
    "não o risco por veículo."
)
TIPO_ROTULO = {"via": "a via", "bairro": "o bairro", "regional": "a regional"}


def _procedencia(motor: Motor) -> dict:
    m = motor.metadata
    return {"versao": m["versao"], "data_dados": m["data_dados"], "periodo_dados": m["periodo_dados"],
            "data_treino": m["data_treino"][:10], "algoritmo": m["algoritmo"]}


def _base_estimativa(linha: dict, periodo: str) -> str:
    """Ex.: '18 acidentes com vítima aos sábados, das 18h às 21h, neste bairro, de 2016 a 2024:
    média de 2,0 por ano, ou cerca de 1 a cada 26 sábados nesse horário.'"""
    n = int(linha["n_hist"])
    media = float(linha["ocorr_ano"])
    txt = (f"{n} acidente{'s' if n != 1 else ''} com vítima {quando(linha)}, "
           f"{NESTE.get(linha['nivel'], 'neste local')}, de {periodo}: média de "
           f"{media:.1f}".replace(".", ",") + " por ano")
    if media > 0:
        dia_plural = quando(linha).split(",")[0].split(" ", 1)[1]      # 'sábados'
        semanas = round(52 / media)
        txt += (f", ou cerca de 1 a cada {semanas} {dia_plural} nesse horário" if semanas > 1
                else f", ou mais de um acidente por semana nesse horário")
    return txt + "."


def _log(evento: dict) -> None:
    log_consultas.info(json.dumps(evento, ensure_ascii=False))


def criar_app(dir_artefatos: str | Path | None = None, cfg: dict | None = None,
              motor: Motor | None = None) -> FastAPI:
    cfg = cfg or config_mod.carregar()
    # Carga única dos artefatos (RNF05). Artefato ausente ou corrompido: falha aqui e o
    # servidor não sobe respondendo risco inválido (TI-02).
    motor = motor or Motor.carregar(dir_artefatos or cfg["dir_artefatos"])
    catalogo = motor.catalogo
    indice = IndiceLocais(catalogo)
    horas = int(motor.metadata.get("config", {}).get("faixas_horas", cfg["faixas_horas"]))
    faixas = faixas_validas(horas)
    minimo = int(cfg["min_ocorrencias"])
    periodo = motor.metadata["periodo_dados"]

    app = FastAPI(title="TrajetoSeguro BH", docs_url="/api/docs", redoc_url=None)
    app.state.motor = motor
    app.state.cfg = cfg

    @app.middleware("http")
    async def cabecalhos_seguranca(request: Request, call_next):
        resp = await call_next(request)
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["Referrer-Policy"] = "no-referrer"
        if not request.url.path.startswith("/api/docs"):
            resp.headers["Content-Security-Policy"] = (
                "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
                "connect-src 'self'; frame-ancestors *")
        return resp

    @app.exception_handler(EntradaInvalida)
    async def _entrada_invalida(_req: Request, e: EntradaInvalida):
        return JSONResponse(status_code=422, content={
            "status": "entrada_invalida",
            "erro": {"campo": e.campo, "mensagem": e.mensagem, "sugestoes": e.sugestoes}})

    @app.exception_handler(RequestValidationError)
    async def _requisicao_invalida(_req: Request, _e: RequestValidationError):
        return JSONResponse(status_code=422, content={
            "status": "entrada_invalida",
            "erro": {"campo": None, "mensagem": "Requisição inválida.", "sugestoes": []}})

    @app.exception_handler(Exception)
    async def _erro_interno(_req: Request, e: Exception):
        logging.getLogger("trajetoseguro.app").exception("erro interno: %s", type(e).__name__)
        return JSONResponse(status_code=500, content={
            "status": "erro", "erro": {"mensagem": "Erro interno. Tente novamente em instantes."}})

    @app.get("/", include_in_schema=False)
    def pagina():
        return FileResponse(ESTATICOS / "index.html", media_type="text/html; charset=utf-8")

    @app.get("/saude")
    def saude():
        return {"status": "ok", **_procedencia(motor)}

    @app.get("/api/opcoes")
    def opcoes():
        return {
            "tipos_local": [{"valor": n, "rotulo": n.capitalize()} for n in NIVEIS],
            "dias": [{"valor": d, "rotulo": ROTULOS_DIA[d]} for d in DIAS],
            "faixas": [{"valor": f, "rotulo": nome_faixa(f, horas)} for f in faixas],
            "regionais": sorted(v["nome"] for v in catalogo["regional"].values()),
            "modelo": _procedencia(motor),
            "aviso_estimativa": AVISO_ESTIMATIVA.format(periodo=periodo),
        }

    @app.get("/api/locais")
    def locais(tipo: str = "via", q: str = ""):
        if tipo not in NIVEIS:
            raise EntradaInvalida("tipo_local", "Tipo de local inválido. Use regional, bairro ou via.")
        q = q[: int(cfg["max_tamanho_local"])]
        if tipo == "regional" and not q.strip():
            return {"sugestoes": [{"nivel": "regional", "nome": v["nome"]}
                                  for v in sorted(catalogo["regional"].values(), key=lambda v: v["nome"])]}
        return {"sugestoes": indice.sugerir(tipo, q, int(cfg["max_sugestoes"]))}

    @app.post("/api/risco")
    async def risco(request: Request):
        t0 = time.perf_counter()
        try:
            dados = await request.json()
        except Exception:
            dados = None
        if not isinstance(dados, dict):
            raise EntradaInvalida(None, "Requisição inválida: envie local, dia e faixa de horário.")

        c = validar(dados, indice, faixas, int(cfg["max_tamanho_local"]), int(cfg["max_sugestoes"]))
        consulta = {"tipo_local": c.nivel, "local": c.nome, "dia": ROTULOS_DIA[DIAS[c.dia]],
                    "faixa": nome_faixa(c.faixa, horas)}
        base = {"consulta": consulta, "modelo": _procedencia(motor),
                "aviso_estimativa": AVISO_ESTIMATIVA.format(periodo=periodo)}

        res = resolver(motor, catalogo, c.nivel, c.local, c.dia, c.faixa, minimo)
        if res is None:
            dur = round((time.perf_counter() - t0) * 1000, 1)
            _log({"tipo": c.nivel, "local": c.nome, "dia": c.dia, "faixa": c.faixa,
                  "resultado": "dados_insuficientes", "duracao_ms": dur})
            return {"status": "dados_insuficientes", **base, "duracao_ms": dur,
                    "mensagem": ("Não há registros suficientes para estimar o risco deste local neste dia e "
                                 "horário, nem no bairro ou na regional. Isso NÃO quer dizer que o risco seja "
                                 "baixo: quer dizer que o sistema não tem base para responder. Tente outra "
                                 "faixa de horário ou um local mais amplo."),
                    "minimo_ocorrencias": minimo}

        classe, probs = motor.prever(res.linha)
        motivos = motor.explicar(res.linha, classe, n=3)
        aviso_nivel = None
        if res.subiu:
            sujeito = c.nome if c.nivel == "via" else f"{TIPO_ROTULO[c.nivel].capitalize()} {c.nome}"
            aviso_nivel = (f"{sujeito} tem poucos registros neste dia e "
                           f"horário (menos de {minimo} acidentes desde 2016). Para não estimar sem base, "
                           f"usamos {TIPO_ROTULO[res.nivel]} {res.nome}, que inclui esse local.")
        dur = round((time.perf_counter() - t0) * 1000, 1)
        _log({"tipo": c.nivel, "local": c.nome, "dia": c.dia, "faixa": c.faixa, "nivel_usado": res.nivel,
              "classe": classe, "duracao_ms": dur})
        return {
            "status": "ok", **base,
            "nivel_usado": res.nivel, "local_usado": res.nome, "subiu_nivel": res.subiu,
            "aviso_nivel": aviso_nivel,
            "risco": {"classe": classe, "rotulo": ROTULOS_CLASSE[classe],
                      "probabilidades": {k: round(probs[k], 4) for k in CLASSES}},
            "motivos": [m["frase"] for m in motivos],
            "base_estimativa": _base_estimativa(res.linha, periodo),
            "comparacao_tipica": comparacao_tipica(res.nivel, res.linha.get("_tipico_ocorr_ano")),
            "ocorrencias_historicas": int(res.linha["n_hist"]),
            "media_anual": round(float(res.linha["ocorr_ano"]), 1),
            "duracao_ms": dur,
        }

    app.mount("/static", StaticFiles(directory=ESTATICOS), name="static")
    return app


def _app_padrao() -> FastAPI:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    return criar_app()


# Instância usada pelo uvicorn. Criada sob demanda para que os testes possam importar o módulo.
def __getattr__(nome):
    if nome == "app":
        global app
        app = _app_padrao()
        return app
    raise AttributeError(nome)
