"""Pipeline offline (etapas 1 a 5 da Figura 1).

Uso:
  python -m trajetoseguro.pipeline executar [--coletar] [--aprovar-drift]
  python -m trajetoseguro.pipeline verificar          # há dados novos no portal? (código 10 = sim)
  python -m trajetoseguro.pipeline voltar [versao]    # restaura a versão anterior (ou a indicada)
  python -m trajetoseguro.pipeline status
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd

from trajetoseguro import config as config_mod
from trajetoseguro.comum import CLASSES, NIVEIS, titulo, normalizar
from trajetoseguro.dados import agregacao as ag
from trajetoseguro.dados import coleta, limpeza
from trajetoseguro.dados.limpeza import ErroPipeline
from trajetoseguro.modelo import avaliacao as av
from trajetoseguro.modelo import treino, versionamento as ver

log = logging.getLogger("trajetoseguro.pipeline")


def _catalogo_publico(cat: dict) -> dict:
    """Catálogo que a interface usa: nome de exibição e vínculos, sem nenhum dado pessoal."""
    saida = {}
    for nivel in NIVEIS:
        saida[nivel] = {}
        for local, info in cat[nivel].items():
            item = {"nome": titulo(local), "regional": info["regional"], "n": info["n"]}
            if nivel == "via":
                item["bairro"] = info.get("bairro")
            saida[nivel][local] = item
    return saida


def _referencias(agregados: pd.DataFrame) -> dict:
    com = agregados[agregados["n_hist"] > 0]
    ref = {}
    for nivel, g in com.groupby("nivel"):
        ref[nivel] = {c: float(g[c].median()) for c in ag.ATRIBUTOS_NUMERICOS if g[c].notna().any()}
    glob = {c: float(com[c].median()) for c in ag.ATRIBUTOS_NUMERICOS if com[c].notna().any()}
    for c in ag.ATRIBUTOS_CATEGORICOS:
        glob[c] = str(agregados[c].astype(str).mode().iloc[0])
    ref["_global"] = glob
    return ref


def _avaliar_atual(dir_artefatos: Path, x_teste, y_teste) -> tuple[str | None, dict | None, str]:
    atual = ver.versao_atual(dir_artefatos)
    if not atual:
        return None, None, "sem modelo em uso"
    d = ver.caminho_versao(dir_artefatos, atual)
    try:
        m = joblib.load(d / "modelo.joblib")
        return atual, av.metricas(y_teste, m.predict(x_teste)), "reavaliado no mesmo teste"
    except Exception as e:  # atributos mudaram: usa as métricas registradas
        meta = ver.ler_metadata(d)
        return atual, meta.get("metricas"), f"não foi possível reavaliar ({type(e).__name__}); métricas registradas"


def _subconjuntos(teste: pd.DataFrame, y_te, y_prev, minimo: int) -> dict:
    por_nivel = {}
    for nivel in NIVEIS:
        mask = (teste["nivel"] == nivel).to_numpy()
        if mask.any():
            m = av.metricas(y_te[mask], y_prev[mask])
            por_nivel[nivel] = {k: m[k] for k in ("f1_macro", "recall_alto", "erro_ordinal",
                                                   "alto_como_baixo", "n")}
    mask = (teste["n_hist"] >= minimo).to_numpy()
    m = av.metricas(y_te[mask], y_prev[mask])
    respondidas = {k: m[k] for k in ("f1_macro", "recall_alto", "erro_ordinal", "alto_como_baixo", "n")}
    respondidas["criterio"] = f"grupos com pelo menos {minimo} ocorrências no histórico (regra de suficiência)"
    return {"por_nivel": por_nivel, "consultas_respondidas": respondidas}


def executar(cfg: dict, coletar: bool = False, aprovar_drift: bool = False,
             hoje: datetime | None = None) -> dict:
    hoje = hoje or datetime.now()
    dir_art = Path(cfg["dir_artefatos"])
    dir_art.mkdir(parents=True, exist_ok=True)
    rel: dict = {"inicio": hoje.isoformat(timespec="seconds"), "etapas": {}}

    # 1. coleta
    if coletar:
        novos = coleta.atualizar(cfg)
        rel["etapas"]["1_coleta"] = {"novos_ou_modificados": [r.arquivo for r in novos]}

    # 2. limpeza e anonimização
    ocorr, rel_limp = limpeza.limpar(Path(cfg["dir_brutos"]), cfg, hoje=hoje)
    rel["etapas"]["2_limpeza"] = rel_limp
    anos = rel_limp["anos"]
    ano_teste = max(anos)
    primeiro_rotulo = cfg["ano_inicial"] + cfg["anos_historico_minimo"]
    anos_treino = [a for a in anos if primeiro_rotulo <= a < ano_teste]
    if not anos_treino:
        raise ErroPipeline(f"anos insuficientes para treino temporal: {anos}")

    # 3. atributos e rótulo
    catalogo = ag.montar_catalogo(ocorr, cfg)
    base = ag.base_anual(ocorr, catalogo)
    exemplos = ag.montar_exemplos(base, anos_treino + [ano_teste], catalogo, cfg, anos)
    tr = exemplos[exemplos["ano_rotulo"] < ano_teste].reset_index(drop=True)
    te = exemplos[exemplos["ano_rotulo"] == ano_teste].reset_index(drop=True)
    cortes = ag.calcular_cortes(tr, cfg)
    dist_tr = ag.distribuicao(ag.classificar(tr["indice_rotulo"], tr["nivel"], cortes))
    dist_te = ag.distribuicao(ag.classificar(te["indice_rotulo"], te["nivel"], cortes))
    rel["etapas"]["3_atributos"] = {
        "locais": {n: len(catalogo[n]) for n in NIVEIS},
        "anos_rotulo_treino": anos_treino, "ano_teste": ano_teste,
        "linhas_treino": len(tr), "linhas_teste": len(te), "cortes": cortes,
        "distribuicao_treino": dist_tr, "distribuicao_teste": dist_te,
        "classe_abaixo_de_5pct": [c for c in CLASSES if dist_tr[c] < 0.05 or dist_te[c] < 0.05],
    }

    # 4. treino e avaliação
    res = treino.treinar_e_comparar(tr, te, cortes, cfg)
    cand = res["candidatos"]
    principal, motivo_escolha = treino.escolher_principal(cand, cfg)
    modelo = cand[principal]["modelo"]
    m_novo = cand[principal]["metricas"]
    y_prev = modelo.predict(res["x_teste"])
    ruido_cols = [c for c in ag.ATRIBUTOS_NUMERICOS if c.startswith("prop_") or c.startswith("ocorr")
                  or c.startswith("indice")]
    x_ruido = av.com_ruido(res["x_teste"], ruido_cols, 0.10, cfg["semente"])
    f1_ruido = av.metricas(res["y_teste"], modelo.predict(x_ruido))["f1_macro"]
    queda = (m_novo["f1_macro"] - f1_ruido) / m_novo["f1_macro"] if m_novo["f1_macro"] else 0
    rel["etapas"]["4_treino"] = {
        "comparacao": {k: {"metricas": v["metricas"], "segundos_treino": v["segundos_treino"]}
                       for k, v in cand.items()},
        "principal": principal, "motivo": motivo_escolha,
        "criterios_qualidade": av.criterios_qualidade(m_novo, cand["linha_de_base"]["metricas"]),
        "robustez_ruido_10pct": {"f1_sem_ruido": m_novo["f1_macro"], "f1_com_ruido": f1_ruido,
                                 "queda_relativa": round(queda, 4), "aprovado": queda <= 0.10},
        **_subconjuntos(te, res["y_teste"].to_numpy(), y_prev, cfg["min_ocorrencias"]),
    }

    # 5. comparação e versionamento
    drift = av.drift(ocorr, ano_teste, cfg["limite_drift_psi"])
    versao_em_uso, m_atual, como = _avaliar_atual(dir_art, res["x_teste"], res["y_teste"])
    promover, motivo = av.decidir_promocao(m_novo, m_atual)
    if promover and drift["alerta"] and not aprovar_drift:
        promover, motivo = False, ("drift acima do limite: aguardando revisão humana "
                                   "(rode novamente com --aprovar-drift após revisar)")
    versao = ver.proxima_versao(dir_art, hoje.date())
    rel["etapas"]["5_versionamento"] = {
        "drift": drift, "versao_em_uso": versao_em_uso, "metricas_em_uso": m_atual,
        "como_comparado": como, "versao_candidata": versao, "promovido": promover, "motivo": motivo,
    }

    if promover:
        agregados = ag.atributos(base, anos, catalogo, cfg)
        d = ver.caminho_versao(dir_art, versao)
        d.mkdir(parents=True, exist_ok=True)
        joblib.dump(modelo, d / "modelo.joblib", compress=3)
        agregados.to_parquet(d / "agregados.parquet", index=False)
        (d / "catalogo.json").write_text(json.dumps(_catalogo_publico(catalogo), ensure_ascii=False),
                                         encoding="utf-8")
        meta = {
            "versao": versao,
            "data_dados": rel_limp["data_mais_recente"],
            "periodo_dados": f"{min(anos)} a {max(anos)}",
            "ano_final_dados": int(max(anos)),
            "data_treino": hoje.isoformat(timespec="seconds"),
            "algoritmo": principal,
            "metricas": {k: m_novo[k] for k in ("f1_macro", "recall_alto", "erro_ordinal")},
            "metricas_detalhadas": m_novo,
            "cortes": cortes,
            "classes": CLASSES,
            "atributos": {"categoricos": ag.ATRIBUTOS_CATEGORICOS, "numericos": ag.ATRIBUTOS_NUMERICOS},
            "referencias": _referencias(agregados),
            "config": {k: cfg[k] for k in ("faixas_horas", "faixas_pico", "percentil_medio",
                                            "percentil_alto", "semente", "min_ocorrencias")},
            "fonte": "BHTRANS, Portal de Dados Abertos da PBH (dados.pbh.gov.br), licença ODbL",
        }
        (d / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        erros = ver.validar_metadata(meta)
        if erros:
            raise ErroPipeline(f"metadata inválido: {erros}")
        ver.definir_atual(dir_art, versao)

    rel["fim"] = datetime.now().isoformat(timespec="seconds")
    _gravar_relatorio(dir_art, versao, rel)
    return rel


def _gravar_relatorio(dir_art: Path, versao: str, rel: dict) -> None:
    d = dir_art / "relatorios"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{versao}.json").write_text(json.dumps(rel, indent=2, ensure_ascii=False, default=str),
                                      encoding="utf-8")


def resumo(rel: dict) -> str:
    e4, e5 = rel["etapas"]["4_treino"], rel["etapas"]["5_versionamento"]
    linhas = [f"versão candidata: {e5['versao_candidata']}  |  principal: {e4['principal']}"]
    for nome, v in e4["comparacao"].items():
        m = v["metricas"]
        linhas.append(f"  {nome:22s} F1={m['f1_macro']:.3f}  recall_alto={m['recall_alto']:.3f}  "
                      f"erro_ord={m['erro_ordinal']:.3f}  alto->baixo={m['alto_como_baixo']:.3f}")
    linhas.append(f"  critérios: {e4['criterios_qualidade']}")
    linhas.append(f"  robustez (ruído 10%): {e4['robustez_ruido_10pct']}")
    linhas.append(f"  respondidas: {e4['consultas_respondidas']}")
    linhas.append(f"  drift: maior PSI={e5['drift']['maior']} alerta={e5['drift']['alerta']}")
    linhas.append(f"  promovido: {e5['promovido']} ({e5['motivo']})")
    return "\n".join(linhas)


def main(argv=None) -> int:
    for fluxo in (sys.stdout, sys.stderr):
        if hasattr(fluxo, "reconfigure"):
            fluxo.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(prog="trajetoseguro.pipeline")
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("executar")
    e.add_argument("--coletar", action="store_true", help="baixar dados novos do portal antes")
    e.add_argument("--aprovar-drift", action="store_true", help="aprovação humana após alerta de drift")
    sub.add_parser("verificar")
    v = sub.add_parser("voltar")
    v.add_argument("versao", nargs="?")
    sub.add_parser("status")
    a = p.parse_args(argv)
    cfg = config_mod.carregar()

    if a.cmd == "executar":
        try:
            rel = executar(cfg, coletar=a.coletar, aprovar_drift=a.aprovar_drift)
        except ErroPipeline as err:
            log.error("pipeline interrompido: %s", err)
            return 2
        print(resumo(rel))
        return 0
    if a.cmd == "verificar":
        recursos = coleta.listar_recursos(cfg)
        novos = coleta.detectar_novidades(recursos, coleta.carregar_estado(cfg["dir_brutos"]),
                                          cfg["dir_brutos"])
        print(json.dumps([r.arquivo for r in novos]))
        return 10 if novos else 0
    if a.cmd == "voltar":
        print("versão em uso:", ver.voltar_versao(cfg["dir_artefatos"], a.versao))
        return 0
    if a.cmd == "status":
        print(json.dumps({"atual": ver.versao_atual(cfg["dir_artefatos"]),
                          "versoes": ver.listar_versoes(cfg["dir_artefatos"])}, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
