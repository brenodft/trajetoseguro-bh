"""Etapa 8: há dados suficientes? (RF09)

Conta as ocorrências históricas que sustentam a consulta. Se a via tiver menos que o mínimo,
sobe para o bairro principal da via e depois para a regional, e informa o nível usado.
Se nem a regional atingir o mínimo naquele dia e faixa, devolve None: a resposta será um
aviso de dados insuficientes, sem chamar o modelo.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Resolucao:
    nivel: str
    local: str
    nome: str
    linha: dict
    subiu: bool
    tentativas: list[dict]


def cadeia(nivel: str, local: str, catalogo: dict) -> list[tuple[str, str]]:
    """Níveis a tentar, do pedido ao mais amplo: via -> bairro -> regional."""
    info = catalogo[nivel][local]
    passos = [(nivel, local)]
    if nivel == "via":
        if info.get("bairro") and info["bairro"] in catalogo["bairro"]:
            passos.append(("bairro", info["bairro"]))
        passos.append(("regional", info["regional"]))
    elif nivel == "bairro":
        passos.append(("regional", info["regional"]))
    return passos


def resolver(motor, catalogo: dict, nivel: str, local: str, dia: int, faixa: int,
             minimo: int) -> Resolucao | None:
    tentativas = []
    for i, (nv, loc) in enumerate(cadeia(nivel, local, catalogo)):
        linha = motor.linha(nv, loc, dia, faixa)
        n = int(linha["n_hist"]) if linha is not None else 0
        tentativas.append({"nivel": nv, "local": catalogo[nv][loc]["nome"] if loc in catalogo[nv] else loc,
                           "ocorrencias": n})
        if linha is not None and n >= minimo:
            return Resolucao(nv, loc, catalogo[nv][loc]["nome"], linha, i > 0, tentativas)
    return None
