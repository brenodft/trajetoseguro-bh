"""Etapa 7: validação da entrada (RF04).

Só aceita valores conhecidos: local do catálogo, um dos sete dias e uma das faixas definidas.
Quando o local vem com erro de digitação ou sem acento, sugere nomes parecidos.
A validação é feita no servidor; a do navegador é só conveniência.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass

from trajetoseguro.comum import DIAS, NIVEIS, chave_busca


class EntradaInvalida(ValueError):
    def __init__(self, campo: str, mensagem: str, sugestoes: list[dict] | None = None):
        super().__init__(mensagem)
        self.campo = campo
        self.mensagem = mensagem
        self.sugestoes = sugestoes or []


@dataclass
class Consulta:
    nivel: str
    local: str        # chave normalizada do catálogo
    nome: str         # nome de exibição
    dia: int
    faixa: int


TIPOS_VIA = r"^(rua|avenida|rodovia|praca|alameda|viaduto|travessa|beco|estrada|trevo|tunel|elevado|acesso|via) "


def _sem_tipo(chave: str) -> str:
    return re.sub(TIPOS_VIA, "", chave)


class IndiceLocais:
    """Busca de locais por nome, tolerante a acentos, caixa, abreviações e erros de digitação."""

    def __init__(self, catalogo: dict):
        self.catalogo = catalogo
        self.por_nivel: dict[str, dict[str, str]] = {}
        for nivel in NIVEIS:
            idx = {}
            for chave, info in catalogo.get(nivel, {}).items():
                idx[chave_busca(info["nome"])] = chave
            self.por_nivel[nivel] = idx

    def exato(self, nivel: str, texto: str) -> str | None:
        q = chave_busca(texto)
        idx = self.por_nivel[nivel]
        if q in idx:
            return idx[q]
        # "afonso pena" -> "avenida afonso pena", desde que só haja uma via com esse nome
        candidatos = [k for k in idx if _sem_tipo(k) == _sem_tipo(q)]
        return idx[candidatos[0]] if len(candidatos) == 1 else None

    def sugerir(self, nivel: str, texto: str, limite: int = 8) -> list[dict]:
        q = chave_busca(texto)
        if not q:
            return []
        idx = self.por_nivel[nivel]
        contem = [k for k in idx if q in k]
        contem.sort(key=lambda k: (not k.startswith(q), not (" " + q) in (" " + k), len(k)))
        parecidos = difflib.get_close_matches(q, list(idx), n=limite, cutoff=0.6)
        # também compara ignorando o tipo de logradouro ("afonso pena" ~ "avenida afonso pena")
        sem_tipo = {_sem_tipo(k): k for k in idx}
        parecidos += [sem_tipo[k] for k in difflib.get_close_matches(q, list(sem_tipo), n=limite, cutoff=0.75)]
        vistos, saida = set(), []
        for k in contem + parecidos:
            if k not in vistos:
                vistos.add(k)
                chave = idx[k]
                saida.append({"nivel": nivel, "nome": self.catalogo[nivel][chave]["nome"]})
            if len(saida) >= limite:
                break
        return saida


def validar(dados: dict, indice: IndiceLocais, faixas: list[int], max_tamanho: int = 100,
            max_sugestoes: int = 8) -> Consulta:
    faltando = [c for c, rot in (("tipo_local", "o tipo de local"), ("local", "o local"),
                                 ("dia", "o dia da semana"), ("faixa", "a faixa de horário"))
                if dados.get(c) in (None, "")]
    if faltando:
        nomes = {"tipo_local": "o tipo de local", "local": "o local", "dia": "o dia da semana",
                 "faixa": "a faixa de horário"}
        raise EntradaInvalida(faltando[0], "Preencha " + ", ".join(nomes[c] for c in faltando) + ".")

    nivel = str(dados["tipo_local"]).strip().lower()
    if nivel not in NIVEIS:
        raise EntradaInvalida("tipo_local", "Tipo de local inválido. Use regional, bairro ou via.")

    dia = str(dados["dia"]).strip().lower()
    if dia not in DIAS:
        raise EntradaInvalida("dia", "Dia da semana inválido.")

    try:
        faixa = int(str(dados["faixa"]).strip())
    except ValueError:
        raise EntradaInvalida("faixa", "Faixa de horário inválida.") from None
    if faixa not in faixas:
        raise EntradaInvalida("faixa", "Faixa de horário inválida.")

    texto = str(dados["local"])
    if len(texto) > max_tamanho:
        raise EntradaInvalida("local", f"O nome do local deve ter no máximo {max_tamanho} caracteres.")
    if not re.search(r"[A-Za-zÀ-ÿ0-9]", texto):
        raise EntradaInvalida("local", "Digite o nome do local.")

    chave = indice.exato(nivel, texto)
    if chave is None:
        sugestoes = indice.sugerir(nivel, texto, max_sugestoes)
        for outro in NIVEIS:   # o nome pode existir como outro tipo de local ("Pampulha" é regional)
            if outro != nivel:
                sugestoes += indice.sugerir(outro, texto, 2)
        sugestoes = sugestoes[: max_sugestoes + 2]
        tipo = {"via": "essa rua ou avenida", "bairro": "esse bairro", "regional": "essa regional"}[nivel]
        msg = f"Não encontramos {tipo} na base de acidentes de Belo Horizonte."
        if sugestoes:
            msg += " Você quis dizer alguma destas opções?"
        raise EntradaInvalida("local", msg, sugestoes)

    return Consulta(nivel=nivel, local=chave, nome=indice.catalogo[nivel][chave]["nome"],
                    dia=DIAS.index(dia), faixa=faixa)
