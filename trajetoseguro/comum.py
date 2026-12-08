"""Definições compartilhadas por dados, modelo e interface (sem código de treino)."""

from __future__ import annotations

import re
import unicodedata

CLASSES = ["baixo", "medio", "alto"]
ROTULOS_CLASSE = {"baixo": "Baixo", "medio": "Médio", "alto": "Alto"}

DIAS = ["segunda", "terca", "quarta", "quinta", "sexta", "sabado", "domingo"]
ROTULOS_DIA = {
    "segunda": "Segunda-feira", "terca": "Terça-feira", "quarta": "Quarta-feira",
    "quinta": "Quinta-feira", "sexta": "Sexta-feira", "sabado": "Sábado", "domingo": "Domingo",
}

NIVEIS = ["via", "bairro", "regional"]          # ordem da busca em níveis (RF09)
ROTULOS_NIVEL = {"via": "via", "bairro": "bairro", "regional": "regional"}

# Tipos de logradouro do portal -> nome por extenso
TIPOS_LOGRADOURO = {
    "RUA": "Rua", "AVE": "Avenida", "ROD": "Rodovia", "PCA": "Praça", "VDT": "Viaduto",
    "ALA": "Alameda", "BEC": "Beco", "TRE": "Trevo", "VIA": "Via", "TUN": "Túnel",
    "EST": "Estrada", "TRV": "Travessa", "ACS": "Acesso", "VDP": "Viaduto", "ELV": "Elevado",
    "TRI": "Trincheira", "LRG": "Largo", "PTE": "Ponte", "ANL": "Anel",
}

# Abreviações que o usuário costuma digitar
ABREVIACOES = {
    "av": "avenida", "ave": "avenida", "avn": "avenida", "r": "rua", "rod": "rodovia",
    "pc": "praca", "pca": "praca", "pç": "praca", "al": "alameda", "tv": "travessa",
    "trav": "travessa", "vd": "viaduto", "est": "estrada", "pres": "presidente",
    "dr": "doutor", "prof": "professor", "sta": "santa", "sto": "santo", "n": "nossa",
    "sra": "senhora", "gal": "general", "cel": "coronel",
}

PALAVRAS_MINUSCULAS = {"de", "da", "do", "das", "dos", "e", "em", "na", "no"}


def sem_acentos(texto: str) -> str:
    nfkd = unicodedata.normalize("NFKD", texto)
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def normalizar(texto) -> str:
    """Caixa, acentos e espaços padronizados: usado em limpeza e em comparação de nomes."""
    if texto is None:
        return ""
    texto = sem_acentos(str(texto)).upper()
    texto = re.sub(r"[^A-Z0-9 \-/]", " ", texto)
    return re.sub(r"\s+", " ", texto).strip()


def chave_busca(texto: str) -> str:
    """Normalização para busca do usuário: minúsculas, sem acento, abreviações expandidas."""
    base = normalizar(texto).lower().replace("-", " ").replace("/", " ")
    palavras = [ABREVIACOES.get(p, p) for p in base.split()]
    return " ".join(palavras)


def titulo(texto: str) -> str:
    palavras = normalizar(texto).lower().split()
    saida = []
    for i, p in enumerate(palavras):
        if i > 0 and p in PALAVRAS_MINUSCULAS:
            saida.append(p)
        elif re.fullmatch(r"[ivx]+", p) and len(p) <= 4:
            saida.append(p.upper())
        else:
            saida.append("-".join(x.capitalize() for x in p.split("-")))
    return " ".join(saida)


def nome_faixa(faixa: int, horas: int = 3) -> str:
    ini = faixa * horas
    return f"{ini:02d}h às {ini + horas:02d}h"


def faixas_validas(horas: int = 3) -> list[int]:
    return list(range(24 // horas))
