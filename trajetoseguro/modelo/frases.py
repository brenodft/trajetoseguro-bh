"""Tradução de atributos em frases simples em português (RF08, RNF02).

Cada atributo do modelo tem uma frase. Nenhum nome técnico de coluna chega ao usuário.
"Muito" e "pouco" são relativos à mediana dos grupos do mesmo nível (via, bairro ou regional)
com ocorrências registradas.
"""

from __future__ import annotations

import math

from trajetoseguro.comum import ROTULOS_DIA, DIAS, nome_faixa, titulo


def _pct(v: float) -> str:
    return f"{v * 100:.0f}%"


def _num(v: float, casas: int = 1) -> str:
    return f"{float(v):.{casas}f}".replace(".", ",")


def _int(v, padrao: int = 0) -> int:
    try:
        f = float(v)
        return padrao if math.isnan(f) else int(f)
    except (TypeError, ValueError):
        return padrao


def _vazio(v) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v))


def _alto(valor, ref) -> bool:
    if valor is None or (isinstance(valor, float) and math.isnan(valor)):
        return False
    return float(valor) > float(ref if ref is not None else 0)


PROPORCOES = {
    "prop_atropelamento": ("muitos atropelamentos de pedestres ({p} das ocorrências)",
                           "poucos atropelamentos de pedestres"),
    "prop_colisao": ("muitas batidas e colisões entre veículos ({p} das ocorrências)",
                     "poucas batidas entre veículos"),
    "prop_choque": ("muitos choques contra postes, muros ou veículos parados ({p} das ocorrências)",
                    "poucos choques contra obstáculos"),
    "prop_capotamento": ("muitos capotamentos ou tombamentos ({p} das ocorrências)",
                         "poucos capotamentos ou tombamentos"),
    "prop_queda": ("muitas quedas de motociclistas, ciclistas ou passageiros ({p} das ocorrências)",
                   "poucas quedas de motociclistas ou passageiros"),
    "prop_moto": ("muitas ocorrências com motocicleta ({p} dos acidentes)",
                  "poucas ocorrências com motocicleta"),
    "prop_bicicleta": ("muitas ocorrências com bicicleta ({p} dos acidentes)",
                       "poucas ocorrências com bicicleta"),
    "prop_pedestre": ("muitas ocorrências com pedestres ({p} dos acidentes)",
                      "poucas ocorrências com pedestres"),
    "prop_pesado": ("muitas ocorrências com ônibus ou caminhão ({p} dos acidentes)",
                    "poucas ocorrências com ônibus ou caminhão"),
    "prop_fatal": ("já houve acidentes com mortes neste local e horário ({p} das ocorrências)",
                   "acidentes com mortes são raros neste local e horário"),
    "prop_chuva": ("muitas ocorrências com chuva ou neblina ({p})",
                   "a maior parte das ocorrências foi com tempo bom"),
    "prop_asfalto": ("a maior parte das ocorrências foi em trecho asfaltado",
                     "parte das ocorrências foi em calçamento, concreto ou terra"),
}


DIA_PLURAL = {0: "às segundas-feiras", 1: "às terças-feiras", 2: "às quartas-feiras", 3: "às quintas-feiras",
              4: "às sextas-feiras", 5: "aos sábados", 6: "aos domingos"}
NESTE = {"via": "nesta rua ou avenida", "bairro": "neste bairro", "regional": "nesta regional"}
TIPICO = {"via": ("uma rua ou avenida típica", "a maioria das ruas e avenidas"),
          "bairro": ("um bairro típico", "a maioria dos bairros"),
          "regional": ("uma regional típica", "a maioria das regionais")}


def quando(linha: dict) -> str:
    """Ex.: 'aos sábados, das 18h às 21h'."""
    dia = min(max(_int(linha.get("dia")), 0), 6)
    return f"{DIA_PLURAL[dia]}, das {nome_faixa(_int(linha.get('faixa')))}"


def _qtd(v: float) -> str:
    return f"{_num(v)} acidente{'s' if v >= 2 else ''} com vítima por ano"


def comparacao_tipica(nivel: str, tipico) -> str | None:
    """Como é um local típico do mesmo tipo, no mesmo dia e horário."""
    if _vazio(tipico):
        return None
    um, maioria = TIPICO.get(nivel, TIPICO["via"])
    t = float(tipico)
    if t == 0:
        return f"{maioria} de BH não teve nenhum acidente com vítima nesse dia e horário desde 2016"
    if t < 1:
        return f"{um} de BH tem cerca de 1 a cada {round(1 / t)} anos nesse dia e horário"
    return f"{um} de BH tem {_num(t)} por ano nesse dia e horário"


def frase_frequencia(linha: dict) -> str:
    v = linha.get("ocorr_ano")
    v = 0.0 if _vazio(v) else float(v)
    nivel = linha.get("nivel", "via")
    base = f"em média {_qtd(v)} {quando(linha)}, {NESTE.get(nivel, 'neste local')}"
    comp = comparacao_tipica(nivel, linha.get("_tipico_ocorr_ano"))
    return f"{base}; {comp}" if comp else base


def frase(atributo: str, linha: dict, ref: dict, ano_dados: int | None = None) -> str:
    v = linha.get(atributo)
    r = ref.get(atributo)
    nivel = linha.get("nivel", "via")
    tipo_plural = {"via": "vias", "bairro": "bairros", "regional": "regionais"}.get(nivel, "locais")

    if atributo in PROPORCOES:
        muito, pouco = PROPORCOES[atributo]
        return (muito if _alto(v, r) else pouco).format(p=_pct(0.0 if _vazio(v) else float(v)))
    if atributo == "ocorr_ano":
        return frase_frequencia(linha)
    if atributo == "indice_hist":
        return (f"histórico de acidentes com vítimas acima do comum entre {tipo_plural} da cidade"
                if _alto(v, r) else
                f"histórico de acidentes com vítimas abaixo do comum entre {tipo_plural} da cidade")
    if atributo == "indice_ultimo":
        quando = f"em {ano_dados}" if ano_dados else "no último ano de dados"
        return (f"houve mais acidentes graves que o normal aqui {quando}" if _alto(v, r)
                else f"houve poucos acidentes graves aqui {quando}")
    if atributo == "tendencia":
        if not _vazio(v) and float(v) > 0:
            return "os acidentes aumentaram no último ano em comparação com a média dos anos anteriores"
        if not _vazio(v) and float(v) < 0:
            return "os acidentes diminuíram no último ano em comparação com a média dos anos anteriores"
        return "o número de acidentes ficou estável no último ano"
    if atributo == "indice_local":
        onde = NESTE.get(nivel, "neste local")
        return (f"{onde} há muitos acidentes também nos outros dias e horários da semana" if _alto(v, r)
                else f"{onde} há poucos acidentes nos outros dias e horários da semana")
    if atributo == "indice_regional_ctx":
        reg = titulo(str(linha.get("regional") or ""))
        return (f"a regional {reg} costuma ter muitas ocorrências neste dia e horário" if _alto(v, r)
                else f"a regional {reg} costuma ter poucas ocorrências neste dia e horário")
    if atributo == "vel_media":
        if _vazio(v):
            return "a velocidade permitida no local não foi informada na maioria dos registros"
        return (f"velocidade permitida mais alta que o comum ({float(v):.0f} km/h em média)" if _alto(v, r)
                else f"velocidade permitida mais baixa ({float(v):.0f} km/h em média)")
    if atributo in ("pico", "faixa"):
        faixa = _int(linha.get("faixa"))
        if _int(linha.get("pico")) == 1:
            return f"das {nome_faixa(faixa)} é horário de pico, com mais veículos e pessoas na rua"
        if faixa in (0, 1):
            return f"das {nome_faixa(faixa)} é madrugada, com pouco movimento mas maior velocidade"
        return f"o horário escolhido (das {nome_faixa(faixa)}) fica fora do pico"
    if atributo in ("dia", "fim_de_semana"):
        dia = min(max(_int(linha.get("dia")), 0), 6)
        nome = ROTULOS_DIA[DIAS[dia]].lower()
        if dia >= 5:
            return f"no fim de semana ({nome}) o padrão de deslocamentos é diferente dos dias úteis"
        return f"{nome} é dia útil, com trânsito de trabalho e escola"
    if atributo == "regional":
        return f"o histórico geral da regional {titulo(str(linha.get('regional') or ''))}"
    if atributo == "nivel":
        return f"comparação feita com outros(as) {tipo_plural} de Belo Horizonte"
    raise KeyError(f"atributo sem frase: {atributo}")
