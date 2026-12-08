"""Gera CSVs sintéticos no mesmo formato do Portal de Dados Abertos (si-bol, si-log, si_env).

Massa de teste (a) do Plano de Testes: pequena, determinística e com casos-limite conhecidos.
Inclui de propósito campos pessoais em si_env (nascimento, sexo, idade...) para verificar que
a limpeza os descarta (RNF04). Nenhum dado é real.
"""

from __future__ import annotations

import random
from datetime import date, datetime, timedelta
from pathlib import Path

REGIONAIS = ["BARREIRO", "CENTRO-SUL", "LESTE", "NORDESTE", "NOROESTE", "NORTE", "OESTE",
             "PAMPULHA", "VENDA NOVA"]

CAB_BOL = (" NUMERO_BOLETIM; DATA HORA_BOLETIM; DATA_INCLUSAO; TIPO_ACIDENTE; DESC_TIPO_ACIDENTE; COD_TEMPO;"
           " DESC_TEMPO; COD_PAVIMENTO; PAVIMENTO; COD_REGIONAL; DESC_REGIONAL; ORIGEM_BOLETIM; LOCAL_SINALIZADO;"
           " VELOCIDADE_PERMITIDA; COORDENADA_X; COORDENADA_Y; HORA_INFORMADA; INDICADOR_FATALIDADE; VALOR_UPS;"
           " DESCRIÇÃO_UPS; DATA_ALTERACAO_SMSA; VALOR_UPS_ANTIGA; DESCRIÇÃO_UPS_ANTIGA")
# variação de nomes de coluna usada em um dos anos (TM-03)
CAB_BOL_ALT = ("numero_boletim;data_hora_boletim;data_inclusao;tipo_acidente;desc_tipo_acidente;cod_tempo;"
               "desc_tempo;cod_pavimento;pavimento;cod_regional;desc_regional;origem_boletim;local_sinalizado;"
               "velocidade_permitida;coordenada_x;coordenada_y;hora_informada;indicador_fatalidade;valor_ups;"
               "descricao_ups;data_alteracao_smsa;valor_ups_antiga;descricao_ups_antiga")
CAB_LOG = ("Nº_boletim; data_boletim; Nº_municipio; nome_municipio; seq_logradouros; Nº_logradouro; "
           "tipo_logradouro; nome_logradouro; tipo_logradouro_anterior; nome_logradoro_anterior;       "
           "Nº_bairro; nome_bairro;                              tipo_bairro; descricao_tipo_bairro;        "
           "Nº_imovel; Nº_imovel_proximo")
CAB_LOG_ALT = ("No_boletim;data_boletim;No_municipio;nome_municipio;seq_logradouros;No_logradouro;tipo_logradouro;"
               "nome_logradouro;tipo_logradouro_anterior;nome_logradoro_anterior;No_bairro;nome_bairro;tipo_bairro;"
               "descricao_tipo_bairro;No_imovel;No_imovel_proximo")
CAB_ENV = ("Nº_boletim; data_hora_boletim; Nº_envolvido; condutor; cod_severidade; desc_severidade; sexo; "
           "cinto_seguranca; Embreagues; Idade; nascimento; categoria_habilitacao; descricao_habilitacao; "
           "declaracao_obito; cod_severidade_antiga;especie_veiculo; pedestre; passageiro")
CAB_ENV_ALT = ("num_boletim;data_hora_boletim;No_envolvido;condutor;cod_severidade;desc_severidade;sexo;"
               "cinto_seguranca;Embreagues;Idade;nascimento;categoria_habilitacao;descricao_habilitacao;"
               "declaracao_obito;cod_severidade_antiga;especie_veiculo;pedestre;passageiro")

TIPOS = [("H09002", "COLISAO DE VEICULOS COM VITIMA"), ("H08002", "ABALROAMENTO COM VITIMA"),
         ("H06002", "ATROPELAMENTO DE PESSOA SEM VITIMA FATAL"), ("H05002", "CHOQUE MECANICO COM VITIMA"),
         ("H03002", "CAPOTAMENTO/TOMBAMENTO COM VITIMA"), ("H04000", "QUEDA DE PESSOA DE VEICULO"),
         ("H99002", "OUTROS COM VITIMA")]
ESPECIES = ["AUTOMOVEL", "MOTOCICLETA", "ONIBUS", "BICICLETA", "CAMINHAO", "CAMINHONETE"]


def _mundo(semente: int):
    rnd = random.Random(semente)
    bairros = []
    for i in range(27):
        bairros.append((f"BAIRRO {chr(65 + i % 26)}{i // 26 or ''} TESTE".replace("  ", " "), REGIONAIS[i % 9]))
    vias = []
    nomes = ["AFONSO PENA", "AMAZONAS", "CRISTIANO MACHADO", "DO CONTORNO", "ANTONIO CARLOS",
             "DOS ANDRADAS", "TERESA CRISTINA", "BRASIL", "PARANA", "SAO PAULO", "GOIAS", "BAHIA",
             "ESPIRITO SANTO", "TUPIS", "CARIJOS", "GUAJAJARAS", "TIMBIRAS", "AIMORES", "GOITACAZES", "OLEGARIO MACIEL"]
    for i, n in enumerate(nomes):
        tipo = "AVE" if i < 8 else "RUA"
        bairro, reg = bairros[i % 10]          # vias compartilham bairros (fallback via -> bairro)
        taxa = rnd.lognormvariate(3.2, 0.6) if i < 8 else rnd.lognormvariate(2.4, 0.5)
        vias.append({"tipo": tipo, "nome": n, "bairro": bairro, "regional": reg, "taxa": taxa,
                     "moto": rnd.uniform(0.2, 0.7)})
    return vias, bairros


PESO_FAIXA = [0.3, 0.2, 1.6, 1.0, 1.0, 1.3, 1.8, 0.8]   # 8 faixas de 3h; picos em 06-09 e 18-21
PESO_DIA = [1.0, 1.0, 1.0, 1.0, 1.15, 0.85, 0.6]


def gerar(destino: Path, anos=range(2016, 2022), semente: int = 7, escala: float = 1.0,
          duplicados: int = 0, invalidos_data: int = 0, fora_bh: int = 0, envenenar: int = 0,
          ano_colunas_alternativas: int | None = 2017, nome_arquivo_alternativo: bool = True) -> Path:
    destino = Path(destino)
    destino.mkdir(parents=True, exist_ok=True)
    rnd = random.Random(semente)
    vias, _ = _mundo(semente)
    for ano in anos:
        bol, log, env = [], [], []
        seq = 0
        for v in vias:
            crescimento = 1 + 0.03 * (ano - 2016)
            n = max(0, int(rnd.gauss(v["taxa"] * escala * crescimento, (v["taxa"] * escala) ** 0.5)))
            for _ in range(n):
                seq += 1
                num = f"{ano}-{seq:09d}-001"
                faixa = rnd.choices(range(8), PESO_FAIXA)[0]
                dia_semana = rnd.choices(range(7), PESO_DIA)[0]
                d = date(ano, 1, 1) + timedelta(days=rnd.randrange(365))
                while d.weekday() != dia_semana:
                    d += timedelta(days=1)
                    if d.year != ano:
                        d = date(ano, 1, 1)
                dt = datetime(d.year, d.month, d.day, faixa * 3 + rnd.randrange(3), rnd.randrange(60))
                tipo = rnd.choices(TIPOS, [3, 5, 2, 2, 1, 1, 0.5])[0]
                fatal = rnd.random() < 0.012
                x, y = 600000 + rnd.uniform(0, 18000), 7786000 + rnd.uniform(0, 25000)
                if rnd.random() < 0.05:
                    x, y = 0, 0                    # coordenada não informada
                bol.append([num, dt.strftime("%d/%m/%Y %H:%M"), dt.strftime("%d/%m/%Y %H:%M"), tipo[0], tipo[1],
                            "1", rnd.choice(["BOM", "CHUVA", "NAO INFORMADO"]), "1",
                            rnd.choice(["ASFALTO", "NAO INFORMADO"]), "10", v["regional"], "PMMG",
                            rnd.choice(["SIM", "NÃO"]), rnd.choice(["0", "40", "60"]), f"{x:013.2f}",
                            f"{y:013.2f}", "SIM", "SIM" if fatal else "NÃO", "0", "", "", "0", ""])
                log.append([num, dt.strftime("%d/%m/%Y %H:%M"), "1", "BELO HORIZONTE", "1", "100",
                            v["tipo"], v["nome"], "NI", "NAO INFORMADO", "1", v["bairro"], "B", "BAIRRO", "0", "0"])
                for k in range(rnd.choice([1, 2, 2, 3])):
                    especie = "MOTOCICLETA" if rnd.random() < v["moto"] else rnd.choice(ESPECIES)
                    sev = "FATAL" if (fatal and k == 0) else rnd.choice(["NAO FATAL", "SEM FERIMENTOS"])
                    env.append([num, dt.strftime("%d/%m/%Y %H:%M"), str(k + 1), "S", "1", sev,
                                rnd.choice(["M", "F"]), "SIM", "NÃO", str(rnd.randint(18, 80)),
                                "01/01/1980", "B", "AUTOMOVEL", "0", "0", especie,
                                "S" if tipo[0] == "H06002" and k == 1 else "N", "N"])
        # casos-limite
        for i in range(duplicados):
            bol.append(list(bol[i]))
        for i in range(invalidos_data):
            linha = list(bol[i]); linha[0] = f"{ano}-INV{i:05d}"
            linha[1] = "" if i % 2 == 0 else f"12/03/{ano} 25:61"
            bol.append(linha)
        for i in range(fora_bh):
            linha = list(bol[i]); linha[0] = f"{ano}-FORA{i:04d}"
            linha[14], linha[15] = "0000450000.00", "0007500000.00"
            bol.append(linha)
            log.append([linha[0]] + log[i][1:])
            env.append([linha[0]] + env[i][1:])
        for i in range(envenenar):
            linha = list(bol[i]); linha[0] = f"{ano}-ENV{i:05d}"
            if i % 2 == 0:
                linha[18] = "7"                                 # UPS impossível
            else:
                linha[1] = "01/01/2099 10:00"                   # data futura
            bol.append(linha)
            log.append([linha[0]] + log[i][1:])
            env.append([linha[0]] + env[i][1:])

        alternativo = ano == ano_colunas_alternativas
        sufixo_bol = f"si-bol_{ano}" if (alternativo and nome_arquivo_alternativo) else f"si-bol-{ano}"
        _escrever(destino / f"{sufixo_bol}.csv", CAB_BOL_ALT if alternativo else CAB_BOL, bol)
        _escrever(destino / f"si-log-{ano}.csv", CAB_LOG_ALT if alternativo else CAB_LOG, log)
        _escrever(destino / f"si_env-{ano}.csv", CAB_ENV_ALT if alternativo else CAB_ENV, env)
    return destino


def _escrever(caminho: Path, cabecalho: str, linhas: list[list[str]]) -> None:
    with open(caminho, "w", encoding="latin1", newline="") as f:
        f.write(cabecalho + "\n")
        for l in linhas:
            f.write(";".join(l) + "\n")
