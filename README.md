---
title: TrajetoSeguro BH
emoji: 🚦
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Risco de trânsito por local, dia e horário em BH
---

# TrajetoSeguro BH

Página web pública que estima o **risco de trânsito (baixo, médio ou alto)** em Belo Horizonte para um local (rua/avenida, bairro ou regional), um dia da semana e uma faixa de horário.
A estimativa vem de um modelo de aprendizado de máquina (Random Forest) treinado com os acidentes de trânsito com vítima que a BHTRANS publica no [Portal de Dados Abertos da PBH](https://dados.pbh.gov.br) (conjuntos si-bol, si-log e si_env, de 2016 a 2024, licença ODbL).

Time de Engenharia de IA: Breno Pires Santos e Vinícius Miranda de Araújo. PUC Minas, Tópicos em Computação I, 2026/2.

**Sistema publicado:** https://trajetoseguro-bh.onrender.com

> O resultado é uma estimativa baseada no histórico. Não é garantia de segurança nem previsão de um acidente específico.

## Como usar (usuário final)

1. Abra https://trajetoseguro-bh.onrender.com. Não é preciso cadastro nem login. Se a página demorar cerca de 1 minuto no primeiro acesso, é o servidor gratuito acordando da hibernação.
2. Escolha o tipo de local: **Rua ou avenida**, **Bairro** ou **Regional**.
3. Digite o nome do local e escolha uma das opções sugeridas. Pode digitar sem acento ou abreviado, por exemplo `av afonso pena`.
4. Escolha o dia da semana e a faixa de horário. São 8 faixas de 3 horas.
5. Clique em **Ver risco**. A página mostra:
   - o nível de risco, em texto, cor e ícone;
   - os três principais motivos da estimativa, em linguagem simples;
   - um aviso se o local tinha poucos registros e o sistema usou o bairro ou a regional;
   - em "Ver detalhes", a probabilidade de cada nível e quantos acidentes sustentam a estimativa;
   - a versão do modelo e a data dos dados.
6. Se não houver dados suficientes nem na regional, o sistema avisa e **não estima** o risco. Esse aviso não significa risco baixo.

Exemplos para testar: `Avenida Afonso Pena` · sexta-feira · 18h às 21h; bairro `Savassi` · domingo · 03h às 06h; regional `Barreiro` · domingo · 03h às 06h.

## Organização do código (RNF08)

```
trajetoseguro/
  dados/       coleta.py (etapa 1), limpeza.py (etapa 2), agregacao.py (etapa 3)
  modelo/      treino.py, avaliacao.py (etapa 4), versionamento.py (etapa 5),
               inferencia.py (etapa 9), explicacao.py + frases.py (etapa 10)
  interface/   app.py (API FastAPI, etapas 8 e 11), validacao.py (etapa 7),
               suficiencia.py (etapa 8), static/ (página, etapa 6)
  pipeline.py  orquestra as etapas 1 a 5
  config.py    parâmetros (sobrescrevíveis por config.json ou variáveis TS_*)
artefatos/     ATUAL, versoes/<vAAAA.MM.N>/ (modelo.joblib, agregados.parquet,
               catalogo.json, metadata.json), relatorios/<versão>.json
testes/        Plano de Testes automatizado (TM, TI e TU), MANUAIS.md
```

A interface só lê os artefatos e nunca importa código de treino. O teste TI-19 garante isso.

## Rodar localmente

```bash
python -m venv .venv
.venv/Scripts/activate            # Windows  (Linux/Mac: source .venv/bin/activate)
pip install -r requirements-dev.txt

# servidor com o modelo já publicado em artefatos/
uvicorn trajetoseguro.interface.app:app --port 7860
# abra http://127.0.0.1:7860   (documentação da API em /api/docs)
```

## Pipeline offline (dados, treino e promoção)

```bash
python -m trajetoseguro.pipeline verificar          # há arquivos novos no portal? (código 10 = sim)
python -m trajetoseguro.pipeline executar --coletar # baixa, limpa, treina, compara e promove
python -m trajetoseguro.pipeline status             # versão em uso e versões guardadas
python -m trajetoseguro.pipeline voltar             # restaura a versão anterior
```

O modelo novo só substitui o atual se, no mesmo teste temporal, o F1 macro for igual ou maior, o recall da classe alto não cair e o erro ordinal não piorar.
Se o drift do ano novo passar do limite, a promoção espera revisão humana (`--aprovar-drift`).
Cada execução grava um relatório em `artefatos/relatorios/`.

## Testes

```bash
python -m playwright install chromium   # uma vez, para os testes no navegador
python -m pytest                         # 106 casos (TM, TI, TU)
```

Os casos de usabilidade com pessoas e de celular real estão em `testes/MANUAIS.md`.

## Publicação (Render, plano gratuito)

O sistema está publicado no Render (`render.yaml`, imagem do `Dockerfile`), com deploy automático a cada push na branch `main`.
O roadmap previa o Hugging Face Spaces, mas em dezembro de 2026 os Spaces com Docker passaram a exigir assinatura PRO. Por isso usamos o plano B previsto, sem mudar nenhum código.

- URL: https://trajetoseguro-bh.onrender.com (verificação de saúde em `/saude`, documentação da API em `/api/docs`).
- O plano gratuito hiberna após 15 minutos sem acesso, e o primeiro acesso depois disso leva cerca de 1 minuto (TI-17). Para mitigar, cadastre `/saude` no UptimeRobot a cada 5 minutos.
- Para publicar em outro lugar, basta usar a mesma imagem Docker (porta na variável `PORT`).
- No GitHub, `.github/workflows/ci.yml` roda os testes a cada push e `pipeline.yml` verifica toda semana se há dados novos.
