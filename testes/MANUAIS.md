# Testes manuais (Plano de Testes, seção 5)

Estes casos dependem de pessoas ou de aparelhos reais e não são automatizados.
Registre os resultados na planilha abaixo **sem identificar os participantes**.

## TU-16, TU-17 e TU-18: usabilidade com 5 participantes

Público: 5 pessoas de fora do time, pelo menos 2 sem familiaridade com tecnologia.
Cada sessão leva cerca de 10 minutos. O condutor não ajuda durante a tarefa.

1. Abra a URL pública no celular do participante, ou num celular emprestado.
2. **Tarefa (TU-16):** "Descubra qual é o risco de trânsito da Avenida Cristiano Machado num sábado à noite."
   Cronometre do início até o resultado aparecer na tela.
   Aceite: pelo menos 4 de 5 concluem sozinhos em até 2 minutos.
3. **Compreensão (TU-17):** "Com suas palavras, o que esse resultado quer dizer?"
   Aceite: pelo menos 4 de 5 dizem que é uma estimativa feita a partir do histórico, e não uma previsão de acidente.
   Se as respostas divergirem, ajuste os textos de `AVISO_ESTIMATIVA` em `trajetoseguro/interface/app.py` e repita o teste.
4. **Dados insuficientes (TU-18):** mostre a tela de "Dados insuficientes" (por exemplo, rode o servidor com
   `TS_MIN_OCORRENCIAS=100000`) e pergunte: "O que você faria diante deste aviso?"
   Aceite: ninguém interpreta o aviso como "risco baixo".

| Participante | Familiaridade com tecnologia (baixa/média/alta) | TU-16 concluiu? | Tempo (s) | Erros | TU-17 entendeu que é estimativa? | TU-18 leu como risco baixo? | Observações |
|---|---|---|---|---|---|---|---|
| P1 | | | | | | | |
| P2 | | | | | | | |
| P3 | | | | | | | |
| P4 | | | | | | | |
| P5 | | | | | | | |

## TU-22: celular real (Android e iOS)

| Aparelho / navegador | Formulário usável com o dedo? | Resultado legível sem zoom? | Observações |
|---|---|---|---|
| Android / Chrome | | | |
| iOS / Safari | | | |

## TI-17 no ambiente publicado: primeiro acesso depois de período parado

1. Deixe o Space sem acessos por mais de 48 h, ou pause e retome o Space nas configurações.
2. Acesse a URL e cronometre até a página responder.
3. Registre o tempo. Se passar de 3 s, confirme que o monitor de aquecimento (UptimeRobot, a cada 5 min) está ativo.

| Data | Tempo do primeiro acesso | Monitor ativo? |
|---|---|---|
| | | |
