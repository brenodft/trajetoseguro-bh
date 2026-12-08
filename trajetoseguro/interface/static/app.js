"use strict";
// TrajetoSeguro BH: formulário (etapa 6) e exibição da resposta (etapa 11).
// Todo texto vindo do servidor é inserido com textContent (nunca innerHTML).

(function () {
  const $ = (sel) => document.querySelector(sel);
  const form = $("#formulario");
  const campoLocal = $("#local");
  const lista = $("#lista-locais");
  const rotuloLocal = $("#rotulo-local");
  const resultado = $("#resultado");
  const carregando = $("#carregando");
  const botao = $("#enviar");
  const sugestoesBox = $("#sugestoes");

  const ROTULO_LOCAL = {
    via: ["2. Nome da rua ou avenida", "Ex.: Avenida Afonso Pena"],
    bairro: ["2. Nome do bairro", "Ex.: Savassi"],
    regional: ["2. Nome da regional", "Ex.: Pampulha"],
  };
  const ICONE = { baixo: "✓", medio: "!", alto: "!!" };
  const NOME_NIVEL = { via: "via", bairro: "bairro", regional: "regional" };

  let ultimaConsulta = null;
  let timerBusca = null;

  function tipoAtual() {
    return form.querySelector("input[name=tipo_local]:checked").value;
  }

  function preencherSelect(select, itens, vazio) {
    select.textContent = "";
    const op0 = document.createElement("option");
    op0.value = ""; op0.textContent = vazio;
    select.appendChild(op0);
    for (const it of itens) {
      const op = document.createElement("option");
      op.value = String(it.valor); op.textContent = it.rotulo;
      select.appendChild(op);
    }
  }

  function limparErros() {
    for (const id of ["local", "dia", "faixa"]) {
      const p = $("#erro-" + id);
      p.hidden = true; p.textContent = "";
      const el = $("#" + id);
      if (el) el.removeAttribute("aria-invalid");
    }
    sugestoesBox.hidden = true; sugestoesBox.textContent = "";
  }

  function mostrarErroCampo(campo, msg) {
    const alvo = ["local", "dia", "faixa"].includes(campo) ? campo : "local";
    const p = $("#erro-" + alvo);
    p.textContent = msg; p.hidden = false;
    const el = $("#" + alvo);
    el.setAttribute("aria-invalid", "true");
    el.focus();
  }

  function mostrarSugestoes(sugestoes) {
    sugestoesBox.textContent = "";
    if (!sugestoes || !sugestoes.length) { sugestoesBox.hidden = true; return; }
    for (const s of sugestoes) {
      const b = document.createElement("button");
      const outroTipo = s.nivel !== tipoAtual();
      b.type = "button";
      b.textContent = outroTipo ? `${s.nome} (${NOME_NIVEL[s.nivel]})` : s.nome;
      b.addEventListener("click", () => {
        if (outroTipo) {
          form.querySelector(`input[name=tipo_local][value=${s.nivel}]`).checked = true;
          const [rot, ph] = ROTULO_LOCAL[s.nivel];
          rotuloLocal.textContent = rot; campoLocal.placeholder = ph;
        }
        campoLocal.value = s.nome;
        limparErros();
        form.requestSubmit();
      });
      sugestoesBox.appendChild(b);
    }
    sugestoesBox.hidden = false;
  }

  async function carregarOpcoes() {
    try {
      const r = await fetch("/api/opcoes");
      const o = await r.json();
      preencherSelect($("#dia"), o.dias, "Escolha o dia");
      preencherSelect($("#faixa"), o.faixas, "Escolha o horário");
      const m = o.modelo;
      $("#procedencia-rodape").textContent =
        `Modelo ${m.versao} · dados de ${m.periodo_dados} (registros até ${dataBR(m.data_dados)}) · treinado em ${dataBR(m.data_treino)}.`;
    } catch (e) {
      resultado.hidden = false;
      resultado.className = "cartao resultado";
      resultado.textContent = "";
      const p = document.createElement("p");
      p.className = "erro-geral";
      p.textContent = "Não foi possível carregar a página. Verifique sua conexão e recarregue.";
      resultado.appendChild(p);
    }
  }

  function dataBR(iso) {
    if (!iso) return "";
    const [a, m, d] = iso.slice(0, 10).split("-");
    return `${d}/${m}/${a}`;
  }

  async function buscarLocais() {
    const q = campoLocal.value.trim();
    const tipo = tipoAtual();
    if (tipo !== "regional" && q.length < 2) return;
    try {
      const r = await fetch(`/api/locais?tipo=${encodeURIComponent(tipo)}&q=${encodeURIComponent(q)}`);
      if (!r.ok) return;
      const dados = await r.json();
      lista.textContent = "";
      for (const s of dados.sugestoes) {
        const op = document.createElement("option");
        op.value = s.nome;
        lista.appendChild(op);
      }
    } catch (_) { /* autocompletar é opcional */ }
  }

  function trocarTipo() {
    const [rot, ph] = ROTULO_LOCAL[tipoAtual()];
    rotuloLocal.textContent = rot;
    campoLocal.placeholder = ph;
    campoLocal.value = "";
    lista.textContent = "";
    limparErros();
    if (tipoAtual() === "regional") buscarLocais();
  }

  function validarNoNavegador(dados) {
    if (!dados.local.trim()) return ["local", "Digite o nome do local."];
    if (!dados.dia) return ["dia", "Escolha o dia da semana."];
    if (dados.faixa === "") return ["faixa", "Escolha a faixa de horário."];
    return null;
  }

  function el(tag, cls, texto) {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (texto !== undefined) e.textContent = texto;
    return e;
  }

  function procedencia(m) {
    return `Modelo ${m.versao} · dados da BHTRANS de ${m.periodo_dados} (registros até ${dataBR(m.data_dados)}).`;
  }

  function mostrarRisco(r) {
    const tpl = $("#tpl-risco").content.cloneNode(true);
    const c = r.consulta;
    tpl.querySelector(".consulta-resumo").textContent =
      `${c.local} (${NOME_NIVEL[c.tipo_local]}) · ${c.dia} · ${c.faixa}`;
    tpl.querySelector(".selo-icone").textContent = ICONE[r.risco.classe];
    tpl.querySelector(".selo-texto").textContent = `Risco ${r.risco.rotulo.toLowerCase()}`;
    if (r.aviso_nivel) {
      const a = tpl.querySelector(".aviso-nivel");
      a.textContent = r.aviso_nivel; a.hidden = false;
    }
    const ol = tpl.querySelector(".motivos");
    for (const m of r.motivos) ol.appendChild(el("li", null, m));
    const ul = tpl.querySelector(".probabilidades");
    const nomes = { baixo: "Baixo", medio: "Médio", alto: "Alto" };
    for (const k of ["baixo", "medio", "alto"]) {
      const li = el("li");
      const pct = Math.round(r.risco.probabilidades[k] * 100);
      li.appendChild(el("span", null, nomes[k]));
      const barra = el("span", "barra");
      const preench = el("span");
      preench.style.width = pct + "%";
      barra.appendChild(preench);
      barra.setAttribute("role", "img");
      barra.setAttribute("aria-label", `${nomes[k]}: ${pct}%`);
      li.appendChild(barra);
      li.appendChild(el("span", null, pct + "%"));
      ul.appendChild(li);
    }
    tpl.querySelector(".historico").textContent =
      `Base da estimativa: ${r.ocorrencias_historicas} acidentes com vítima registrados neste ${NOME_NIVEL[r.nivel_usado]}, dia e horário desde 2016 (média de ${r.media_anual.toLocaleString("pt-BR")} por ano). Resposta em ${Math.round(r.duracao_ms)} ms.`;
    tpl.querySelector(".aviso-estimativa").textContent = r.aviso_estimativa;
    tpl.querySelector(".procedencia").textContent = procedencia(r.modelo);
    resultado.className = `cartao resultado risco-${r.risco.classe}`;
    resultado.textContent = "";
    resultado.appendChild(tpl);
  }

  function mostrarInsuficiente(r) {
    resultado.className = "cartao resultado insuficiente";
    resultado.textContent = "";
    resultado.appendChild(el("h2", "titulo-resultado", "Resultado"));
    const c = r.consulta;
    resultado.appendChild(el("p", "consulta-resumo", `${c.local} (${NOME_NIVEL[c.tipo_local]}) · ${c.dia} · ${c.faixa}`));
    const selo = el("div", "selo");
    selo.appendChild(el("span", "selo-icone", "?"));
    selo.appendChild(el("span", "selo-texto", "Dados insuficientes"));
    resultado.appendChild(selo);
    resultado.appendChild(el("p", null, r.mensagem));
    resultado.appendChild(el("p", "procedencia", procedencia(r.modelo)));
  }

  function mostrarFalha(msg) {
    resultado.className = "cartao resultado";
    resultado.textContent = "";
    resultado.appendChild(el("p", "erro-geral", msg));
    const b = el("button", "botao secundario", "Tentar de novo");
    b.type = "button";
    b.addEventListener("click", () => enviar(ultimaConsulta));
    resultado.appendChild(b);
    resultado.hidden = false;
  }

  async function enviar(dados) {
    if (!dados) return;
    ultimaConsulta = dados;
    botao.disabled = true;
    const timerCarregando = setTimeout(() => { carregando.hidden = false; }, 250);
    try {
      const ctrl = new AbortController();
      const limite = setTimeout(() => ctrl.abort(), 20000);
      const r = await fetch("/api/risco", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(dados),
        signal: ctrl.signal,
      });
      clearTimeout(limite);
      const corpo = await r.json().catch(() => null);
      if (r.status === 422 && corpo && corpo.erro) {
        resultado.hidden = true;
        mostrarErroCampo(corpo.erro.campo, corpo.erro.mensagem);
        mostrarSugestoes(corpo.erro.sugestoes);
        return;
      }
      if (!r.ok || !corpo) {
        mostrarFalha("O servidor não conseguiu responder agora. Tente de novo em alguns segundos.");
        return;
      }
      if (corpo.status === "dados_insuficientes") mostrarInsuficiente(corpo);
      else mostrarRisco(corpo);
      resultado.hidden = false;
      resultado.setAttribute("tabindex", "-1");
      resultado.focus();
    } catch (e) {
      mostrarFalha("Não foi possível falar com o servidor. Verifique sua conexão e tente de novo.");
    } finally {
      clearTimeout(timerCarregando);
      carregando.hidden = true;
      botao.disabled = false;
    }
  }

  form.addEventListener("submit", (ev) => {
    ev.preventDefault();
    limparErros();
    const dados = {
      tipo_local: tipoAtual(),
      local: campoLocal.value,
      dia: $("#dia").value,
      faixa: $("#faixa").value,
    };
    const erro = validarNoNavegador(dados);
    if (erro) { mostrarErroCampo(erro[0], erro[1]); return; }
    enviar(dados);
  });

  for (const r of form.querySelectorAll("input[name=tipo_local]")) r.addEventListener("change", trocarTipo);
  campoLocal.addEventListener("input", () => {
    clearTimeout(timerBusca);
    timerBusca = setTimeout(buscarLocais, 180);
  });
  campoLocal.addEventListener("focus", () => { if (tipoAtual() === "regional") buscarLocais(); });

  carregarOpcoes();
})();
