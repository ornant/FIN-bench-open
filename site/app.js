/* FIN-bench-open Interactive Dashboard (zero-dependency vanilla JS + SVG charts) */

const COMPARE_COLORS = ["#003580", "#059669", "#d97706"];

let state = {
  data: null,
  samples: [],
  filter: "all",
  search: "",
  sortKey: "composite_score",
  sortDir: "desc",
  selectedCompare: [],
};

const fmt = (v, dec = 1, suffix = "") =>
  v === null || v === undefined || Number.isNaN(v) ? "—" : `${Number(v).toFixed(dec)}${suffix}`;

async function init() {
  try {
    const [lbRes, smRes] = await Promise.all([
      fetch("data/leaderboard.json"),
      fetch("data/samples.json").catch(() => null),
    ]);
    if (!lbRes.ok) throw new Error(`HTTP ${lbRes.status}`);
    state.data = await lbRes.json();
    state.samples = smRes && smRes.ok ? await smRes.json() : [];
  } catch (err) {
    document.getElementById("lb-tbody").innerHTML =
      `<tr><td colspan="10" style="text-align:center;padding:28px;color:#526077;">
        No leaderboard data found at <code>site/data/leaderboard.json</code>.<br/>
        Run <code>uv run finbench eval &amp;&amp; uv run finbench aggregate</code> to populate results.
      </td></tr>`;
    return;
  }

  const d = state.data;
  document.getElementById("suite-version").textContent = `v${d.suite_version || "1.0.0"}`;
  if (d.is_demo_data) {
    document.getElementById("demo-banner").classList.remove("hidden");
  }
  document.getElementById("meta-stamp").textContent =
    `Updated ${new Date(d.generated_at).toLocaleDateString()} · Dataset SHA ${String(d.dataset_sha256 || "").slice(0, 10)}`;

  state.selectedCompare = d.models.slice(0, 3).map((m) => m.model_id);

  renderKPIs(d);
  bindControls();
  renderAll();
  renderSamples();
}

function renderKPIs(d) {
  const models = d.models || [];
  const openModels = models.filter((m) => m.weights === "open");
  const paretoOpen = openModels.filter((m) => m.is_pareto_optimal && m.cost_per_1m_finnish_words_usd > 0);
  const bestValue = paretoOpen.sort((a, b) =>
    (b.composite_score / Math.max(0.05, b.cost_per_1m_finnish_words_usd)) -
    (a.composite_score / Math.max(0.05, a.cost_per_1m_finnish_words_usd))
  )[0] || openModels[0];

  document.getElementById("kpi-models").textContent = `${models.length} (${openModels.length} open)`;
  document.getElementById("kpi-top").textContent = models[0]
    ? `${models[0].display_name} (${fmt(models[0].composite_score)})`
    : "—";
  document.getElementById("kpi-open").textContent = openModels[0]
    ? `${openModels[0].display_name} (${fmt(openModels[0].composite_score)})`
    : "—";
  document.getElementById("kpi-value").textContent = bestValue
    ? `${bestValue.display_name} ($${fmt(bestValue.cost_per_1m_finnish_words_usd, 2)})`
    : "—";
  document.getElementById("kpi-spend").textContent = `$${fmt(d.total_eval_cost_usd, 2)}`;
}

function bindControls() {
  document.querySelectorAll("#weight-filter .pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#weight-filter .pill").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.filter = btn.dataset.filter;
      renderAll();
    });
  });

  document.getElementById("search-input").addEventListener("input", (e) => {
    state.search = e.target.value.trim().toLowerCase();
    renderTable();
  });

  document.querySelectorAll("#lb-table thead th[data-sort]").forEach((th) => {
    th.addEventListener("click", () => {
      const key = th.dataset.sort;
      if (state.sortKey === key) {
        state.sortDir = state.sortDir === "desc" ? "asc" : "desc";
      } else {
        state.sortKey = key;
        state.sortDir = ["rank", "cost_per_1m_finnish_words_usd", "tokens_per_finnish_word", "display_name"].includes(key)
          ? "asc"
          : "desc";
      }
      document.querySelectorAll("#lb-table thead th").forEach((h) => h.classList.remove("sorted-asc", "sorted-desc"));
      th.classList.add(state.sortDir === "asc" ? "sorted-asc" : "sorted-desc");
      renderTable();
    });
  });
}

function getFilteredModels() {
  const models = state.data?.models || [];
  return models.filter((m) => {
    if (state.filter === "open" && m.weights !== "open") return false;
    if (state.filter === "closed" && m.weights !== "closed") return false;
    if (state.filter === "pareto" && !m.is_pareto_optimal) return false;
    if (state.search) {
      const hay = `${m.display_name} ${m.model_id} ${m.family} ${m.license}`.toLowerCase();
      if (!hay.includes(state.search)) return false;
    }
    return true;
  });
}

function renderAll() {
  renderTable();
  renderParetoChart();
  renderTokenizerChart();
  renderComparison();
}

function renderTable() {
  const rows = [...getFilteredModels()].sort((a, b) => {
    const va = a[state.sortKey];
    const vb = b[state.sortKey];
    if (va === null || va === undefined) return 1;
    if (vb === null || vb === undefined) return -1;
    if (typeof va === "string") return state.sortDir === "asc" ? va.localeCompare(vb) : vb.localeCompare(va);
    return state.sortDir === "asc" ? va - vb : vb - va;
  });

  const tbody = document.getElementById("lb-tbody");
  tbody.innerHTML = rows
    .map((m) => {
      const checked = state.selectedCompare.includes(m.model_id) ? "checked" : "";
      const star = m.is_pareto_optimal ? `<span class="star" title="Pareto-optimal">★</span>` : "";
      const tie = m.tied_with_rank1 && m.rank > 1 ? `<span class="tie-dot" title="Statistically tied with #1"></span>` : "";
      const tagCls = m.weights === "open" ? "tag-open" : "tag-closed";
      return `
        <tr>
          <td class="num mono">${m.rank}</td>
          <td>
            <div class="model-cell">
              <span class="model-name">${star}${tie}${m.display_name}</span>
              <span class="model-sub">${m.model_id} · ${m.params}</span>
            </div>
          </td>
          <td><span class="tag ${tagCls}">${m.weights === "open" ? "Open" : "Closed"}</span></td>
          <td class="num">
            <div class="score-bar-wrap">
              <span class="score-main">${fmt(m.composite_score, 1)}</span>
              <div class="mini-bar"><div class="mini-bar-fill" style="width:${Math.min(100, m.composite_score)}%"></div></div>
              <span class="ci-text">${fmt(m.ci_95_low, 1)}–${fmt(m.ci_95_high, 1)}</span>
            </div>
          </td>
          <td class="num mono">${m.cost_per_1m_finnish_words_usd !== null ? "$" + fmt(m.cost_per_1m_finnish_words_usd, 2) : "—"}</td>
          <td class="num mono">${fmt(m.tokens_per_finnish_word, 2)}</td>
          <td class="num mono">${fmt(m.prompt_robustness, 1, "%")}</td>
          <td class="num mono">${fmt(m.language_purity, 1, "%")}</td>
          <td class="num mono">${fmt(m.finnish_words_per_sec, 0)}</td>
          <td class="num"><input type="checkbox" class="cmp-box" data-mid="${m.model_id}" ${checked} /></td>
        </tr>
      `;
    })
    .join("");

  tbody.querySelectorAll(".cmp-box").forEach((box) => {
    box.addEventListener("change", (e) => {
      const mid = e.target.dataset.mid;
      if (e.target.checked) {
        if (state.selectedCompare.length >= 3) {
          state.selectedCompare.shift();
        }
        state.selectedCompare.push(mid);
      } else {
        state.selectedCompare = state.selectedCompare.filter((x) => x !== mid);
      }
      renderTable();
      renderComparison();
    });
  });
}

function renderParetoChart() {
  const el = document.getElementById("pareto-chart");
  const models = getFilteredModels().filter((m) => m.cost_per_1m_finnish_words_usd > 0);
  if (!models.length) {
    el.innerHTML = `<p class="muted">No cost data available.</p>`;
    return;
  }

  const W = 560, H = 340, pad = { t: 24, r: 28, b: 48, l: 54 };
  const costs = models.map((m) => m.cost_per_1m_finnish_words_usd);
  const scores = models.map((m) => m.composite_score);
  const minLogX = Math.log10(Math.max(0.05, Math.min(...costs) * 0.75));
  const maxLogX = Math.log10(Math.max(...costs) * 1.35);
  const minY = Math.max(0, Math.floor((Math.min(...scores) - 5) / 5) * 5);
  const maxY = Math.min(100, Math.ceil((Math.max(...scores) + 3) / 5) * 5);

  const sx = (c) => pad.l + ((Math.log10(c) - minLogX) / (maxLogX - minLogX)) * (W - pad.l - pad.r);
  const sy = (s) => H - pad.b - ((s - minY) / Math.max(1, maxY - minY)) * (H - pad.t - pad.b);

  // Pareto frontier curve
  const paretoPts = models
    .filter((m) => m.is_pareto_optimal)
    .sort((a, b) => a.cost_per_1m_finnish_words_usd - b.cost_per_1m_finnish_words_usd);
  const pathD = paretoPts
    .map((m, i) => `${i === 0 ? "M" : "L"} ${sx(m.cost_per_1m_finnish_words_usd).toFixed(1)} ${sy(m.composite_score).toFixed(1)}`)
    .join(" ");

  const xTicks = [0.1, 0.25, 0.5, 1, 2, 5, 10, 20].filter(
    (v) => Math.log10(v) >= minLogX && Math.log10(v) <= maxLogX
  );
  const yStep = maxY - minY > 30 ? 10 : 5;
  const yTicks = [];
  for (let y = minY; y <= maxY; y += yStep) yTicks.push(y);

  let svg = `<svg viewBox="0 0 ${W} ${H}">`;
  // Grid
  yTicks.forEach((y) => {
    const yy = sy(y);
    svg += `<line x1="${pad.l}" y1="${yy}" x2="${W - pad.r}" y2="${yy}" stroke="#e2e8f0" stroke-dasharray="3,3" />`;
    svg += `<text x="${pad.l - 8}" y="${yy + 4}" text-anchor="end" font-size="11" fill="#526077">${y}</text>`;
  });
  xTicks.forEach((x) => {
    const xx = sx(x);
    svg += `<line x1="${xx}" y1="${pad.t}" x2="${xx}" y2="${H - pad.b}" stroke="#e2e8f0" stroke-dasharray="3,3" />`;
    svg += `<text x="${xx}" y="${H - pad.b + 18}" text-anchor="middle" font-size="11" fill="#526077">$${x}</text>`;
  });
  // Axis labels
  svg += `<text x="${(W + pad.l - pad.r) / 2}" y="${H - 8}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#334155">Effective Cost per 1M Finnish Words (USD, log scale)</text>`;
  svg += `<text transform="rotate(-90)" x="${-(H / 2)}" y="16" text-anchor="middle" font-size="11.5" font-weight="600" fill="#334155">Quality Score</text>`;

  if (paretoPts.length >= 2) {
    svg += `<path d="${pathD}" fill="none" stroke="#d97706" stroke-width="2.2" stroke-dasharray="5,4" opacity="0.85" />`;
  }

  models.forEach((m) => {
    const cx = sx(m.cost_per_1m_finnish_words_usd);
    const cy = sy(m.composite_score);
    const fill = m.weights === "open" ? "#059669" : "#6d28d9";
    const stroke = m.is_pareto_optimal ? "#d97706" : "#fff";
    const sw = m.is_pareto_optimal ? 2.6 : 1.5;
    svg += `<circle class="pt" data-mid="${m.model_id}" cx="${cx}" cy="${cy}" r="${m.is_pareto_optimal ? 7 : 5.5}" fill="${fill}" stroke="${stroke}" stroke-width="${sw}" style="cursor:pointer" />`;
    if (m.is_pareto_optimal) {
      svg += `<text x="${cx + 8}" y="${cy - 6}" font-size="10.5" font-weight="600" fill="#0f172a">${m.display_name}</text>`;
    }
  });
  svg += `</svg>`;
  el.innerHTML = svg;

  const tip = document.getElementById("tooltip");
  el.querySelectorAll(".pt").forEach((pt) => {
    pt.addEventListener("mouseenter", (e) => {
      const m = models.find((x) => x.model_id === pt.dataset.mid);
      if (!m) return;
      tip.innerHTML = `<strong>${m.display_name}</strong> (${m.weights})<br/>
        Quality: <strong>${fmt(m.composite_score)}</strong> (${fmt(m.ci_95_low)}–${fmt(m.ci_95_high)})<br/>
        Cost / 1M Fi words: <strong>$${fmt(m.cost_per_1m_finnish_words_usd, 2)}</strong><br/>
        Tokenizer: ${fmt(m.tokens_per_finnish_word, 2)} tok/word${m.is_pareto_optimal ? "<br/>★ Pareto Optimal" : ""}`;
      tip.classList.remove("hidden");
      tip.style.left = `${e.clientX + 14}px`;
      tip.style.top = `${e.clientY - 12}px`;
    });
    pt.addEventListener("mousemove", (e) => {
      tip.style.left = `${e.clientX + 14}px`;
      tip.style.top = `${e.clientY - 12}px`;
    });
    pt.addEventListener("mouseleave", () => tip.classList.add("hidden"));
  });
}

function renderTokenizerChart() {
  const el = document.getElementById("tokenizer-chart");
  const models = getFilteredModels()
    .filter((m) => m.tokens_per_finnish_word !== null)
    .sort((a, b) => a.tokens_per_finnish_word - b.tokens_per_finnish_word)
    .slice(0, 14);
  if (!models.length) {
    el.innerHTML = `<p class="muted">No tokenizer data available.</p>`;
    return;
  }

  const rowH = 24, padL = 165, padR = 54, padT = 10, padB = 26;
  const W = 560, H = padT + padB + models.length * rowH;
  const maxVal = Math.max(3.0, ...models.map((m) => m.tokens_per_finnish_word)) * 1.05;
  const sw = (v) => (v / maxVal) * (W - padL - padR);

  let svg = `<svg viewBox="0 0 ${W} ${H}">`;
  // Reference English baseline (~1.3 tok/word)
  const enX = padL + sw(1.3);
  svg += `<line x1="${enX}" y1="${padT}" x2="${enX}" y2="${H - padB}" stroke="#94a3b8" stroke-dasharray="3,3" />`;
  svg += `<text x="${enX}" y="${H - 8}" text-anchor="middle" font-size="10" fill="#64748b">English avg (~1.3)</text>`;

  models.forEach((m, i) => {
    const y = padT + i * rowH;
    const bw = sw(m.tokens_per_finnish_word);
    const fill = m.tokens_per_finnish_word <= 2.1 ? "#059669" : m.tokens_per_finnish_word <= 2.5 ? "#1d5fd1" : "#d97706";
    svg += `<text x="${padL - 8}" y="${y + 15}" text-anchor="end" font-size="11" fill="#1e293b">${m.display_name.slice(0, 22)}</text>`;
    svg += `<rect x="${padL}" y="${y + 4}" width="${bw.toFixed(1)}" height="14" rx="4" fill="${fill}" opacity="0.88" />`;
    svg += `<text x="${(padL + bw + 6).toFixed(1)}" y="${y + 15}" font-size="11" font-weight="600" fill="#0f172a">${fmt(m.tokens_per_finnish_word, 2)}</text>`;
  });
  svg += `</svg>`;
  el.innerHTML = svg;
}

function renderComparison() {
  const models = state.data?.models || [];
  const chosen = state.selectedCompare
    .map((id) => models.find((m) => m.model_id === id))
    .filter(Boolean);

  document.getElementById("compare-chips").innerHTML = chosen
    .map(
      (m, idx) =>
        `<span class="chip"><span class="chip-dot" style="background:${COMPARE_COLORS[idx]}"></span>${m.display_name} (${fmt(m.composite_score)})</span>`
    )
    .join("");

  const pillars = state.data?.pillars || {};
  document.getElementById("pillar-bars").innerHTML = Object.entries(pillars)
    .map(([pid, pinfo]) => {
      const bars = chosen
        .map((m, idx) => {
          const val = m.pillars?.[pid] ?? 0;
          return `
            <div class="p-row">
              <span>${m.display_name.slice(0, 17)}</span>
              <div class="p-track"><div class="p-fill" style="width:${Math.min(100, val)}%;background:${COMPARE_COLORS[idx]}"></div></div>
              <span class="num mono">${fmt(val, 1)}</span>
            </div>`;
        })
        .join("");
      return `<div class="pillar-card"><h4>${pinfo.label} <span class="muted" style="font-weight:400">· ${pinfo.label_fi || ""}</span></h4>${bars}</div>`;
    })
    .join("");

  // Sub-task breakdown table
  const tasks = state.data?.tasks || {};
  const taskIds = Object.keys(tasks);
  let html = `<table><thead><tr><th>Task</th><th>Pillar</th>${chosen.map((m) => `<th class="num">${m.display_name}</th>`).join("")}</tr></thead><tbody>`;
  taskIds.forEach((tid) => {
    html += `<tr><td><strong>${tasks[tid].name || tid}</strong></td><td class="muted">${tasks[tid].pillar}</td>`;
    chosen.forEach((m) => {
      const sc = m.tasks?.[tid]?.norm_score;
      html += `<td class="num mono">${fmt(sc, 1)}</td>`;
    });
    html += `</tr>`;
  });
  html += `</tbody></table>`;
  document.getElementById("subtask-table-wrap").innerHTML = html;
}

function renderSamples() {
  const sel = document.getElementById("sample-select");
  const promptBox = document.getElementById("sample-prompt-box");
  const respBox = document.getElementById("sample-responses");
  if (!state.samples.length) {
    sel.classList.add("hidden");
    promptBox.textContent = "Sample responses will appear here after running `finbench eval && finbench aggregate`.";
    respBox.innerHTML = "";
    return;
  }

  sel.innerHTML = state.samples
    .map((s, i) => `<option value="${i}">[${s.task_id}] ${s.title}</option>`)
    .join("");

  const draw = (idx) => {
    const s = state.samples[idx];
    promptBox.innerHTML = `<strong>${s.title}</strong> <span class="tag tag-open" style="margin-left:6px">${s.category}</span>\n\n${s.prompt}`;
    respBox.innerHTML = (s.responses || [])
      .map(
        (r) => `
        <div class="resp-card">
          <div class="resp-head">
            <span>${r.display_name}</span>
            <span class="mono" style="color:#003580">Score: ${fmt(r.score, 0)}${r.purity !== null ? ` · Purity: ${fmt(r.purity, 0)}%` : ""}</span>
          </div>
          <div class="resp-body">${r.response_text.replace(/</g, "&lt;")}</div>
          ${r.judge_rationale ? `<div class="resp-rationale">Judge: ${r.judge_rationale}</div>` : ""}
        </div>`
      )
      .join("");
  };
  sel.addEventListener("change", () => draw(Number(sel.value)));
  draw(0);
}

init();
