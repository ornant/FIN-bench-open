/* FIN-bench-open — Responsive Horizontal Bar Leaderboard + Pareto Frontier (EN / FI) */

const state = {
  data: null,
  filter: "all",
  metric: "overall",
  expanded: new Set(),
};

const T = (k) => (window.I18N ? window.I18N.t(k) : k);
const LANG = () => (window.I18N ? window.I18N.getLang() : "en");

const fmt = (v, dec = 1, suffix = "") => {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  const s = Number(v).toFixed(dec);
  return `${LANG() === "fi" ? s.replace(".", ",") : s}${suffix}`;
};

const pillarLabel = (pinfo, fallback) => {
  if (!pinfo) return fallback;
  return LANG() === "fi" ? pinfo.label_fi || pinfo.label : pinfo.label;
};

async function init() {
  try {
    const res = await fetch("data/leaderboard.json");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    state.data = await res.json();
  } catch {
    document.getElementById("bar-leaderboard").innerHTML =
      `<p style="padding:24px 10px;color:#6b7280;font-size:0.9rem;">${T("no_data_error")}</p>`;
    return;
  }

  const d = state.data;
  document.getElementById("suite-version").textContent = `v${d.suite_version || "1.0.0"}`;
  if (d.is_demo_data) {
    document.getElementById("demo-banner").classList.remove("hidden");
  }
  document.getElementById("meta-stamp").textContent =
    `${new Date(d.generated_at).toISOString().slice(0, 10)} · SHA ${String(d.dataset_sha256 || "").slice(0, 8)}`;

  populatePillarSelect();
  bindControls();
  renderAll();

  // Fix cross-page anchor navigation (e.g. methodology.html -> index.html#pareto)
  if (window.location.hash) {
    requestAnimationFrame(() => {
      const target = document.querySelector(window.location.hash);
      if (target) target.scrollIntoView({ behavior: "instant", block: "start" });
      syncNavActive();
    });
  }
  window.addEventListener("hashchange", syncNavActive);

  // Re-render dynamic elements on language toggle
  window.addEventListener("finbench:langchange", () => {
    populatePillarSelect();
    updateChartTitle();
    renderAll();
  });

  // Re-render responsive Pareto chart on viewport resize (debounced)
  let resizeTimer = null;
  window.addEventListener("resize", () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => renderPareto(), 150);
  });

  // Dismiss mobile tap tooltip when tapping outside points
  document.addEventListener("click", (e) => {
    if (!e.target.closest(".pt")) {
      document.getElementById("tooltip")?.classList.add("hidden");
    }
  });
}

function populatePillarSelect() {
  const sel = document.getElementById("pillar-select");
  if (!sel || !state.data) return;
  const current = state.metric;
  sel.innerHTML = `<option value="overall">${T("metric_overall")}</option>`;
  Object.entries(state.data.pillars || {}).forEach(([pid, pinfo]) => {
    const opt = document.createElement("option");
    opt.value = pid;
    opt.textContent = pillarLabel(pinfo, pid);
    sel.appendChild(opt);
  });
  sel.value = current;
}

function updateChartTitle() {
  const titleEl = document.getElementById("chart-title");
  if (!titleEl) return;
  if (state.metric === "overall") {
    titleEl.textContent = T("lb_title");
  } else {
    const pinfo = state.data?.pillars?.[state.metric];
    titleEl.textContent = `${T("lb_title_pillar_prefix")}${pillarLabel(pinfo, state.metric)}`;
  }
}

function syncNavActive() {
  const hash = window.location.hash;
  document.querySelectorAll(".nav .nav-link").forEach((link) => {
    const href = link.getAttribute("href");
    if (hash === "#pareto") {
      link.classList.toggle("active", href === "#pareto");
    } else if (href === "index.html" || href === "#pareto") {
      link.classList.toggle("active", href === "index.html");
    }
  });
}

function bindControls() {
  document.querySelectorAll("#weight-filter .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#weight-filter .seg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.filter = btn.dataset.filter;
      renderAll();
    });
  });

  document.getElementById("pillar-select").addEventListener("change", (e) => {
    state.metric = e.target.value;
    updateChartTitle();
    renderBars();
  });
}

function getFilteredModels() {
  const models = state.data?.models || [];
  return models.filter((m) => {
    if (state.filter === "open" && m.weights !== "open") return false;
    if (state.filter === "closed" && m.weights !== "closed") return false;
    if (state.filter === "pareto" && !m.is_pareto_optimal) return false;
    return true;
  });
}

function getScore(m) {
  if (state.metric === "overall") return m.composite_score ?? 0;
  return m.pillars?.[state.metric] ?? 0;
}

function getCiBounds(m) {
  if (state.metric === "overall") {
    return m.ci_95_low != null && m.ci_95_high != null ? [m.ci_95_low, m.ci_95_high] : null;
  }
  const pair = m.pillar_cis?.[state.metric];
  return Array.isArray(pair) && pair.length === 2 ? pair : null;
}

function renderAll() {
  renderBars();
  renderPareto();
}

function renderBars() {
  const container = document.getElementById("bar-leaderboard");
  const pillars = state.data?.pillars || {};
  const rows = [...getFilteredModels()].sort((a, b) => getScore(b) - getScore(a));

  if (!rows.length) {
    container.innerHTML = `<p style="padding:24px 10px;color:#6b7280;font-size:0.9rem;">${T("no_models_filter")}</p>`;
    return;
  }

  container.innerHTML = rows
    .map((m, idx) => {
      const score = getScore(m);
      const ci = getCiBounds(m);
      const halfCi = ci ? (ci[1] - ci[0]) / 2 : null;
      const ciHtml = ci
        ? `<div class="ci-whisker" style="left:${Math.max(0, ci[0])}%;width:${Math.max(0.4, Math.min(100, ci[1]) - Math.max(0, ci[0]))}%"></div>`
        : "";
      const star = m.is_pareto_optimal ? `<span class="pareto-mark" title="${T("legend_pareto")}">★</span>` : "";
      const weightText = m.weights === "open" ? T("badge_open") : T("badge_closed");
      const isOpen = state.expanded.has(m.model_id);
      const costStr = m.cost_per_1m_finnish_words_usd != null ? `$${fmt(m.cost_per_1m_finnish_words_usd, 2)}` : "—";
      const tokStr = fmt(m.tokens_per_finnish_word, 2);

      let drawerHtml = "";
      if (isOpen) {
        const pillarCards = Object.entries(pillars)
          .map(([pid, pinfo]) => {
            const pv = m.pillars?.[pid] ?? 0;
            const pci = m.pillar_cis?.[pid];
            const ciLbl = lang() === "fi" ? "95 % CI" : "95% CI";
            const tip =
              Array.isArray(pci) && pci.length === 2
                ? `${pillarLabel(pinfo, pid)}: ${fmt(pv, 1)} ± ${fmt((pci[1] - pci[0]) / 2, 1)} (${ciLbl}: ${fmt(pci[0], 1)}–${fmt(pci[1], 1)})`
                : `${pillarLabel(pinfo, pid)}: ${fmt(pv, 1)}`;
            return `
              <div class="drawer-item" title="${tip}">
                <div class="drawer-top"><span>${pillarLabel(pinfo, pid)}</span><strong>${fmt(pv, 1)}</strong></div>
                <div class="drawer-track"><div class="drawer-fill ${m.weights}" style="width:${Math.min(100, pv)}%"></div></div>
              </div>`;
          })
          .join("");
        drawerHtml = `
          <div class="pillar-drawer">
            ${pillarCards}
            <div class="drawer-meta-line">
              <span>ID: ${m.model_id}</span>
              <span>${T("drawer_robustness")}: ${fmt(m.prompt_robustness, 1, "%")}</span>
              <span>${T("drawer_purity")}: ${fmt(m.language_purity, 1, "%")}</span>
              <span>${T("drawer_compliance")}: ${fmt(m.format_compliance, 1, "%")}</span>
              <span>${T("drawer_speed")}: ${fmt(m.finnish_words_per_sec, 0)} ${T("drawer_speed_unit")}</span>
            </div>
          </div>`;
      }

      return `
        <div class="bar-row-wrap">
          <div class="bar-row ${isOpen ? "expanded" : ""}" data-mid="${m.model_id}">
            <span class="rank-num"><span class="chev">▸</span>${idx + 1}</span>
            <div class="model-info">
              <span class="model-title">${m.display_name}${star}</span>
              <span class="model-meta-sub">
                <span class="weight-badge ${m.weights}">${weightText}</span>
                <span>${m.family}</span>
              </span>
            </div>
            <div class="bar-track">
              <div class="bar-fill ${m.weights}" style="width:${Math.min(100, Math.max(0, score))}%"></div>
              ${ciHtml}
            </div>
            <div class="score-cell">
              <span class="score-val">${fmt(score, 1)}</span>
              ${halfCi !== null ? `<span class="score-ci">±${fmt(halfCi, 1)}</span>` : ""}
            </div>
            <span class="meta-cell">${costStr}</span>
            <span class="meta-cell col-tok">${tokStr}</span>
            <div class="mobile-submeta">
              <span>${costStr} ${T("mobile_cost_unit")}</span>
              <span>·</span>
              <span>${tokStr} ${T("mobile_tok_unit")}</span>
            </div>
          </div>
          ${drawerHtml}
        </div>`;
    })
    .join("");

  container.querySelectorAll(".bar-row").forEach((row) => {
    row.addEventListener("click", () => {
      const mid = row.dataset.mid;
      if (state.expanded.has(mid)) state.expanded.delete(mid);
      else state.expanded.add(mid);
      renderBars();
    });
  });
}

function renderPareto() {
  const el = document.getElementById("pareto-chart");
  const filtered = getFilteredModels();
  const models = filtered.filter((m) => m.cost_per_1m_finnish_words_usd > 0 && !m.is_free_tier);
  const freeModels = filtered.filter((m) => m.is_free_tier || m.cost_per_1m_finnish_words_usd === 0);
  if (!models.length) {
    el.innerHTML = `<p class="caption">${T("pareto_empty")}</p>`;
    return;
  }

  // Responsive SVG geometry so mobile phones get crisp, legible fonts instead of shrunk desktop text
  const isCompact = (el.clientWidth || window.innerWidth) < 560;
  const W = isCompact ? 420 : 900;
  const H = isCompact ? 310 : 370;
  const pad = isCompact
    ? { t: 18, r: 22, b: 44, l: 42 }
    : { t: 22, r: 42, b: 50, l: 58 };

  const costs = models.map((m) => m.cost_per_1m_finnish_words_usd);
  const scores = models.map((m) => m.composite_score);
  const minLogX = Math.log10(Math.max(0.01, Math.min(...costs) * 0.72));
  const maxLogX = Math.log10(Math.max(...costs) * 1.55);
  const minY = Math.max(0, Math.floor((Math.min(...scores) - 4) / 5) * 5);
  const maxY = Math.min(100, Math.ceil((Math.max(...scores) + 3) / 5) * 5);

  const sx = (c) => pad.l + ((Math.log10(c) - minLogX) / (maxLogX - minLogX)) * (W - pad.l - pad.r);
  const sy = (s) => H - pad.b - ((s - minY) / Math.max(1, maxY - minY)) * (H - pad.t - pad.b);

  const paretoPts = models
    .filter((m) => m.is_pareto_optimal)
    .sort((a, b) => a.cost_per_1m_finnish_words_usd - b.cost_per_1m_finnish_words_usd);
  const pathD = paretoPts
    .map((m, i) => `${i === 0 ? "M" : "L"} ${sx(m.cost_per_1m_finnish_words_usd).toFixed(1)} ${sy(m.composite_score).toFixed(1)}`)
    .join(" ");

  const allXTicks = isCompact ? [0.02, 0.1, 0.5, 1, 5, 10] : [0.02, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 20];
  const xTicks = allXTicks.filter((v) => Math.log10(v) >= minLogX && Math.log10(v) <= maxLogX);
  const yStep = maxY - minY > 30 ? 10 : 5;
  const yTicks = [];
  for (let y = minY; y <= maxY; y += yStep) yTicks.push(y);

  const tickSize = isCompact ? 10 : 11;
  const axisSize = isCompact ? 10.5 : 12;
  const labelSize = isCompact ? 9.5 : 11;

  let svg = `<svg viewBox="0 0 ${W} ${H}">`;

  yTicks.forEach((y) => {
    const yy = sy(y);
    svg += `<line x1="${pad.l}" y1="${yy}" x2="${W - pad.r}" y2="${yy}" stroke="#f3f4f6" />`;
    svg += `<text x="${pad.l - 8}" y="${yy + 3.5}" text-anchor="end" font-size="${tickSize}" fill="#6b7280">${y}</text>`;
  });
  xTicks.forEach((x) => {
    const xx = sx(x);
    const xLabel = LANG() === "fi" ? String(x).replace(".", ",") : String(x);
    svg += `<line x1="${xx}" y1="${pad.t}" x2="${xx}" y2="${H - pad.b}" stroke="#f3f4f6" />`;
    svg += `<text x="${xx}" y="${H - pad.b + 17}" text-anchor="middle" font-size="${tickSize}" fill="#6b7280">$${xLabel}</text>`;
  });

  svg += `<line x1="${pad.l}" y1="${H - pad.b}" x2="${W - pad.r}" y2="${H - pad.b}" stroke="#d1d5db" />`;
  svg += `<line x1="${pad.l}" y1="${pad.t}" x2="${pad.l}" y2="${H - pad.b}" stroke="#d1d5db" />`;

  svg += `<text x="${(W + pad.l - pad.r) / 2}" y="${H - 8}" text-anchor="middle" font-size="${axisSize}" font-weight="500" fill="#4b5563">${isCompact ? T("pareto_xaxis_short") : T("pareto_xaxis")}</text>`;
  svg += `<text transform="rotate(-90)" x="${-(H - pad.b + pad.t) / 2}" y="${isCompact ? 13 : 18}" text-anchor="middle" font-size="${axisSize}" font-weight="500" fill="#4b5563">${T("pareto_yaxis")}</text>`;

  if (paretoPts.length >= 2) {
    svg += `<path d="${pathD}" fill="none" stroke="#d97706" stroke-width="2" stroke-dasharray="5,4" opacity="0.9" />`;
  }

  const ordered = [...models.filter((m) => !m.is_pareto_optimal), ...paretoPts];
  const placedLabels = [];

  ordered.forEach((m) => {
    const cx = sx(m.cost_per_1m_finnish_words_usd);
    const cy = sy(m.composite_score);
    const fill = m.weights === "open" ? "#059669" : "#7e22ce";
    const stroke = m.is_pareto_optimal ? "#d97706" : "#ffffff";
    const sw = m.is_pareto_optimal ? 2.3 : 1.5;
    const r = m.is_pareto_optimal ? (isCompact ? 5.8 : 6.5) : (isCompact ? 4.8 : 5.2);
    svg += `<circle class="pt" data-mid="${m.model_id}" cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${r}" fill="${fill}" stroke="${stroke}" stroke-width="${sw}" style="cursor:pointer" />`;

    if (m.is_pareto_optimal) {
      const nearRight = cx > W - pad.r - (isCompact ? 95 : 135);
      let lx = nearRight ? cx - 9 : cx + 9;
      let ly = cy - 6;
      const anchor = nearRight ? "end" : "start";
      const minGapY = isCompact ? 12 : 14;
      for (const prev of placedLabels) {
        if (Math.abs(prev.x - lx) < (isCompact ? 80 : 110) && Math.abs(prev.y - ly) < minGapY) {
          ly = prev.y + minGapY;
        }
      }
      placedLabels.push({ x: lx, y: ly });
      const shortName = isCompact && m.display_name.length > 16 ? m.display_name.slice(0, 15) + "…" : m.display_name;
      svg += `<text x="${lx.toFixed(1)}" y="${ly.toFixed(1)}" text-anchor="${anchor}" font-size="${labelSize}" font-weight="600" fill="#111827">${shortName}</text>`;
    }
  });

  svg += `</svg>`;
  if (freeModels.length > 0) {
    const names = freeModels.map((m) => m.display_name).join(", ");
    svg += `<p class="caption" style="margin:8px 0 0;font-size:0.78rem;">${T("pareto_free_note").replace("{models}", names)}</p>`;
  }
  el.innerHTML = svg;

  const tip = document.getElementById("tooltip");
  const showTip = (e, m) => {
    const weightText = m.weights === "open" ? T("badge_open") : T("badge_closed");
    tip.innerHTML =
      `<strong>${m.display_name}</strong> (${weightText})<br/>` +
      `${T("tooltip_score")}: <strong>${fmt(m.composite_score, 1)}</strong> (${fmt(m.ci_95_low, 1)}–${fmt(m.ci_95_high, 1)})<br/>` +
      `${T("tooltip_cost")}: <strong>$${fmt(m.cost_per_1m_finnish_words_usd, 2)}</strong><br/>` +
      `${T("tooltip_tok")}: ${fmt(m.tokens_per_finnish_word, 2)} ${T("tooltip_tok_unit")}` +
      (m.is_pareto_optimal ? `<br/>${T("tooltip_pareto")}` : "");
    tip.classList.remove("hidden");
    const tx = Math.min(window.innerWidth - 268, Math.max(12, e.clientX + 12));
    const ty = Math.max(12, e.clientY - 12);
    tip.style.left = `${tx}px`;
    tip.style.top = `${ty}px`;
  };

  el.querySelectorAll(".pt").forEach((pt) => {
    const m = models.find((x) => x.model_id === pt.dataset.mid);
    if (!m) return;
    pt.addEventListener("mouseenter", (e) => showTip(e, m));
    pt.addEventListener("mousemove", (e) => showTip(e, m));
    pt.addEventListener("click", (e) => {
      e.stopPropagation();
      showTip(e, m);
    });
    pt.addEventListener("mouseleave", () => tip.classList.add("hidden"));
  });
}

init();
