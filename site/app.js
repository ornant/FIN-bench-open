/* FIN-bench-open — Minimal Horizontal Bar Leaderboard + Colored Pareto Frontier */

const state = {
  data: null,
  filter: "all",
  metric: "overall",
  expanded: new Set(),
};

const fmt = (v, dec = 1, suffix = "") =>
  v === null || v === undefined || Number.isNaN(v) ? "—" : `${Number(v).toFixed(dec)}${suffix}`;

async function init() {
  try {
    const res = await fetch("data/leaderboard.json");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    state.data = await res.json();
  } catch {
    document.getElementById("bar-leaderboard").innerHTML =
      `<p style="padding:24px 10px;color:#6b7280;font-size:0.9rem;">No data found at <code>site/data/leaderboard.json</code>. Run <code>uv run finbench eval &amp;&amp; uv run finbench aggregate</code>.</p>`;
    return;
  }

  const d = state.data;
  document.getElementById("suite-version").textContent = `v${d.suite_version || "1.0.0"}`;
  if (d.is_demo_data) {
    document.getElementById("demo-banner").classList.remove("hidden");
  }
  document.getElementById("meta-stamp").textContent =
    `${new Date(d.generated_at).toISOString().slice(0, 10)} · SHA ${String(d.dataset_sha256 || "").slice(0, 8)}`;

  const sel = document.getElementById("pillar-select");
  Object.entries(d.pillars || {}).forEach(([pid, pinfo]) => {
    const opt = document.createElement("option");
    opt.value = pid;
    opt.textContent = pinfo.label;
    sel.appendChild(opt);
  });

  bindControls();
  renderAll();

  // Fix cross-page anchor navigation (e.g. methodology.html -> index.html#pareto)
  // after async data render expands the leaderboard height above #pareto.
  if (window.location.hash) {
    requestAnimationFrame(() => {
      const target = document.querySelector(window.location.hash);
      if (target) {
        target.scrollIntoView({ behavior: "instant", block: "start" });
      }
      syncNavActive();
    });
  }
  window.addEventListener("hashchange", syncNavActive);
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
    const titleEl = document.getElementById("chart-title");
    if (state.metric === "overall") {
      titleEl.textContent = "Overall Score";
    } else {
      const pinfo = state.data.pillars?.[state.metric];
      titleEl.textContent = pinfo ? `${pinfo.label} (${pinfo.label_fi})` : state.metric;
    }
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

function renderAll() {
  renderBars();
  renderPareto();
}

function renderBars() {
  const container = document.getElementById("bar-leaderboard");
  const pillars = state.data?.pillars || {};
  const rows = [...getFilteredModels()].sort((a, b) => getScore(b) - getScore(a));

  if (!rows.length) {
    container.innerHTML = `<p style="padding:24px 10px;color:#6b7280;font-size:0.9rem;">No models match this filter.</p>`;
    return;
  }

  container.innerHTML = rows
    .map((m, idx) => {
      const score = getScore(m);
      const isOverall = state.metric === "overall";
      const halfCi =
        isOverall && m.ci_95_high != null && m.ci_95_low != null
          ? (m.ci_95_high - m.ci_95_low) / 2
          : null;
      const ciHtml =
        isOverall && m.ci_95_low != null && m.ci_95_high != null
          ? `<div class="ci-whisker" style="left:${Math.max(0, m.ci_95_low)}%;width:${Math.max(0.4, m.ci_95_high - m.ci_95_low)}%"></div>`
          : "";
      const star = m.is_pareto_optimal ? `<span class="pareto-mark" title="Pareto-optimal">★</span>` : "";
      const isOpen = state.expanded.has(m.model_id);

      let drawerHtml = "";
      if (isOpen) {
        const pillarCards = Object.entries(pillars)
          .map(([pid, pinfo]) => {
            const pv = m.pillars?.[pid] ?? 0;
            return `
              <div class="drawer-item">
                <div class="drawer-top"><span>${pinfo.label}</span><strong>${fmt(pv, 1)}</strong></div>
                <div class="drawer-track"><div class="drawer-fill ${m.weights}" style="width:${Math.min(100, pv)}%"></div></div>
              </div>`;
          })
          .join("");
        drawerHtml = `
          <div class="pillar-drawer">
            ${pillarCards}
            <div class="drawer-meta-line">
              <span>ID: ${m.model_id}</span>
              <span>Prompt Robustness: ${fmt(m.prompt_robustness, 1, "%")}</span>
              <span>Fi Purity: ${fmt(m.language_purity, 1, "%")}</span>
              <span>Format Compliance: ${fmt(m.format_compliance, 1, "%")}</span>
              <span>Speed*: ${fmt(m.finnish_words_per_sec, 0)} Fi words/s</span>
            </div>
          </div>`;
      }

      const iconHtml = window.renderModelIcon ? window.renderModelIcon(m.model_id, m.family) : "";

      return `
        <div class="bar-row-wrap">
          <div class="bar-row ${isOpen ? "expanded" : ""}" data-mid="${m.model_id}">
            <span class="rank-num"><span class="chev">▸</span>${idx + 1}</span>
            <div class="model-cell">
              ${iconHtml}
              <div class="model-info">
                <span class="model-title">${m.display_name}${star}</span>
                <span class="model-meta-sub">
                  <span class="weight-badge ${m.weights}">${m.weights === "open" ? "Open" : "Closed"}</span>
                  <span>${m.family}</span>
                </span>
              </div>
            </div>
            <div class="bar-track">
              <div class="bar-fill ${m.weights}" style="width:${Math.min(100, Math.max(0, score))}%"></div>
              ${ciHtml}
            </div>
            <div class="score-cell">
              <span class="score-val">${fmt(score, 1)}</span>
              ${halfCi !== null ? `<span class="score-ci">±${fmt(halfCi, 1)}</span>` : ""}
            </div>
            <span class="meta-cell">${m.cost_per_1m_finnish_words_usd != null ? "$" + fmt(m.cost_per_1m_finnish_words_usd, 2) : "—"}</span>
            <span class="meta-cell">${fmt(m.tokens_per_finnish_word, 2)}</span>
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
  const models = getFilteredModels().filter((m) => m.cost_per_1m_finnish_words_usd > 0);
  if (!models.length) {
    el.innerHTML = `<p class="caption">No cost data available for current filter.</p>`;
    return;
  }

  const W = 900, H = 370, pad = { t: 22, r: 42, b: 50, l: 58 };
  const costs = models.map((m) => m.cost_per_1m_finnish_words_usd);
  const scores = models.map((m) => m.composite_score);
  const minLogX = Math.log10(Math.max(0.04, Math.min(...costs) * 0.72));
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

  const xTicks = [0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 20].filter(
    (v) => Math.log10(v) >= minLogX && Math.log10(v) <= maxLogX
  );
  const yStep = maxY - minY > 30 ? 10 : 5;
  const yTicks = [];
  for (let y = minY; y <= maxY; y += yStep) yTicks.push(y);

  let svg = `<svg viewBox="0 0 ${W} ${H}">`;

  // Hairline grid
  yTicks.forEach((y) => {
    const yy = sy(y);
    svg += `<line x1="${pad.l}" y1="${yy}" x2="${W - pad.r}" y2="${yy}" stroke="#f3f4f6" />`;
    svg += `<text x="${pad.l - 10}" y="${yy + 4}" text-anchor="end" font-size="11" fill="#6b7280">${y}</text>`;
  });
  xTicks.forEach((x) => {
    const xx = sx(x);
    svg += `<line x1="${xx}" y1="${pad.t}" x2="${xx}" y2="${H - pad.b}" stroke="#f3f4f6" />`;
    svg += `<text x="${xx}" y="${H - pad.b + 20}" text-anchor="middle" font-size="11" fill="#6b7280">$${x}</text>`;
  });

  // Axes
  svg += `<line x1="${pad.l}" y1="${H - pad.b}" x2="${W - pad.r}" y2="${H - pad.b}" stroke="#d1d5db" />`;
  svg += `<line x1="${pad.l}" y1="${pad.t}" x2="${pad.l}" y2="${H - pad.b}" stroke="#d1d5db" />`;

  svg += `<text x="${(W + pad.l - pad.r) / 2}" y="${H - 10}" text-anchor="middle" font-size="12" font-weight="500" fill="#4b5563">Effective Cost per 1M Finnish Words (USD, log scale)</text>`;
  svg += `<text transform="rotate(-90)" x="${-(H - pad.b + pad.t) / 2}" y="18" text-anchor="middle" font-size="12" font-weight="500" fill="#4b5563">Overall Score</text>`;

  // Amber dashed Pareto frontier curve
  if (paretoPts.length >= 2) {
    svg += `<path d="${pathD}" fill="none" stroke="#d97706" stroke-width="2" stroke-dasharray="5,4" opacity="0.9" />`;
  }

  // Non-pareto points first, then pareto points on top
  const ordered = [
    ...models.filter((m) => !m.is_pareto_optimal),
    ...paretoPts,
  ];
  const placedLabels = [];

  ordered.forEach((m) => {
    const cx = sx(m.cost_per_1m_finnish_words_usd);
    const cy = sy(m.composite_score);
    const fill = m.weights === "open" ? "#059669" : "#6d28d9";
    const stroke = m.is_pareto_optimal ? "#d97706" : "#ffffff";
    const sw = m.is_pareto_optimal ? 2.4 : 1.5;
    const r = m.is_pareto_optimal ? 6.5 : 5.2;
    svg += `<circle class="pt" data-mid="${m.model_id}" cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${r}" fill="${fill}" stroke="${stroke}" stroke-width="${sw}" style="cursor:pointer" />`;

    if (m.is_pareto_optimal) {
      const nearRight = cx > W - pad.r - 135;
      let lx = nearRight ? cx - 10 : cx + 10;
      let ly = cy - 6;
      const anchor = nearRight ? "end" : "start";
      // Light anti-overlap stagger if two Pareto labels sit close together
      for (const prev of placedLabels) {
        if (Math.abs(prev.x - lx) < 110 && Math.abs(prev.y - ly) < 14) {
          ly = prev.y + 15;
        }
      }
      placedLabels.push({ x: lx, y: ly });
      svg += `<text x="${lx.toFixed(1)}" y="${ly.toFixed(1)}" text-anchor="${anchor}" font-size="11" font-weight="600" fill="#111827">${m.display_name}</text>`;
    }
  });

  svg += `</svg>`;
  el.innerHTML = svg;

  const tip = document.getElementById("tooltip");
  el.querySelectorAll(".pt").forEach((pt) => {
    pt.addEventListener("mouseenter", (e) => {
      const m = models.find((x) => x.model_id === pt.dataset.mid);
      if (!m) return;
      const iconHtml = window.renderModelIcon ? window.renderModelIcon(m.model_id, m.family) : "";
      tip.innerHTML =
        `<div class="tooltip-head">${iconHtml}<strong>${m.display_name}</strong></div>` +
        `Score: <strong>${fmt(m.composite_score, 1)}</strong> (${fmt(m.ci_95_low, 1)}–${fmt(m.ci_95_high, 1)})<br/>` +
        `Cost / 1M Fi words*: <strong>$${fmt(m.cost_per_1m_finnish_words_usd, 2)}</strong><br/>` +
        `Tokenizer: ${fmt(m.tokens_per_finnish_word, 2)} tok/word` +
        (m.is_pareto_optimal ? `<br/>★ Pareto-optimal` : "");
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

init();
