/* FIN-bench-open v2.0 — Responsive Horizontal Bar Leaderboard + Reasoning-Adjusted Pareto Frontier (EN / FI) */

const state = {
  data: null,
  filter: "all",
  metric: "overall",
  expanded: new Set(),
};

const T = (k) => (window.I18N ? window.I18N.t(k) : k);
const LANG = () => (window.I18N ? window.I18N.getLang() : "en");

function escHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

const fmt = (v, dec = 1, suffix = "") => {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
  const s = Number(v).toFixed(dec);
  return `${LANG() === "fi" ? s.replace(".", ",") : s}${suffix}`;
};

const fmtUsd = (v) => {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
  const n = Number(v);
  if (n === 0) return "$0";
  const dec = n < 0.1 ? 3 : 2;
  return `$${fmt(n, dec)}`;
};

const getBenchCost = (m) => {
  if (m.eval_cost_live_usd != null && Number(m.eval_cost_live_usd) > 0) {
    return Number(m.eval_cost_live_usd);
  }
  if (m.cost_per_1m_finnish_words_usd != null && Number(m.cost_per_1m_finnish_words_usd) > 0) {
    return Number(m.cost_per_1m_finnish_words_usd);
  }
  return m.is_free_tier ? 0 : null;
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
    const el = document.getElementById("bar-leaderboard");
    if (el) {
      el.innerHTML = `<p style="padding:24px 10px;color:#6b7280;font-size:0.9rem;">${T("no_data_error")}</p>`;
    }
    return;
  }

  const d = state.data;
  const verEl = document.getElementById("suite-version");
  if (verEl) verEl.textContent = `v${d.suite_version || "2.0.0"}`;
  if (d.is_demo_data) {
    document.getElementById("demo-banner")?.classList.remove("hidden");
  }
  const stampEl = document.getElementById("meta-stamp");
  if (stampEl) {
    const dt = d.generated_at ? new Date(d.generated_at) : null;
    const dateStr = dt && !Number.isNaN(dt.getTime()) ? dt.toISOString().slice(0, 10) : "—";
    const shaStr = String(d.dataset_sha256 || "").slice(0, 8) || "—";
    stampEl.textContent = `${dateStr} · SHA ${shaStr}`;
  }

  populatePillarSelect();
  bindControls();
  renderAll();

  // Safe cross-page anchor navigation
  if (window.location.hash && /^#[A-Za-z][\w-]*$/.test(window.location.hash)) {
    requestAnimationFrame(() => {
      try {
        const target = document.getElementById(window.location.hash.slice(1));
        if (target) target.scrollIntoView({ behavior: "instant", block: "start" });
      } catch {}
      syncNavActive();
    });
  }
  window.addEventListener("hashchange", syncNavActive);

  window.addEventListener("finbench:langchange", () => {
    populatePillarSelect();
    updateChartTitle();
    renderAll();
  });

  let resizeTimer = null;
  window.addEventListener("resize", () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => renderPareto(), 150);
  });

  // Hide floating tooltip on scroll or outside tap
  window.addEventListener(
    "scroll",
    () => {
      document.getElementById("tooltip")?.classList.add("hidden");
    },
    { passive: true }
  );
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
  sel.innerHTML = "";
  const optAll = document.createElement("option");
  optAll.value = "overall";
  optAll.textContent = T("metric_overall");
  sel.appendChild(optAll);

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

  document.getElementById("pillar-select")?.addEventListener("change", (e) => {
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
  if (state.metric === "overall") return Number(m.composite_score ?? 0);
  return Number(m.pillars?.[state.metric] ?? 0);
}

function getCiBounds(m) {
  if (state.metric === "overall") {
    return m.ci_95_low != null && m.ci_95_high != null ? [Number(m.ci_95_low), Number(m.ci_95_high)] : null;
  }
  const pair = m.pillar_cis?.[state.metric];
  return Array.isArray(pair) && pair.length === 2 ? [Number(pair[0]), Number(pair[1])] : null;
}

function renderAll() {
  renderBars();
  renderPareto();
}

function toggleRow(mid) {
  if (state.expanded.has(mid)) state.expanded.delete(mid);
  else state.expanded.add(mid);
  renderBars();
}

function renderBars() {
  const container = document.getElementById("bar-leaderboard");
  if (!container) return;
  const pillars = state.data?.pillars || {};

  // Always sort complete runs ahead of partial/incomplete runs
  const rows = [...getFilteredModels()].sort((a, b) => {
    const compDiff = (b.is_complete !== false ? 1 : 0) - (a.is_complete !== false ? 1 : 0);
    if (compDiff !== 0) return compDiff;
    return getScore(b) - getScore(a);
  });

  if (!rows.length) {
    container.innerHTML = `<p style="padding:24px 10px;color:#6b7280;font-size:0.9rem;">${escHtml(T("no_models_filter"))}</p>`;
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
      const star = m.is_pareto_optimal
        ? `<span class="pareto-mark" title="${escHtml(T("legend_pareto"))}">★</span>`
        : "";
      const weightText = m.weights === "open" ? T("badge_open") : T("badge_closed");
      const weightCls = m.weights === "open" ? "open" : "closed";
      const isOpen = state.expanded.has(m.model_id);
      const benchCost = getBenchCost(m);
      const costStr = fmtUsd(benchCost);
      const tokStr = fmt(m.tokens_per_finnish_word, 2);

      // Rank Tier badge (Holm-Bonferroni FWER tier) & clean reasoning mode label (no % clutter on main row)
      let tierBadge = "";
      if (m.is_complete === false) {
        tierBadge = `<span class="partial-badge" title="${escHtml(T("badge_partial_title"))}">${escHtml(T("badge_partial"))}</span>`;
      } else if (state.metric === "overall" && m.rank_tier != null) {
        const tCls = Number(m.rank_tier) === 1 ? "tier-pill tier-1" : "tier-pill";
        tierBadge = `<span class="${tCls}" title="${escHtml(T("tier_tooltip"))}">T${escHtml(m.rank_tier)}</span>`;
      }
      const reasLbl = m.reasoning_label || "Default";
      const reasTag = `<span class="reason-tag" title="${escHtml(T("reasoning_tooltip"))}">· ${escHtml(reasLbl)}</span>`;

      let drawerHtml = "";
      if (isOpen) {
        const ciLbl = LANG() === "fi" ? "95 % CI" : "95% CI";
        const pillarCards = Object.entries(pillars)
          .map(([pid, pinfo]) => {
            const pv = Number(m.pillars?.[pid] ?? 0);
            const pci = m.pillar_cis?.[pid];
            const lbl = pillarLabel(pinfo, pid);
            const tip =
              Array.isArray(pci) && pci.length === 2
                ? `${lbl}: ${fmt(pv, 1)} ± ${fmt((pci[1] - pci[0]) / 2, 1)} (${ciLbl}: ${fmt(pci[0], 1)}–${fmt(pci[1], 1)})`
                : `${lbl}: ${fmt(pv, 1)}`;
            return `
              <div class="drawer-item" title="${escHtml(tip)}">
                <div class="drawer-top">
                  <span>${escHtml(lbl)}</span>
                  <strong>${escHtml(fmt(pv, 1))}</strong>
                </div>
                <div class="drawer-track"><div class="drawer-fill ${weightCls}" style="width:${Math.min(100, Math.max(0, pv))}%"></div></div>
              </div>`;
          })
          .join("");

        const kpiCell = (label, value, sub = "") => `
          <div class="kpi-cell">
            <span class="kpi-label">${escHtml(label)}</span>
            <span class="kpi-val">${escHtml(value)}${sub ? ` <span class="kpi-sub">${escHtml(sub)}</span>` : ""}</span>
          </div>`;

        const ttftVal = m.ttft_ms != null ? `${fmt(m.ttft_ms, 0)} ms` : "—";
        const decodeNum = m.decode_tokens_per_sec ?? m.median_tokens_per_sec;
        const decodeVal = decodeNum != null ? `${fmt(decodeNum, 0)} tok/s` : "—";
        const visVal = m.finnish_words_per_sec != null ? `${fmt(m.finnish_words_per_sec, 1)} ${T("drawer_speed_unit")}` : "—";
        const consVal = m.prompt_fleiss_kappa != null
          ? `κ ${fmt(m.prompt_fleiss_kappa, 2)}`
          : fmt(m.prompt_robustness, 1, "%");
        const consSub = (m.prompt_fleiss_kappa != null && m.prompt_robustness != null)
          ? `(${fmt(m.prompt_robustness, 1, "%")})`
          : "";

        const kpisHtml = [
          kpiCell(T("drawer_ttft"), ttftVal),
          kpiCell(T("drawer_decode"), decodeVal),
          kpiCell(T("drawer_speed"), visVal),
          kpiCell(T("drawer_robustness"), consVal, consSub),
          kpiCell(T("drawer_purity"), fmt(m.language_purity, 1, "%")),
          kpiCell(T("drawer_compliance"), fmt(m.format_compliance, 1, "%")),
        ].join("");

        const footParts = [`<code>${escHtml(m.model_id)}</code>`];
        footParts.push(`<span>${escHtml(T("drawer_reasoning"))}: ${escHtml(reasLbl)}</span>`);
        if (m.wmt_chrf_pp != null) footParts.push(`<span>WMT chrF++ ${escHtml(fmt(m.wmt_chrf_pp, 1))}</span>`);
        if (m.native_open_score != null && m.native_constraints_score != null) {
          footParts.push(
            `<span>${escHtml(T("drawer_native_split"))}: ${escHtml(fmt(m.native_open_score, 1))} / ${escHtml(fmt(m.native_constraints_score, 1))}</span>`
          );
        }
        if (m.holm_p_vs_rank1 != null && Number(m.rank) > 1) {
          const pStr = Number(m.holm_p_vs_rank1) < 0.001 ? "< 0.001" : fmt(m.holm_p_vs_rank1, 3);
          footParts.push(`<span>vs #1: p = ${escHtml(pStr)}</span>`);
        }

        drawerHtml = `
          <div class="pillar-drawer">
            <div class="drawer-pillars-grid">${pillarCards}</div>
            <div class="drawer-kpis">${kpisHtml}</div>
            <div class="drawer-foot">${footParts.join("")}</div>
          </div>`;
      }

      return `
        <div class="bar-row-wrap">
          <div class="bar-row ${isOpen ? "expanded" : ""}" data-mid="${escHtml(m.model_id)}" tabindex="0" role="button" aria-expanded="${isOpen ? "true" : "false"}">
            <span class="rank-num"><span class="chev">▸</span>${idx + 1}</span>
            <div class="model-info">
              <span class="model-title">${escHtml(m.display_name)}${star}</span>
              <span class="model-meta-sub">
                <span class="weight-badge ${weightCls}">${escHtml(weightText)}</span>
                ${tierBadge}
                <span>${escHtml(m.family)}</span>
                ${reasTag}
              </span>
            </div>
            <div class="bar-track">
              <div class="bar-fill ${weightCls}" style="width:${Math.min(100, Math.max(0, score))}%"></div>
              ${ciHtml}
            </div>
            <div class="score-cell">
              <span class="score-val">${escHtml(fmt(score, 1))}</span>
              ${halfCi !== null ? `<span class="score-ci">±${escHtml(fmt(halfCi, 1))}</span>` : ""}
            </div>
            <span class="meta-cell">${escHtml(costStr)}</span>
            <span class="meta-cell col-tok">${escHtml(tokStr)}</span>
            <div class="mobile-submeta">
              <span>${escHtml(costStr)} ${escHtml(T("mobile_cost_unit"))}</span>
              <span>·</span>
              <span>${escHtml(tokStr)} ${escHtml(T("mobile_tok_unit"))}</span>
            </div>
          </div>
          ${drawerHtml}
        </div>`;
    })
    .join("");

  container.querySelectorAll(".bar-row").forEach((row) => {
    row.addEventListener("click", () => toggleRow(row.dataset.mid));
    row.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        toggleRow(row.dataset.mid);
      }
    });
  });
}

function computeSubsetParetoIds(models) {
  const completePaid = models.filter((m) => m.is_complete !== false && !m.is_free_tier && (getBenchCost(m) || 0) > 0);
  const paretoIds = new Set();
  for (const m of completePaid) {
    const cm = getBenchCost(m);
    const sm = Number(m.composite_score ?? 0);
    let dominated = false;
    for (const o of completePaid) {
      if (o.model_id === m.model_id) continue;
      const co = getBenchCost(o);
      const so = Number(o.composite_score ?? 0);
      if (co <= cm && so >= sm && (co < cm || so > sm)) {
        dominated = true;
        break;
      }
    }
    if (!dominated) paretoIds.add(m.model_id);
  }
  return paretoIds;
}

function generateLogTicks(minLogX, maxLogX, isCompact) {
  const mults = isCompact ? [1, 5] : [1, 2, 5];
  const minExp = Math.floor(minLogX) - 1;
  const maxExp = Math.ceil(maxLogX) + 1;
  const ticks = [];
  for (let exp = minExp; exp <= maxExp; exp++) {
    const base = Math.pow(10, exp);
    for (const mult of mults) {
      const val = Number((mult * base).toPrecision(2));
      const lv = Math.log10(val);
      if (lv >= minLogX + 0.02 && lv <= maxLogX - 0.02) {
        ticks.push(val);
      }
    }
  }
  return ticks;
}

function renderPareto() {
  const el = document.getElementById("pareto-chart");
  if (!el) return;
  const filtered = getFilteredModels();
  const models = filtered.filter((m) => m.is_complete !== false && !m.is_free_tier && (getBenchCost(m) || 0) > 0);
  const freeModels = filtered.filter((m) => m.is_free_tier || getBenchCost(m) === 0);
  if (!models.length) {
    el.innerHTML = `<p class="caption">${escHtml(T("pareto_empty"))}</p>`;
    return;
  }

  // Recompute Pareto frontier dynamically over the currently visible subset (e.g. Open Weight only!)
  const subsetParetoIds = state.filter === "pareto"
    ? new Set(models.map((m) => m.model_id))
    : computeSubsetParetoIds(models);

  const isCompact = (el.clientWidth || window.innerWidth) < 560;
  const W = isCompact ? 420 : 900;
  const H = isCompact ? 315 : 375;
  const pad = isCompact
    ? { t: 20, r: 24, b: 46, l: 42 }
    : { t: 24, r: 44, b: 52, l: 58 };

  const costs = models.map((m) => getBenchCost(m));
  const scores = models.map((m) => Number(m.composite_score ?? 0));
  const minC = Math.max(0.002, Math.min(...costs) * 0.72);
  const maxC = Math.max(minC * 2.0, Math.max(...costs) * 1.55);
  const minLogX = Math.log10(minC);
  const maxLogX = Math.log10(maxC);
  const logSpan = Math.max(0.25, maxLogX - minLogX);

  const minY = Math.max(0, Math.floor((Math.min(...scores) - 4) / 5) * 5);
  const maxY = Math.min(100, Math.max(minY + 10, Math.ceil((Math.max(...scores) + 3) / 5) * 5));

  const sx = (c) => pad.l + ((Math.log10(Math.max(1e-4, c)) - minLogX) / logSpan) * (W - pad.l - pad.r);
  const sy = (s) => H - pad.b - ((s - minY) / Math.max(1, maxY - minY)) * (H - pad.t - pad.b);

  const paretoPts = models
    .filter((m) => subsetParetoIds.has(m.model_id))
    .sort((a, b) => getBenchCost(a) - getBenchCost(b));
  const pathD = paretoPts
    .map((m, i) => `${i === 0 ? "M" : "L"} ${sx(getBenchCost(m)).toFixed(1)} ${sy(m.composite_score).toFixed(1)}`)
    .join(" ");

  const xTicks = generateLogTicks(minLogX, maxLogX, isCompact);
  const yStep = maxY - minY > 30 ? 10 : 5;
  const yTicks = [];
  for (let y = minY; y <= maxY; y += yStep) yTicks.push(y);

  const tickSize = isCompact ? 10 : 11;
  const axisSize = isCompact ? 10.5 : 12;
  const labelSize = isCompact ? 9.5 : 11;

  let svg = `<svg viewBox="0 0 ${W} ${H}">`;

  yTicks.forEach((y) => {
    const yy = sy(y);
    svg += `<line x1="${pad.l}" y1="${yy.toFixed(1)}" x2="${W - pad.r}" y2="${yy.toFixed(1)}" stroke="#f3f4f6" />`;
    svg += `<text x="${pad.l - 8}" y="${(yy + 3.5).toFixed(1)}" text-anchor="end" font-size="${tickSize}" fill="#6b7280">${y}</text>`;
  });
  xTicks.forEach((x) => {
    const xx = sx(x);
    const xLabel = LANG() === "fi" ? String(x).replace(".", ",") : String(x);
    svg += `<line x1="${xx.toFixed(1)}" y1="${pad.t}" x2="${xx.toFixed(1)}" y2="${H - pad.b}" stroke="#f3f4f6" />`;
    svg += `<text x="${xx.toFixed(1)}" y="${H - pad.b + 17}" text-anchor="middle" font-size="${tickSize}" fill="#6b7280">$${escHtml(xLabel)}</text>`;
  });

  svg += `<line x1="${pad.l}" y1="${H - pad.b}" x2="${W - pad.r}" y2="${H - pad.b}" stroke="#d1d5db" />`;
  svg += `<line x1="${pad.l}" y1="${pad.t}" x2="${pad.l}" y2="${H - pad.b}" stroke="#d1d5db" />`;

  svg += `<text x="${(W + pad.l - pad.r) / 2}" y="${H - 8}" text-anchor="middle" font-size="${axisSize}" font-weight="500" fill="#4b5563">${escHtml(isCompact ? T("pareto_xaxis_short") : T("pareto_xaxis"))}</text>`;
  svg += `<text transform="rotate(-90)" x="${-(H - pad.b + pad.t) / 2}" y="${isCompact ? 13 : 18}" text-anchor="middle" font-size="${axisSize}" font-weight="500" fill="#4b5563">${escHtml(T("pareto_yaxis"))}</text>`;

  if (paretoPts.length >= 2) {
    svg += `<path d="${pathD}" fill="none" stroke="#d97706" stroke-width="2" stroke-dasharray="5,4" opacity="0.9" />`;
  }

  const ordered = [...models.filter((m) => !subsetParetoIds.has(m.model_id)), ...paretoPts];
  const placedLabels = [];

  ordered.forEach((m) => {
    const costVal = getBenchCost(m);
    const cx = sx(costVal);
    const cy = sy(m.composite_score);
    const isPar = subsetParetoIds.has(m.model_id);
    const fill = m.weights === "open" ? "#059669" : "#7e22ce";
    const stroke = isPar ? "#d97706" : "#ffffff";
    const sw = isPar ? 2.3 : 1.5;
    const r = isPar ? (isCompact ? 5.8 : 6.5) : (isCompact ? 4.8 : 5.2);
    svg += `<circle class="pt" data-mid="${escHtml(m.model_id)}" cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${r}" fill="${fill}" stroke="${stroke}" stroke-width="${sw}" style="cursor:pointer" />`;

    if (isPar) {
      const nearRight = cx > W - pad.r - (isCompact ? 95 : 145);
      const lx = nearRight ? cx - 9 : cx + 9;
      let ly = cy - 7;
      const anchor = nearRight ? "end" : "start";
      const minGapY = isCompact ? 13 : 15;
      const minGapX = isCompact ? 86 : 120;

      // Iterative bidirectional collision avoidance clamped strictly within plot box
      for (let pass = 0; pass < 4; pass++) {
        let moved = false;
        for (const prev of placedLabels) {
          if (Math.abs(prev.x - lx) < minGapX && Math.abs(prev.y - ly) < minGapY) {
            if (ly <= prev.y && ly - minGapY >= pad.t + 10) {
              ly = prev.y - minGapY;
            } else {
              ly = prev.y + minGapY;
            }
            moved = true;
          }
        }
        ly = Math.max(pad.t + 11, Math.min(H - pad.b - 6, ly));
        if (!moved) break;
      }
      placedLabels.push({ x: lx, y: ly });
      const shortName = isCompact && m.display_name.length > 16 ? m.display_name.slice(0, 15) + "…" : m.display_name;
      svg += `<text x="${lx.toFixed(1)}" y="${ly.toFixed(1)}" text-anchor="${anchor}" font-size="${labelSize}" font-weight="600" fill="#111827">${escHtml(shortName)}</text>`;
    }
  });

  svg += `</svg>`;
  if (freeModels.length > 0) {
    const names = freeModels.map((m) => escHtml(m.display_name)).join(", ");
    svg += `<p class="caption" style="margin:8px 0 0;font-size:0.78rem;">${escHtml(T("pareto_free_note")).replace("{models}", names)}</p>`;
  }
  el.innerHTML = svg;

  const tip = document.getElementById("tooltip");
  if (!tip) return;
  const showTip = (e, m) => {
    const weightText = m.weights === "open" ? T("badge_open") : T("badge_closed");
    const costVal = getBenchCost(m);
    const isPar = subsetParetoIds.has(m.model_id);
    const reasLine = `${escHtml(T("drawer_reasoning"))}: ${escHtml(m.reasoning_label || "Default")}`;
    const speedLine = m.finnish_words_per_sec != null
      ? `<br/>${escHtml(T("drawer_speed"))}: ${escHtml(fmt(m.finnish_words_per_sec, 1))} ${escHtml(T("drawer_speed_unit"))}`
      : "";
    tip.innerHTML =
      `<strong>${escHtml(m.display_name)}</strong> (${escHtml(weightText)})<br/>` +
      `${escHtml(T("tooltip_score"))}: <strong>${escHtml(fmt(m.composite_score, 1))}</strong> (${escHtml(fmt(m.ci_95_low, 1))}–${escHtml(fmt(m.ci_95_high, 1))})<br/>` +
      `${escHtml(T("tooltip_cost"))}: <strong>${escHtml(fmtUsd(costVal))}</strong><br/>` +
      `${escHtml(T("tooltip_tok"))}: ${escHtml(fmt(m.tokens_per_finnish_word, 2))} ${escHtml(T("tooltip_tok_unit"))}<br/>` +
      reasLine +
      speedLine +
      (isPar ? `<br/>${escHtml(T("tooltip_pareto"))}` : "");
    tip.classList.remove("hidden");
    const rect = tip.getBoundingClientRect();
    const tx = Math.min(window.innerWidth - rect.width - 12, Math.max(12, e.clientX + 12));
    const ty = Math.min(window.innerHeight - rect.height - 12, Math.max(12, e.clientY - 14));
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
