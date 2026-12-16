/* FIN-bench-open: Responsive Horizontal Bar Leaderboard + Reasoning-Adjusted Pareto Frontier (EN / FI) */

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
  if (v === null || v === undefined || v === "") return "—";
  const raw = Number(v);
  if (!Number.isFinite(raw)) return "—";
  const n = Math.abs(raw) < 0.5 * Math.pow(10, -dec) ? 0 : raw;
  const s = n.toFixed(dec).replace(/^-0(\.0+)?$/, (m) => m.slice(1));
  const isFi = LANG() === "fi";
  const localized = isFi ? s.replace(".", ",") : s;
  const effectiveSuffix = isFi && suffix === "%" ? "\u00A0%" : suffix;
  return `${localized}${effectiveSuffix}`;
};

const fmtUsd = (v) => {
  if (v === null || v === undefined || v === "") return "—";
  const n = Number(v);
  if (!Number.isFinite(n)) return "—";
  const isFi = LANG() === "fi";
  if (n === 0) return isFi ? "0\u00A0$" : "$0";
  const dec = Math.abs(n) < 0.001 ? 4 : Math.abs(n) < 0.1 ? 3 : 2;
  const numStr = fmt(n, dec);
  return isFi ? `${numStr}\u00A0$` : `$${numStr}`;
};

const fmtLatency = (ms) => {
  if (ms === null || ms === undefined || ms === "") return "—";
  const n = Number(ms);
  if (!Number.isFinite(n)) return "—";
  return n >= 1000 ? `${fmt(n / 1000, 1)} s` : `${fmt(n, 0)} ms`;
};

const getBenchCost = (m) => {
  if (m.is_free_tier) return 0;
  if (m.eval_cost_live_usd != null) {
    const live = Number(m.eval_cost_live_usd);
    return Number.isFinite(live) ? live : null;
  }
  if (m.cost_per_1m_finnish_words_usd != null) {
    const fallback = Number(m.cost_per_1m_finnish_words_usd);
    return Number.isFinite(fallback) ? fallback : null;
  }
  return null;
};

const pillarLabel = (pinfo, fallback) => {
  if (!pinfo) return fallback;
  return LANG() === "fi" ? pinfo.label_fi || pinfo.label : pinfo.label;
};

function renderNoDataError() {
  const el = document.getElementById("bar-leaderboard");
  if (el) {
    el.innerHTML = `<p style="padding:24px 10px;color:#6b7280;font-size:0.9rem;">${T("no_data_error")}</p>`;
  }
}

async function init() {
  let loadFailed = false;

  window.addEventListener("finbench:langchange", () => {
    if (loadFailed) {
      renderNoDataError();
      return;
    }
    if (!state.data) return;
    populatePillarSelect();
    updateChartTitle();
    renderAll();
  });

  try {
    const res = await fetch("data/leaderboard.json");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    state.data = await res.json();
  } catch {
    loadFailed = true;
    renderNoDataError();
    return;
  }

  const d = state.data;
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
  updateChartTitle();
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

const METRIC_ICONS = {
  overall: "🏆",
  language_translation: "🌐",
  native_finnish: "✍️",
  academic_knowledge: "📚",
  long_context: "📜",
  instruction_extraction: "🎯",
  math_science: "🔭",
};

function populatePillarSelect() {
  const sel = document.getElementById("pillar-select");
  if (!sel || !state.data) return;
  const current = state.metric;
  sel.innerHTML = "";
  const optAll = document.createElement("option");
  optAll.value = "overall";
  optAll.textContent = `${METRIC_ICONS.overall} ${T("metric_overall")}`;
  sel.appendChild(optAll);

  Object.entries(state.data.pillars || {}).forEach(([pid, pinfo]) => {
    const opt = document.createElement("option");
    opt.value = pid;
    const icon = METRIC_ICONS[pid] ? `${METRIC_ICONS[pid]} ` : "";
    opt.textContent = `${icon}${pillarLabel(pinfo, pid)}`;
    sel.appendChild(opt);
  });
  sel.value = current;
}

function updateChartTitle() {
  const titleEl = document.getElementById("chart-title");
  if (titleEl) {
    if (state.metric === "overall") {
      titleEl.textContent = T("lb_title");
    } else {
      const pinfo = state.data?.pillars?.[state.metric];
      titleEl.textContent = `${T("lb_title_pillar_prefix")}${pillarLabel(pinfo, state.metric)}`;
    }
  }
  const captionEl = document.getElementById("chart-caption");
  if (captionEl) {
    captionEl.textContent = state.metric === "overall" ? T("lb_caption") : T("lb_caption_pillar");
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
  const segBtns = document.querySelectorAll("#weight-filter .seg-btn");
  segBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      segBtns.forEach((b) => {
        const isActive = b === btn;
        b.classList.toggle("active", isActive);
        b.setAttribute("aria-pressed", String(isActive));
      });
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
  if (state.metric === "overall") {
    if (m.composite_score == null) return null;
    const n = Number(m.composite_score);
    return Number.isFinite(n) ? n : null;
  }
  const raw = m.pillars?.[state.metric];
  if (raw == null) return null;
  const n = Number(raw);
  return Number.isFinite(n) ? n : null;
}

function getCiBounds(m) {
  if (state.metric === "overall") {
    if (m.ci_95_low == null || m.ci_95_high == null) return null;
    const lo = Number(m.ci_95_low);
    const hi = Number(m.ci_95_high);
    return Number.isFinite(lo) && Number.isFinite(hi) ? [lo, hi] : null;
  }
  const pair = m.pillar_cis?.[state.metric];
  if (!Array.isArray(pair) || pair.length !== 2 || pair[0] == null || pair[1] == null) return null;
  const lo = Number(pair[0]);
  const hi = Number(pair[1]);
  return Number.isFinite(lo) && Number.isFinite(hi) ? [lo, hi] : null;
}

function getActiveParetoIds(filtered) {
  if (state.filter === "pareto") {
    return new Set(
      filtered
        .filter((m) => m.is_complete !== false && !m.is_free_tier && (getBenchCost(m) || 0) > 0)
        .map((m) => m.model_id)
    );
  }
  return computeSubsetParetoIds(filtered);
}

function renderAll() {
  renderBars();
  renderPareto();
}

function toggleRow(mid, restoreFocus = false) {
  if (state.expanded.has(mid)) state.expanded.delete(mid);
  else state.expanded.add(mid);
  renderBars();
  if (restoreFocus && mid != null) {
    const escaped =
      typeof CSS !== "undefined" && typeof CSS.escape === "function"
        ? CSS.escape(mid)
        : String(mid).replace(/["\\]/g, "\\$&");
    const row = document.querySelector(`.bar-row[data-mid="${escaped}"]`);
    row?.focus({ preventScroll: true });
  }
}

function renderBars() {
  const container = document.getElementById("bar-leaderboard");
  if (!container) return;
  const pillars = state.data?.pillars || {};
  const filtered = getFilteredModels();
  const subsetParetoIds = getActiveParetoIds(filtered);

  // Always sort complete runs ahead of partial/incomplete runs, and numeric scores ahead of missing (null) scores
  const rows = [...filtered].sort((a, b) => {
    const compDiff = (b.is_complete !== false ? 1 : 0) - (a.is_complete !== false ? 1 : 0);
    if (compDiff !== 0) return compDiff;
    const sa = getScore(a);
    const sb = getScore(b);
    if (sa === null && sb === null) return 0;
    if (sa === null) return 1;
    if (sb === null) return -1;
    return sb - sa;
  });

  if (!rows.length) {
    container.innerHTML = `<p style="padding:24px 10px;color:#6b7280;font-size:0.9rem;">${escHtml(T("no_models_filter"))}</p>`;
    return;
  }

  const ciLbl = LANG() === "fi" ? "95\u00A0%:n CI" : "95% CI";

  container.innerHTML = rows
    .map((m, idx) => {
      const score = getScore(m);
      const barWidth = score === null ? 0 : Math.min(100, Math.max(0, score));
      const ci = getCiBounds(m);
      const halfCi = ci ? (ci[1] - ci[0]) / 2 : null;
      const ciHtml = ci
        ? `<div class="ci-whisker" style="left:${Math.max(0, ci[0])}%;width:${Math.max(0.4, Math.min(100, ci[1]) - Math.max(0, ci[0]))}%"></div>`
        : "";
      const scoreTitle = ci
        ? ` title="${escHtml(`${ciLbl}: [${fmt(ci[0], 1)}–${fmt(ci[1], 1)}]`)}"`
        : "";
      const star =
        state.metric === "overall" && subsetParetoIds.has(m.model_id)
          ? `<span class="pareto-mark" title="${escHtml(T("legend_pareto"))}">★</span>`
          : "";
      const weightText = m.weights === "open" ? T("badge_open") : T("badge_closed");
      const weightCls = m.weights === "open" ? "open" : "closed";
      const isOpen = state.expanded.has(m.model_id);
      const benchCost = getBenchCost(m);
      const costStr = fmtUsd(benchCost);
      const tokStr = fmt(m.tokens_per_finnish_word, 2);

      // Incomplete badge on main row (Rank Spread lives inside the expanded drawer to keep rows clean)
      const partialBadge =
        m.is_complete === false
          ? `<span class="partial-badge" title="${escHtml(T("badge_partial_title"))}">${escHtml(T("badge_partial"))}</span>`
          : "";
      const reasLbl = m.reasoning_label || "Default";
      const reasTag = `<span class="reason-tag" title="${escHtml(T("reasoning_tooltip"))}">(${escHtml(reasLbl)})</span>`;

      let drawerHtml = "";
      if (isOpen) {
        const pillarCards = Object.entries(pillars)
          .map(([pid, pinfo]) => {
            const rawPv = m.pillars?.[pid];
            const pv = rawPv != null && Number.isFinite(Number(rawPv)) ? Number(rawPv) : null;
            const pci = m.pillar_cis?.[pid];
            const validPci =
              Array.isArray(pci) &&
              pci.length === 2 &&
              pci[0] != null &&
              pci[1] != null &&
              Number.isFinite(Number(pci[0])) &&
              Number.isFinite(Number(pci[1]));
            const lbl = pillarLabel(pinfo, pid);
            const tip =
              pv !== null && validPci
                ? `${lbl}: ${fmt(pv, 1)} ± ${fmt((Number(pci[1]) - Number(pci[0])) / 2, 1)} (${ciLbl}: ${fmt(pci[0], 1)}–${fmt(pci[1], 1)})`
                : `${lbl}: ${fmt(pv, 1)}`;
            const pvWidth = pv === null ? 0 : Math.min(100, Math.max(0, pv));
            return `
              <div class="drawer-item" title="${escHtml(tip)}">
                <div class="drawer-top">
                  <span>${escHtml(lbl)}</span>
                  <strong>${escHtml(fmt(pv, 1))}</strong>
                </div>
                <div class="drawer-track"><div class="drawer-fill ${weightCls}" style="width:${pvWidth}%"></div></div>
              </div>`;
          })
          .join("");

        const kpiCell = (label, value, sub = "") => `
          <div class="kpi-cell">
            <span class="kpi-label">${escHtml(label)}</span>
            <span class="kpi-val">${escHtml(value)}${sub ? ` <span class="kpi-sub">${escHtml(sub)}</span>` : ""}</span>
          </div>`;

        const ttftVal = m.ttft_ms != null ? fmtLatency(m.ttft_ms) : "—";
        const ttftNum = Number(m.ttft_ms);
        const ttfatNum = Number(m.ttfat_ms);
        const ttfatSub =
          m.ttfat_ms != null &&
          Number.isFinite(ttfatNum) &&
          (m.ttft_ms == null || !Number.isFinite(ttftNum) || ttfatNum >= ttftNum + 150)
            ? `(${T("drawer_ans_prefix")} ${fmtLatency(ttfatNum)})`
            : "";
        const decodeNum = m.decode_tokens_per_sec ?? m.median_tokens_per_sec;
        const decodeVal = decodeNum != null && Number.isFinite(Number(decodeNum)) ? `${fmt(decodeNum, 0)} tok/s` : "—";
        const visVal =
          m.finnish_words_per_sec != null && Number.isFinite(Number(m.finnish_words_per_sec))
            ? `${fmt(m.finnish_words_per_sec, 1)} ${T("drawer_speed_unit")}`
            : "—";
        const consVal =
          m.prompt_fleiss_kappa != null && Number.isFinite(Number(m.prompt_fleiss_kappa))
            ? `κ ${fmt(m.prompt_fleiss_kappa, 2)}`
            : fmt(m.prompt_robustness, 1, "%");
        const consSub =
          m.prompt_fleiss_kappa != null &&
          Number.isFinite(Number(m.prompt_fleiss_kappa)) &&
          m.prompt_robustness != null &&
          Number.isFinite(Number(m.prompt_robustness))
            ? `(${fmt(m.prompt_robustness, 1, "%")})`
            : "";

        const kpisHtml = [
          kpiCell(T("drawer_ttft"), ttftVal, ttfatSub),
          kpiCell(T("drawer_decode"), decodeVal),
          kpiCell(T("drawer_speed"), visVal),
          kpiCell(T("drawer_robustness"), consVal, consSub),
          kpiCell(T("drawer_purity"), fmt(m.language_purity, 1, "%")),
          kpiCell(T("drawer_compliance"), fmt(m.format_compliance, 1, "%")),
        ].join("");

        const footParts = [`<code>${escHtml(m.model_id)}</code>`];
        if (m.is_complete !== false && state.metric === "overall" && state.filter === "all") {
          const rb = m.rank_best ?? (Array.isArray(m.rank_spread) ? m.rank_spread[0] : m.rank_tier);
          const rw = m.rank_worst ?? (Array.isArray(m.rank_spread) ? m.rank_spread[1] : null);
          if (rb != null) {
            const spreadText = rw != null && Number(rw) !== Number(rb) ? `#${rb}–${rw}` : `#${rb}`;
            const tCls = Number(rb) === 1 ? "tier-pill tier-1" : "tier-pill";
            footParts.push(
              `<span title="${escHtml(T("tier_tooltip"))}">${escHtml(T("drawer_rank_spread"))}: <span class="${tCls}">${escHtml(spreadText)}</span></span>`
            );
          }
        }
        const reasShare =
          m.reasoning_token_share != null && Number.isFinite(Number(m.reasoning_token_share)) && Number(m.reasoning_token_share) >= 0.5
            ? ` (${fmt(m.reasoning_token_share, 0, "%")} ${T("drawer_thinking_unit")})`
            : "";
        footParts.push(`<span>${escHtml(T("drawer_reasoning"))}: ${escHtml(reasLbl)}${escHtml(reasShare)}</span>`);
        footParts.push(`<span>${escHtml(T("drawer_tok"))}: ${escHtml(tokStr)}</span>`);
        if (m.oneruler_8k_score != null && m.oneruler_16k_score != null) {
          footParts.push(
            `<span>${escHtml(T("drawer_longctx"))}: ${escHtml(fmt(m.oneruler_8k_score, 1))} → ${escHtml(fmt(m.oneruler_16k_score, 1))}</span>`
          );
        }
        if (m.ner_zero_hallucination_rate != null) {
          footParts.push(`<span>${escHtml(T("drawer_ner_zero"))}: ${escHtml(fmt(m.ner_zero_hallucination_rate, 0, "%"))}</span>`);
        }
        if (m.wmt_mqm_score != null) footParts.push(`<span>WMT MQM: ${escHtml(fmt(m.wmt_mqm_score, 1))}</span>`);
        if (m.wmt_chrf_pp != null) footParts.push(`<span>WMT chrF++: ${escHtml(fmt(m.wmt_chrf_pp, 1))}</span>`);
        if (m.reasoning_finnish_pct != null) {
          footParts.push(`<span>${escHtml(T("drawer_cot_fi"))}: ${escHtml(fmt(m.reasoning_finnish_pct, 0, "%"))}</span>`);
        }
        if (m.cjk_leak_rate != null && Number.isFinite(Number(m.cjk_leak_rate)) && Number(m.cjk_leak_rate) > 0) {
          footParts.push(`<span>${escHtml(T("drawer_cjk_leak"))}: ${escHtml(fmt(m.cjk_leak_rate, 1, "%"))}</span>`);
        }
        const pVs1Raw = m.paired_p_vs_rank1;
        if (
          state.metric === "overall" &&
          state.filter === "all" &&
          pVs1Raw != null &&
          Number.isFinite(Number(pVs1Raw)) &&
          Number(m.rank) > 1
        ) {
          const pNum = Number(pVs1Raw);
          const pExpr = pNum < 0.001 ? `p < ${fmt(0.001, 3)}` : `p = ${fmt(pNum, 3)}`;
          let fdrSuffix = "";
          if (m.fdr_q_vs_rank1 != null && Number.isFinite(Number(m.fdr_q_vs_rank1))) {
            const qNum = Number(m.fdr_q_vs_rank1);
            fdrSuffix = qNum < 0.001 ? ` (q < ${fmt(0.001, 3)})` : ` (q = ${fmt(qNum, 3)})`;
          }
          footParts.push(`<span>${escHtml(T("vs_rank1"))} ${escHtml(pExpr)}${escHtml(fdrSuffix)}</span>`);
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
              <span class="model-title"><span class="model-name" title="${escHtml(m.display_name || "")}">${escHtml(m.display_name || "")}</span>${reasTag}${star}</span>
              <span class="model-meta-sub">
                <span class="weight-badge ${weightCls}">${escHtml(weightText)}</span>
                ${partialBadge}
                <span>${escHtml(m.family)}</span>
              </span>
            </div>
            <div class="bar-track">
              <div class="bar-fill ${weightCls}" style="width:${barWidth}%"></div>
              ${ciHtml}
            </div>
            <div class="score-cell"${scoreTitle}>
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
    row.addEventListener("click", () => toggleRow(row.dataset.mid, false));
    row.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        toggleRow(row.dataset.mid, true);
      }
    });
  });
}

function computeSubsetParetoIds(models) {
  const completePaid = models.filter(
    (m) =>
      m.is_complete !== false &&
      !m.is_free_tier &&
      (getBenchCost(m) || 0) > 0 &&
      m.composite_score != null &&
      Number.isFinite(Number(m.composite_score))
  );
  const paretoIds = new Set();
  for (const m of completePaid) {
    const cm = getBenchCost(m);
    const sm = Number(m.composite_score);
    let dominated = false;
    for (const o of completePaid) {
      if (o.model_id === m.model_id) continue;
      const co = getBenchCost(o);
      const so = Number(o.composite_score);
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

function fmtLogTick(x) {
  let s;
  if (x >= 1) {
    s = Number.isInteger(x) ? String(x) : Number(x).toFixed(2).replace(/\.?0+$/, "");
  } else {
    const dec = Math.min(6, Math.max(1, Math.ceil(-Math.log10(x)) + 1));
    s = Number(x).toFixed(dec).replace(/\.?0+$/, "");
  }
  return LANG() === "fi" ? s.replace(".", ",") : s;
}

function renderPareto() {
  const el = document.getElementById("pareto-chart");
  if (!el) return;
  const filtered = getFilteredModels();
  const models = filtered.filter(
    (m) =>
      m.is_complete !== false &&
      !m.is_free_tier &&
      (getBenchCost(m) || 0) > 0 &&
      m.composite_score != null &&
      Number.isFinite(Number(m.composite_score))
  );
  const freeModels = filtered.filter((m) => m.is_free_tier || getBenchCost(m) === 0);
  if (!models.length) {
    el.innerHTML = `<p class="caption">${escHtml(T("pareto_empty"))}</p>`;
    return;
  }

  // Recompute Pareto frontier dynamically over the currently visible subset (synced with Leaderboard ★)
  const subsetParetoIds = getActiveParetoIds(filtered);

  const isCompact = (el.clientWidth || window.innerWidth) < 560;
  const W = isCompact ? 420 : 900;
  const H = isCompact ? 315 : 375;
  const pad = isCompact
    ? { t: 20, r: 24, b: 46, l: 42 }
    : { t: 24, r: 44, b: 52, l: 58 };

  const costs = models.map((m) => getBenchCost(m));
  const scores = models.map((m) => Number(m.composite_score ?? 0));
  const minC = Math.max(1e-4, Math.min(...costs) * 0.72);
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
    .map(
      (m, i) =>
        `${i === 0 ? "M" : "L"} ${sx(getBenchCost(m)).toFixed(1)} ${sy(Number(m.composite_score ?? 0)).toFixed(1)}`
    )
    .join(" ");

  const xTicks = generateLogTicks(minLogX, maxLogX, isCompact);
  const yStep = maxY - minY > 30 ? 10 : 5;
  const yTicks = [];
  for (let y = minY; y <= maxY; y += yStep) yTicks.push(y);

  const tickSize = isCompact ? 10 : 11;
  const axisSize = isCompact ? 10.5 : 12;
  const labelSize = isCompact ? 9.5 : 11;

  let svg = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${escHtml(T("aria_pareto_chart"))}">`;

  yTicks.forEach((y) => {
    const yy = sy(y);
    svg += `<line x1="${pad.l}" y1="${yy.toFixed(1)}" x2="${W - pad.r}" y2="${yy.toFixed(1)}" stroke="#f3f4f6" />`;
    svg += `<text x="${pad.l - 8}" y="${(yy + 3.5).toFixed(1)}" text-anchor="end" font-size="${tickSize}" fill="#6b7280">${y}</text>`;
  });
  xTicks.forEach((x) => {
    const xx = sx(x);
    const xLabel = fmtLogTick(x);
    const tickText = LANG() === "fi" ? `${xLabel}\u00A0$` : `$${xLabel}`;
    svg += `<line x1="${xx.toFixed(1)}" y1="${pad.t}" x2="${xx.toFixed(1)}" y2="${H - pad.b}" stroke="#f3f4f6" />`;
    svg += `<text x="${xx.toFixed(1)}" y="${H - pad.b + 17}" text-anchor="middle" font-size="${tickSize}" fill="#6b7280">${escHtml(tickText)}</text>`;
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
  const charW = isCompact ? 5.6 : 6.5;

  ordered.forEach((m) => {
    const costVal = getBenchCost(m);
    const scoreVal = Number(m.composite_score ?? 0);
    const cx = sx(costVal);
    const cy = sy(scoreVal);
    const isPar = subsetParetoIds.has(m.model_id);
    const fill = m.weights === "open" ? "#059669" : "#7e22ce";
    const stroke = isPar ? "#d97706" : "#ffffff";
    const sw = isPar ? 2.3 : 1.5;
    const r = isPar ? (isCompact ? 5.8 : 6.5) : (isCompact ? 4.8 : 5.2);
    const rawName = m.display_name || "";
    const weightText = m.weights === "open" ? T("badge_open") : T("badge_closed");
    const ptAria = `${rawName} (${weightText}): ${T("tooltip_score")} ${fmt(scoreVal, 1)}, ${T("tooltip_cost")} ${fmtUsd(costVal)}${isPar ? `, ${T("legend_pareto")}` : ""}`;

    svg += `<g class="pt" data-mid="${escHtml(m.model_id)}" tabindex="0" role="button" aria-label="${escHtml(ptAria)}" style="cursor:pointer">`;
    svg += `<circle class="pt-hit" cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="14" fill="transparent" />`;
    svg += `<circle class="pt-dot" cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${r}" fill="${fill}" stroke="${stroke}" stroke-width="${sw}" />`;
    svg += `</g>`;

    if (isPar) {
      const shortName = isCompact && rawName.length > 16 ? rawName.slice(0, 15) + "…" : rawName;
      const estWidth = shortName.length * charW;
      const nearRight = cx + 9 + estWidth > W - pad.r;
      let lx = nearRight ? cx - 9 : cx + 9;
      const anchor = nearRight ? "end" : "start";
      let x0 = nearRight ? lx - estWidth : lx;
      let x1 = nearRight ? lx : lx + estWidth;
      if (nearRight && x0 < pad.l + 2) {
        const shift = pad.l + 2 - x0;
        lx += shift;
        x0 += shift;
        x1 += shift;
      }

      const minGapY = isCompact ? 13 : 15;
      const topBound = pad.t + 11;
      const botBound = H - pad.b - 6;
      let ly = Math.max(topBound, Math.min(botBound, cy - 7));

      // Iterative bounding-box collision avoidance clamped strictly within plot box
      for (let pass = 0; pass < 6; pass++) {
        let moved = false;
        for (const prev of placedLabels) {
          const horizOverlap = x0 < prev.x1 + 4 && x1 > prev.x0 - 4;
          if (horizOverlap && Math.abs(prev.y - ly) < minGapY) {
            if (ly <= prev.y && prev.y - minGapY >= topBound) {
              ly = prev.y - minGapY;
            } else if (prev.y + minGapY <= botBound) {
              ly = prev.y + minGapY;
            } else if (prev.y - minGapY >= topBound) {
              ly = prev.y - minGapY;
            }
            moved = true;
          }
        }
        ly = Math.max(topBound, Math.min(botBound, ly));
        if (!moved) break;
      }
      placedLabels.push({ x0, x1, y: ly });
      svg += `<text x="${lx.toFixed(1)}" y="${ly.toFixed(1)}" text-anchor="${anchor}" font-size="${labelSize}" font-weight="600" fill="#111827" pointer-events="none">${escHtml(shortName)}</text>`;
    }
  });

  svg += `</svg>`;
  if (freeModels.length > 0) {
    const names = freeModels.map((m) => escHtml(m.display_name || "")).join(", ");
    svg += `<p class="caption" style="margin:8px 0 0;font-size:0.78rem;">${escHtml(T("pareto_free_note")).replace("{models}", () => names)}</p>`;
  }
  el.innerHTML = svg;

  const tip = document.getElementById("tooltip");
  if (!tip) return;
  const showTipAt = (clientX, clientY, m) => {
    const weightText = m.weights === "open" ? T("badge_open") : T("badge_closed");
    const costVal = getBenchCost(m);
    const isPar = subsetParetoIds.has(m.model_id);
    const hasCi =
      m.ci_95_low != null &&
      m.ci_95_high != null &&
      Number.isFinite(Number(m.ci_95_low)) &&
      Number.isFinite(Number(m.ci_95_high));
    const ciPart = hasCi
      ? ` (${escHtml(fmt(m.ci_95_low, 1))}–${escHtml(fmt(m.ci_95_high, 1))})`
      : "";
    const reasLine = `${escHtml(T("drawer_reasoning"))}: ${escHtml(m.reasoning_label || "Default")}`;
    const speedLine =
      m.finnish_words_per_sec != null && Number.isFinite(Number(m.finnish_words_per_sec))
        ? `<br/>${escHtml(T("drawer_speed"))}: ${escHtml(fmt(m.finnish_words_per_sec, 1))} ${escHtml(T("drawer_speed_unit"))}`
        : "";
    tip.innerHTML =
      `<strong>${escHtml(m.display_name || "")}</strong> (${escHtml(weightText)})<br/>` +
      `${escHtml(T("tooltip_score"))}: <strong>${escHtml(fmt(m.composite_score, 1))}</strong>${ciPart}<br/>` +
      `${escHtml(T("tooltip_cost"))}: <strong>${escHtml(fmtUsd(costVal))}</strong><br/>` +
      `${escHtml(T("tooltip_tok"))}: ${escHtml(fmt(m.tokens_per_finnish_word, 2))} ${escHtml(T("tooltip_tok_unit"))}<br/>` +
      reasLine +
      speedLine +
      (isPar ? `<br/>${escHtml(T("tooltip_pareto"))}` : "");
    tip.classList.remove("hidden");
    const rect = tip.getBoundingClientRect();
    const tx = Math.min(window.innerWidth - rect.width - 12, Math.max(12, clientX + 12));
    const ty = Math.min(window.innerHeight - rect.height - 12, Math.max(12, clientY - 14));
    tip.style.left = `${tx}px`;
    tip.style.top = `${ty}px`;
  };

  el.querySelectorAll(".pt").forEach((pt) => {
    const m = models.find((x) => x.model_id === pt.dataset.mid);
    if (!m) return;
    pt.addEventListener("mouseenter", (e) => showTipAt(e.clientX, e.clientY, m));
    pt.addEventListener("mousemove", (e) => showTipAt(e.clientX, e.clientY, m));
    pt.addEventListener("click", (e) => {
      e.stopPropagation();
      showTipAt(e.clientX, e.clientY, m);
    });
    pt.addEventListener("mouseleave", () => tip.classList.add("hidden"));
    pt.addEventListener("focus", () => {
      const rect = pt.getBoundingClientRect();
      showTipAt(rect.left + rect.width / 2, rect.top + rect.height / 2, m);
    });
    pt.addEventListener("blur", () => tip.classList.add("hidden"));
    pt.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        const rect = pt.getBoundingClientRect();
        showTipAt(rect.left + rect.width / 2, rect.top + rect.height / 2, m);
      } else if (e.key === "Escape") {
        tip.classList.add("hidden");
      }
    });
  });
}

init();
