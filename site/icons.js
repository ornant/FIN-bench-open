/* Automatic provider/model logo resolver from OpenRouter model_id.
 * OpenRouter's /api/v1/models JSON does not expose logo URLs, so we resolve crisp local SVGs
 * directly from the OpenRouter slug (e.g. "google/gemma-*", "anthropic/*", "deepseek/*")
 * with an automatic clean monogram fallback for any unseen provider.
 */

const PROVIDER_ICONS = {
  deepseek: {
    bg: "#eef4ff",
    color: "#2563eb",
    svg: `<svg viewBox="0 0 24 24" fill="none"><path d="M4.5 13.5c1.5-4.2 5.4-7 9.8-6.5 2.7.3 4.8 1.9 5.7 4.2-1.8-.8-3.6-.5-5.1.5 1.1 1.4 1.3 3.4.3 5-2.6 1.2-6.2 1.1-8.7-.6-.9-.6-1.6-1.5-2-2.6z" fill="#2563eb"/><circle cx="15.2" cy="10.8" r="1.1" fill="#fff"/></svg>`,
  },
  qwen: {
    bg: "#f3f0ff",
    color: "#6366f1",
    svg: `<svg viewBox="0 0 24 24" fill="none"><path d="M12 3.2L19.6 7.6v8.8L12 20.8 4.4 16.4V7.6L12 3.2z" stroke="#6366f1" stroke-width="2" fill="#6366f1" fill-opacity="0.14"/><path d="M12 7.2l4.2 2.4v4.8L12 16.8l-4.2-2.4V9.6L12 7.2z" fill="#6366f1"/><path d="M14.5 14.5L18.5 18.5" stroke="#4f46e5" stroke-width="2.1" stroke-linecap="round"/></svg>`,
  },
  gemma: {
    bg: "#eef6ff",
    color: "#2563eb",
    svg: `<svg viewBox="0 0 24 24" fill="none"><path d="M12 3l6.8 6.8L12 21 5.2 9.8 12 3z" fill="url(#gemma-g)"/><defs><linearGradient id="gemma-g" x1="5" y1="3" x2="19" y2="21" gradientUnits="userSpaceOnUse"><stop stop-color="#3b82f6"/><stop offset="1" stop-color="#06b6d4"/></linearGradient></defs></svg>`,
  },
  gemini: {
    bg: "#eef4ff",
    color: "#2563eb",
    svg: `<svg viewBox="0 0 24 24" fill="none"><path d="M12 2.5C12.9 7.8 16.2 11.1 21.5 12c-5.3.9-8.6 4.2-9.5 9.5-.9-5.3-4.2-8.6-9.5-9.5 5.3-.9 8.6-4.2 9.5-9.5z" fill="url(#gemini-g)"/><defs><linearGradient id="gemini-g" x1="3" y1="3" x2="21" y2="21" gradientUnits="userSpaceOnUse"><stop stop-color="#2563eb"/><stop offset="0.55" stop-color="#7c3aed"/><stop offset="1" stop-color="#db2777"/></linearGradient></defs></svg>`,
  },
  anthropic: {
    bg: "#fdf4ee",
    color: "#c2633a",
    svg: `<svg viewBox="0 0 24 24" fill="none"><path d="M12 3.2v17.6M4.4 7.6l15.2 8.8M19.6 7.6L4.4 16.4" stroke="#c2633a" stroke-width="2.2" stroke-linecap="round"/><circle cx="12" cy="12" r="2.1" fill="#c2633a"/></svg>`,
  },
  openai: {
    bg: "#f3f4f6",
    color: "#111827",
    svg: `<svg viewBox="0 0 24 24" fill="none"><path d="M12 3.5a4.3 4.3 0 0 1 3.9 2.5 4.3 4.3 0 0 1 3.7 6.3 4.3 4.3 0 0 1-1.7 5.8 4.3 4.3 0 0 1-5.9 2.4 4.3 4.3 0 0 1-5.9-2.4 4.3 4.3 0 0 1-1.7-5.8 4.3 4.3 0 0 1 3.7-6.3A4.3 4.3 0 0 1 12 3.5z" stroke="#111827" stroke-width="1.8"/><circle cx="12" cy="12" r="2.6" stroke="#111827" stroke-width="1.7"/></svg>`,
  },
  mistral: {
    bg: "#fff7ed",
    color: "#ea580c",
    svg: `<svg viewBox="0 0 24 24" fill="none"><rect x="4" y="5" width="3.5" height="3.5" fill="#f59e0b"/><rect x="16.5" y="5" width="3.5" height="3.5" fill="#f59e0b"/><rect x="4" y="9" width="7" height="3.5" fill="#f97316"/><rect x="13" y="9" width="7" height="3.5" fill="#f97316"/><rect x="4" y="13" width="3.5" height="3.5" fill="#ea580c"/><rect x="10.25" y="13" width="3.5" height="3.5" fill="#ea580c"/><rect x="16.5" y="13" width="3.5" height="3.5" fill="#ea580c"/><rect x="4" y="17" width="3.5" height="3.5" fill="#dc2626"/><rect x="16.5" y="17" width="3.5" height="3.5" fill="#dc2626"/></svg>`,
  },
  meta: {
    bg: "#eff6ff",
    color: "#0284c7",
    svg: `<svg viewBox="0 0 24 24" fill="none"><path d="M4.2 14.8c0-3.2 1.8-6.3 4-6.3 1.7 0 2.9 1.6 3.8 3.2.9-1.6 2.1-3.2 3.8-3.2 2.2 0 4 3.1 4 6.3 0 1.8-1 2.9-2.4 2.9-1.6 0-2.8-1.5-5.4-5.2-2.6 3.7-3.8 5.2-5.4 5.2-1.4 0-2.4-1.1-2.4-2.9z" stroke="#0284c7" stroke-width="2.1" stroke-linejoin="round"/></svg>`,
  },
  zai: {
    bg: "#eef2ff",
    color: "#4338ca",
    svg: `<svg viewBox="0 0 24 24" fill="none"><path d="M6 6.5h12L6 17.5h12" stroke="#4338ca" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/></svg>`,
  },
  minimax: {
    bg: "#fdf2f8",
    color: "#db2777",
    svg: `<svg viewBox="0 0 24 24" fill="none"><path d="M4.5 16.5V8.5l4.2 4.8L12 9.2l3.3 4.1 4.2-4.8v8" stroke="url(#mm-g)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/><defs><linearGradient id="mm-g" x1="4" y1="8" x2="20" y2="17" gradientUnits="userSpaceOnUse"><stop stop-color="#f97316"/><stop offset="1" stop-color="#db2777"/></linearGradient></defs></svg>`,
  },
  nvidia: {
    bg: "#f0fdf4",
    color: "#16a34a",
    svg: `<svg viewBox="0 0 24 24" fill="none"><path d="M3.5 12c2.2-3.5 5.4-5.2 8.5-5.2 3.4 0 6.5 1.9 8.5 5.2-2 3.3-5.1 5.2-8.5 5.2-3.1 0-6.3-1.7-8.5-5.2z" stroke="#16a34a" stroke-width="2"/><circle cx="12" cy="12" r="2.6" fill="#16a34a"/></svg>`,
  },
  xai: {
    bg: "#f3f4f6",
    color: "#111827",
    svg: `<svg viewBox="0 0 24 24" fill="none"><path d="M5.5 5.5l13 13M18.5 5.5l-13 13" stroke="#111827" stroke-width="2.3" stroke-linecap="round"/></svg>`,
  },
  moonshot: {
    bg: "#f5f3ff",
    color: "#7c3aed",
    svg: `<svg viewBox="0 0 24 24" fill="none"><path d="M15.8 4.8A7.5 7.5 0 1 0 19.2 16a6.2 6.2 0 0 1-3.4-11.2z" fill="#7c3aed"/></svg>`,
  },
  cohere: {
    bg: "#ecfdf5",
    color: "#0d9488",
    svg: `<svg viewBox="0 0 24 24" fill="none"><circle cx="9" cy="10" r="3.5" fill="#0d9488"/><circle cx="15.8" cy="10.5" r="2.7" fill="#14b8a6"/><rect x="6" y="15" width="12" height="3.2" rx="1.6" fill="#0f766e"/></svg>`,
  },
};

function resolveProviderKey(modelId, family) {
  const id = String(modelId || "").toLowerCase();
  if (id.startsWith("google/gemma")) return "gemma";
  if (id.startsWith("google/")) return "gemini";
  if (id.startsWith("deepseek/")) return "deepseek";
  if (id.startsWith("qwen/")) return "qwen";
  if (id.startsWith("anthropic/")) return "anthropic";
  if (id.startsWith("openai/")) return "openai";
  if (id.startsWith("mistralai/")) return "mistral";
  if (id.startsWith("meta-llama/") || id.startsWith("meta/")) return "meta";
  if (id.startsWith("z-ai/") || id.startsWith("thudm/")) return "zai";
  if (id.startsWith("minimax/")) return "minimax";
  if (id.startsWith("nvidia/")) return "nvidia";
  if (id.startsWith("x-ai/")) return "xai";
  if (id.startsWith("moonshotai/")) return "moonshot";
  if (id.startsWith("cohere/")) return "cohere";
  const fam = String(family || "").toLowerCase();
  if (PROVIDER_ICONS[fam]) return fam;
  return null;
}

let _iconUid = 0;

window.renderModelIcon = function renderModelIcon(modelId, family) {
  const key = resolveProviderKey(modelId, family);
  if (key && PROVIDER_ICONS[key]) {
    const icon = PROVIDER_ICONS[key];
    const uid = ++_iconUid;
    const svg = icon.svg
      .replace(/id="([a-z0-9-]+)"/gi, `id="$1-${uid}"`)
      .replace(/url\(#([a-z0-9-]+)\)/gi, `url(#$1-${uid})`);
    return `<span class="model-icon" style="background:${icon.bg}" aria-hidden="true">${svg}</span>`;
  }
  const initial = (String(family || modelId || "?").trim()[0] || "?").toUpperCase();
  return `<span class="model-icon model-icon-fallback" aria-hidden="true">${initial}</span>`;
};
