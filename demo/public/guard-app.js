const API = { guard: "api/guard.php", health: "api/health.php" };

const SAMPLES = [
  {
    title: "Russian spam",
    lang: "ru",
    text: "Выиграйте 100000 рублей! Перейдите по ссылке http://bit.ly/prize и получите приз сегодня.",
  },
  {
    title: "Russian ham",
    lang: "ru",
    text: "Привет, встречаемся в 7 вечера у метро. Не забудь зонт.",
  },
  {
    title: "Chinese spam",
    lang: "zh",
    text: "恭喜您中奖100万元，请点击链接领取奖金。",
  },
  {
    title: "Chinese ham",
    lang: "zh",
    text: "晚上七点在地铁站见面，记得带伞。",
  },
  {
    title: "Arabic spam",
    lang: "ar",
    text: "تهانينا لقد فزت بجائزة كبيرة، اتصل الآن لاستلام الجائزة.",
  },
  {
    title: "Arabic ham",
    lang: "ar",
    text: "مرحبا، نلتقي الساعة السابعة في محطة المترو.",
  },
  {
    title: "Spanish spam",
    lang: "es",
    text: "¡Felicidades! Has ganado 1000 euros. Llama ahora para reclamar el premio.",
  },
  {
    title: "Spanish ham",
    lang: "es",
    text: "Hola, nos vemos a las 7 en el metro. Lleva paraguas.",
  },
  {
    title: "Order update (hard negative)",
    lang: "en",
    text: "Order #A-1042 has shipped. Estimated delivery: Tuesday. Track your parcel at https://carrier.example/track/A-1042.",
  },
  {
    title: "English phishing",
    lang: "en",
    text: "URGENT: your account is locked. Verify your password at http://secure-login.example/verify within 10 minutes.",
  },
];

const LANGUAGES = [
  "auto", "en", "ru", "ar", "de", "it", "fr", "pt", "es", "zh", "hi",
  "ja", "ko", "id", "uk", "sv", "no", "bn", "ur", "mr", "jv", "pa", "tr",
];

const $ = (selector) => document.querySelector(selector);
const els = {
  state: $("#state"),
  lang: $("#lang"),
  run: $("#run"),
  status: $("#status"),
  result: $("#result"),
  output: $("#output"),
  stateBadge: $("#model-state"),
  samples: $("#samples"),
};

let ready = false;
let busy = false;

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function pct(value) {
  const number = Number(value);
  return Number.isFinite(number) ? `${(number * 100).toFixed(1)}%` : "-";
}

function buildSamples() {
  const fragment = document.createDocumentFragment();
  for (const sample of SAMPLES) {
    const button = el("button", "sample");
    button.type = "button";
    button.append(
      el("span", "sample-tag", sample.lang),
      el("strong", "sample-title", sample.title),
      el("span", "sample-copy", sample.text),
    );
    button.addEventListener("click", () => {
      els.state.value = sample.text;
      els.lang.value = sample.lang;
      run();
    });
    fragment.append(button);
  }
  els.samples.replaceChildren(fragment);
}

function render(data) {
  const fragment = document.createDocumentFragment();
  const verdict = el("div", "verdict");
  verdict.append(
    el("span", "verdict-kicker", "guard · noul"),
    el("strong", "verdict-value", data.decision.toUpperCase()),
    el("span", "verdict-note", `${pct(data.p)} spam probability`),
  );
  fragment.append(verdict);

  const meter = el("div", "meter");
  const fill = el("div", "meter-fill");
  fill.style.width = `${Math.max(0, Math.min(100, Number(data.p) * 100))}%`;
  meter.append(fill);
  const marker = el("span", "meter-threshold");
  marker.style.left = `${Math.max(0, Math.min(100, Number(data.threshold) * 100))}%`;
  marker.title = `threshold ${Number(data.threshold).toFixed(4)}`;
  meter.append(marker);
  fragment.append(meter);

  const facts = el("div", "facts");
  for (const [label, value] of [
    ["p", Number(data.p).toFixed(4)],
    ["p_raw", Number(data.p_raw).toFixed(4)],
    ["threshold", Number(data.threshold).toFixed(4)],
    ["temperature", Number(data.temperature).toFixed(3)],
    ["lang / source", `${data.lang} / ${data.source}`],
    ["chars", String(data.chars)],
    ["windows", String(data.windows)],
  ]) {
    const item = el("div", "fact");
    item.append(el("span", "fact-label", label), el("strong", "fact-value", value));
    facts.append(item);
  }
  fragment.append(facts);
  els.result.replaceChildren(fragment);
  els.output.textContent = JSON.stringify(data, null, 2);
}

function renderError(error) {
  const box = el("div", "error");
  box.append(el("strong", "", "Guard did not answer."));
  box.append(el("p", "", String(error?.message || error)));
  box.append(
    el("p", "micro", "Start the PHP demo; api/guard.php must be reachable and the Guard bundle in models/."),
  );
  els.result.replaceChildren(box);
}

async function requestJson(url, options = {}, timeoutMs = 30000) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const response = await fetch(url, { cache: "no-store", ...options, signal: controller.signal });
    let payload = null;
    try {
      payload = await response.json();
    } catch {
      payload = null;
    }
    if (!response.ok || payload?.error) {
      throw new Error(payload?.error || `${url}: HTTP ${response.status}`);
    }
    return payload;
  } catch (error) {
    if (error?.name === "AbortError") throw new Error("The PHP backend did not answer in time.");
    throw error;
  } finally {
    clearTimeout(timer);
  }
}

async function run() {
  if (!ready || busy) return;
  const text = els.state.value;
  if (!text.trim()) return;
  busy = true;
  els.run.disabled = true;
  els.status.textContent = "Scoring on the server…";
  try {
    const started = performance.now();
    const data = await requestJson(API.guard, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, lang: els.lang.value }),
    });
    render(data);
    const roundtrip = performance.now() - started;
    els.status.textContent = `Scored ${data.chars} chars in ${Math.max(1, Math.round(data.ms))} ms · ${Math.max(
      1,
      Math.round(roundtrip),
    )} ms round trip`;
  } catch (error) {
    renderError(error);
    els.status.textContent = "Scoring failed";
  } finally {
    busy = false;
    els.run.disabled = !ready;
  }
}

async function boot() {
  els.run.disabled = true;
  els.stateBadge.textContent = "PHP runtime · checking";
  try {
    const health = await requestJson(API.health, {}, 10000);
    if (!health.ok) throw new Error("The demo bundle is incomplete. Check models/ and api/config.php.");
    if (!health.guard && !health.guard_precomputed) {
      throw new Error("Guard is not available. Put the Guard bundle in models/decidora-13.8m-stage18/guard.");
    }
    if (!health.guard_precomputed && !health.intl) {
      throw new Error("Guard needs ext-intl for NFKC normalization.");
    }
    ready = true;
    els.stateBadge.textContent = "PHP runtime · ready";
    els.status.textContent = "Guard ready";
    els.run.disabled = false;
  } catch (error) {
    els.stateBadge.textContent = "backend unavailable";
    els.status.textContent = "Guard failed to load";
    els.run.disabled = true;
    renderError(error);
  }
}

for (const language of LANGUAGES) {
  const option = document.createElement("option");
  option.value = language;
  option.textContent = language === "auto" ? "auto (global threshold)" : language;
  els.lang.append(option);
}
els.run.addEventListener("click", run);
buildSamples();
els.state.value = SAMPLES[0].text;
els.lang.value = SAMPLES[0].lang;
boot();
