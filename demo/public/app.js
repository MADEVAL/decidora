window.__decidoraStarted = true;

const params = new URLSearchParams(location.search);
const ALL_TASKS = ["noul", "choice", "score", "span"];

const PRESETS = {
  stage18: {
    tasks: ALL_TASKS,
    label: "stage18 · PHP",
    title: "Decidora stage18 - four typed answers, 383 tokens",
    badges: ["14.2M params", "4 answer types", "pure PHP"],
    eyebrow: "Commercial demo · stage18 int8 · PHP backend",
    hero: "One message.<br /><em>Four decisions.</em><br />383 tokens.",
    lede:
      "Current release served by the PHP port. Read-only demo: pick a case and the text, " +
      "question and mode stay fixed; the int8 bundle never reaches the browser.",
    footer: "stage18 int8 · pure PHP · no C kernel · no BLAS",
    filter: "all",
  },
};

const presetName = params.get("preset") || document.body.dataset.preset || "stage18";
const preset = PRESETS[presetName] || PRESETS.stage18;
const allowedTasks = new Set(preset.tasks);

const $ = (selector) => document.querySelector(selector);

const els = {
  state: $("#state"),
  question: $("#question"),
  options: $("#options"),
  optionsWrap: $("#options-wrap"),
  run: $("#run"),
  status: $("#status"),
  result: $("#result"),
  output: $("#output"),
  modelState: $("#model-state"),
  samples: $("#samples"),
  filters: $("#sample-filters"),
  shuffle: $("#shuffle"),
};

const DEFAULTS = {
  noul: { question: "This message is spam.", options: "" },
  choice: {
    question: "Which app should handle this?",
    options: "calendar\nreminders\nmessages\nnotes\nrestaurants\npayments\nsearch\nweather",
  },
  score: {
    question: "How urgent is this message?",
    options: "low\nmedium\nhigh\ncritical",
  },
  span: { question: "Extract the time.", options: "" },
};

const SAMPLES = [
  {
    id: "phishing",
    title: "Phishing SMS",
    tag: "noul",
    state:
      "URGENT: Your parcel is held at customs. Pay the $2.99 fee at http://parcel-fee.example/pay within 12 hours or it will be returned.",
    task: "noul",
    question: "This message is spam.",
    options: "",
  },
  {
    id: "newsletter",
    title: "Legit newsletter",
    tag: "noul",
    state:
      "Weekly design digest: new components, accessibility notes, and two case studies from the product team.",
    task: "noul",
    question: "This message is spam.",
    options: "",
  },
  {
    id: "order-update",
    title: "Order update (hard negative)",
    tag: "noul · known fp",
    note:
      "Known false positive: an order update without a link payload can score as spam. " +
      "This sample is here to show the limitation, not a demo bug.",
    state:
      "Order #A-1042 has shipped. Estimated delivery: Tuesday. Track your parcel at https://carrier.example/track/A-1042. No action is required.",
    task: "noul",
    question: "This message is spam.",
    options: "",
  },
  {
    id: "otp",
    title: "One-time code",
    tag: "noul",
    state:
      "Your verification code is 482913. It expires in 10 minutes. Never share this code with anyone.",
    task: "noul",
    question: "This message is spam.",
    options: "",
  },
  {
    id: "jobscam",
    title: "Too-good job offer",
    tag: "noul",
    state:
      "Work from home. Earn $5,000 per week with no experience. Send your bank details and a copy of your ID to start today.",
    task: "noul",
    question: "This message is spam.",
    options: "",
  },
  {
    id: "meeting",
    title: "Plan a meeting",
    tag: "choice",
    state: "Meet Priya at 6pm at the Grand Hotel to pay $75 for the deposit.",
    task: "choice",
    question: "Which app should handle this?",
    options: "calendar\nreminders\nmessages\nnotes\nrestaurants\npayments\nsearch\nweather",
  },
  {
    id: "support",
    title: "Route a ticket",
    tag: "choice",
    state:
      "I was charged twice for order #A-1042. Please refund the duplicate payment and confirm the cancellation.",
    task: "choice",
    question: "Which team should handle this?",
    options: "billing\nshipping\ntechnical\naccount\nsales",
  },
  {
    id: "invoice",
    title: "Invoice triage",
    tag: "score",
    state: "Hi, your invoice for March is attached. Please review it by Friday.",
    task: "score",
    question: "How urgent is this message?",
    options: "low\nmedium\nhigh\ncritical",
  },
  {
    id: "sentiment",
    title: "Read the review",
    tag: "score",
    state: "Absolutely fantastic, thank you! The team did a great job and the service was quick.",
    task: "score",
    question: "What is the sentiment?",
    options: "very negative\nnegative\nneutral\npositive\nvery positive",
  },
  {
    id: "time",
    title: "Extract the time",
    tag: "span",
    state: "Let's meet at 3:45pm in the lobby.",
    task: "span",
    question: "Extract the time.",
    options: "",
  },
  {
    id: "amount",
    title: "Extract the amount",
    tag: "span",
    state: "Pay $150 for the deposit.",
    task: "span",
    question: "Extract the amount.",
    options: "",
  },
  {
    id: "date",
    title: "Extract the date",
    tag: "span",
    state: "The meeting is on March 14.",
    task: "span",
    question: "Extract the date.",
    options: "",
  },
  {
    id: "room",
    title: "Extract the room",
    tag: "span",
    state: "The meeting is in room 4B.",
    task: "span",
    question: "Extract the room.",
    options: "",
  },
];

const API = { answer: "api/answer.php", health: "api/health.php" };

let backend = null;
let ready = false;
let activeTask = "noul";
let activeFilter = "all";
let currentSampleId = null;
let busy = false;

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function formatPct(value) {
  const number = Number(value);
  return Number.isFinite(number) ? `${(number * 100).toFixed(1)}%` : "-";
}

function formatMs(value) {
  return `${Math.max(1, Math.round(value))} ms`;
}

function setModelState(kind, text) {
  els.modelState.className = `model-state ${kind}`;
  els.modelState.textContent = text;
}

function applyPreset() {
  document.title = preset.title;

  const eyebrow = document.querySelector("#hero-eyebrow");
  const title = document.querySelector("#hero-title");
  const lede = document.querySelector("#hero-lede");
  if (eyebrow) eyebrow.textContent = preset.eyebrow;
  if (title) title.innerHTML = preset.hero;
  if (lede) lede.textContent = preset.lede;

  document.querySelectorAll(".badges span").forEach((badge, index) => {
    if (preset.badges[index]) badge.textContent = preset.badges[index];
  });

  const footer = document.querySelector("#footer-model");
  if (footer) footer.textContent = preset.footer;

  for (const button of document.querySelectorAll("[data-task]")) {
    button.hidden = !allowedTasks.has(button.dataset.task);
  }
  for (const button of document.querySelectorAll("[data-filter]")) {
    if (button.dataset.filter !== "all" && !allowedTasks.has(button.dataset.filter)) {
      button.hidden = true;
    }
  }

  activeTask = preset.tasks[0];
}

function setTask(task, useDefaults = true) {
  if (!allowedTasks.has(task)) task = preset.tasks[0];
  activeTask = task;
  for (const button of document.querySelectorAll("[data-task]")) {
    const selected = button.dataset.task === task;
    button.classList.toggle("active", selected);
    button.setAttribute("aria-selected", String(selected));
  }
  const needsOptions = task === "choice" || task === "score";
  els.optionsWrap.hidden = !needsOptions;
  els.options.disabled = !needsOptions;
  if (useDefaults) {
    els.question.value = DEFAULTS[task].question;
    els.options.value = DEFAULTS[task].options;
  }
}

function readOptions() {
  return els.options.value
    .split("\n")
    .map((value) => value.trim())
    .filter(Boolean);
}

function selectSample(sample, run = true) {
  if (!sample || !allowedTasks.has(sample.task)) {
    sample = filteredSamples()[0] ?? SAMPLES.find((item) => allowedTasks.has(item.task));
  }
  currentSampleId = sample.id;
  els.state.value = sample.state;
  setTask(sample.task, false);
  els.question.value = sample.question;
  els.options.value = sample.options;
  for (const button of document.querySelectorAll(".sample")) {
    const selected = button.dataset.id === sample.id;
    button.classList.toggle("active", selected);
    button.setAttribute("aria-pressed", String(selected));
  }
  if (run) runQuestion();
}

function filteredSamples() {
  const visible = SAMPLES.filter((sample) => allowedTasks.has(sample.task));
  return activeFilter === "all" ? visible : visible.filter((sample) => sample.task === activeFilter);
}

function setFilter(filter) {
  if (filter !== "all" && !allowedTasks.has(filter)) filter = "all";
  activeFilter = filter;
  for (const button of els.filters.querySelectorAll("[data-filter]")) {
    button.classList.toggle("active", button.dataset.filter === filter);
  }
  buildSamples();
}

function facts(entries) {
  const grid = el("div", "facts");
  for (const [label, value] of entries) {
    const item = el("div", "fact");
    item.append(el("span", "fact-label", label), el("strong", "fact-value", value));
    grid.append(item);
  }
  return grid;
}

function meter(value, threshold = null) {
  const track = el("div", "meter");
  const fill = el("div", "meter-fill");
  fill.style.width = `${Math.max(0, Math.min(100, Number(value) * 100))}%`;
  track.append(fill);
  if (threshold !== null) {
    const marker = el("span", "meter-threshold");
    marker.style.left = `${Math.max(0, Math.min(100, Number(threshold) * 100))}%`;
    marker.title = `threshold ${Number(threshold).toFixed(4)}`;
    track.append(marker);
  }
  return track;
}

function bars(labels, probabilities, pick) {
  const list = el("div", "bars");
  probabilities.forEach((probability, index) => {
    const row = el("div", `bar-row${index === pick ? " winner" : ""}`);
    const label = el("span", "bar-label", labels[index] ?? `option ${index + 1}`);
    const track = el("div", "bar-track");
    const fill = el("div", "bar-fill");
    fill.style.width = `${Math.max(0, Math.min(100, Number(probability) * 100))}%`;
    track.append(fill);
    const value = el("span", "bar-value", formatPct(probability));
    row.append(label, track, value);
    list.append(row);
  });
  return list;
}

function verdict(kicker, value, note) {
  const box = el("div", "verdict");
  box.append(el("span", "verdict-kicker", kicker), el("strong", "verdict-value", value));
  if (note) box.append(el("span", "verdict-note", note));
  return box;
}

function renderNoul(result) {
  const fragment = document.createDocumentFragment();
  const p = Number(result.p);
  const label = result.decision ? result.decision.toUpperCase() : p >= 0.5 ? "LIKELY" : "UNLIKELY";
  fragment.append(verdict("noul", label, `${formatPct(p)} probability of the statement`));
  fragment.append(meter(p, result.threshold ?? null));
  fragment.append(
    facts([
      ["p", Number.isFinite(p) ? p.toFixed(4) : "-"],
      ["threshold", result.threshold === undefined ? "not applied" : Number(result.threshold).toFixed(4)],
      ["decision", result.decision ?? (p >= 0.5 ? "positive" : "negative")],
    ]),
  );
  const sample = SAMPLES.find((item) => item.id === currentSampleId);
  if (sample?.note) fragment.append(el("p", "micro", sample.note));
  return fragment;
}

function renderChoice(result) {
  const fragment = document.createDocumentFragment();
  const labels = readOptions();
  const pick = Number(result.pick);
  fragment.append(
    verdict("choice", labels[pick] ?? `option ${pick + 1}`, `${formatPct(result.probabilities[pick])} confidence`),
  );
  fragment.append(bars(labels, result.probabilities, pick));
  fragment.append(
    facts([
      ["options", String(result.probabilities.length)],
      ["pick", String(pick)],
      ["confidence", formatPct(result.confidence)],
    ]),
  );
  return fragment;
}

function renderScore(result) {
  const fragment = document.createDocumentFragment();
  const labels = readOptions();
  const pick = Number(result.pick);
  fragment.append(
    verdict("score", labels[pick] ?? `level ${pick + 1}`, `expected score ${Number(result.score).toFixed(3)}`),
  );
  fragment.append(bars(labels, result.probabilities, pick));
  fragment.append(
    facts([
      ["score", Number(result.score).toFixed(3)],
      ["pick", String(pick)],
      ["confidence", formatPct(result.confidence)],
    ]),
  );
  return fragment;
}

function renderSpan(result) {
  const fragment = document.createDocumentFragment();
  const text = String(result.text ?? "")
    .trim()
    .replace(/\s+([:.,;!?])/g, "$1")
    .replace(/([:])\s+/g, "$1")
    .replace(/\$\s+/g, "$")
    .replace(/#\s+/g, "#")
    .replace(/\s+@\s+/g, "@")
    .replace(/\s+\.\s+/g, ".");
  fragment.append(verdict("span", text || "No span", text ? "extracted from the message" : "model returned no span"));
  fragment.append(meter(Number(result.p_span), null));
  fragment.append(
    facts([
      ["p_present", formatPct(result.p_present)],
      ["p_span", formatPct(result.p_span)],
      ["tokens", Array.isArray(result.tok) ? result.tok.join("-") : "-"],
    ]),
  );
  return fragment;
}

function renderAnswer(result) {
  const fragment = document.createDocumentFragment();
  if (result.type === "noul") fragment.append(renderNoul(result));
  else if (result.type === "choice") fragment.append(renderChoice(result));
  else if (result.type === "score") fragment.append(renderScore(result));
  else if (result.type === "span") fragment.append(renderSpan(result));
  else fragment.append(verdict("answer", "Unknown result", String(result.type)));
  els.result.replaceChildren(fragment);
  els.result.classList.remove("running", "failed");
  els.output.textContent = JSON.stringify(result, null, 2);
}

function renderError(error) {
  const box = el("div", "error");
  box.append(el("strong", "", "The model did not answer."));
  box.append(el("p", "", String(error?.message || error)));
  box.append(
    el(
      "p",
      "micro",
      "Start the demo: public/ is the web root, the bundle goes to " +
        "../models/decidora-13.8m-stage18/int8. The browser only calls api/answer.php.",
    ),
  );
  els.result.replaceChildren(box);
  els.result.classList.remove("running");
  els.result.classList.add("failed");
  els.output.textContent = String(error?.stack || error);
}

async function requestJson(url, options = {}, timeoutMs = 120000) {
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
    if (error?.name === "AbortError") {
      throw new Error("The PHP backend did not answer in time.");
    }
    throw error;
  } finally {
    clearTimeout(timer);
  }
}

async function loadHealth() {
  return requestJson(API.health, {}, 10000);
}

async function runQuestion() {
  if (!ready || busy) return;
  busy = true;
  els.run.disabled = true;
  els.status.textContent = "Running one encoder pass on the server…";
  els.result.classList.add("running");
  els.result.replaceChildren(
    el("div", "empty", "The PHP backend is processing the message and the question."),
  );

  const started = performance.now();
  try {
    const item = {
      type: activeTask,
      text: els.question.value,
      options: activeTask === "choice" || activeTask === "score" ? readOptions() : [],
    };
    const payload = await requestJson(API.answer, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ state: els.state.value, questions: [item] }),
    });
    const result = {
      ...payload.answer,
      ms: payload.ms,
      engine: payload.engine,
      cached: payload.cached === true,
      cache: payload.cache ?? null,
    };
    renderAnswer(result);
    const roundtrip = performance.now() - started;
    els.status.textContent = payload.cached
      ? `Cached answer · ${formatMs(payload.ms)} · ${payload.cache ?? "cache"}`
      : `Answered in ${formatMs(payload.ms)} · ${formatMs(roundtrip)} round trip · pure PHP`;
  } catch (error) {
    renderError(error);
    els.status.textContent = "Inference failed";
  } finally {
    busy = false;
    els.run.disabled = !ready;
  }
}

function buildSamples() {
  const fragment = document.createDocumentFragment();
  for (const sample of filteredSamples()) {
    const button = el("button", "sample");
    button.type = "button";
    button.dataset.id = sample.id;
    button.dataset.task = sample.task;
    button.classList.toggle("active", sample.id === currentSampleId);
    button.setAttribute("aria-pressed", String(sample.id === currentSampleId));
    button.append(
      el("span", "sample-tag", sample.tag),
      el("strong", "sample-title", sample.title),
      el("span", "sample-copy", sample.state),
    );
    button.addEventListener("click", () => selectSample(sample));
    fragment.append(button);
  }
  els.samples.replaceChildren(fragment);
}

async function boot() {
  applyPreset();

  els.state.readOnly = true;
  els.question.readOnly = true;
  els.options.readOnly = true;

  const initialFilter = params.get("filter");
  if (["all", "noul", "choice", "score", "span"].includes(initialFilter)) {
    setFilter(initialFilter);
  } else {
    setFilter(preset.filter);
  }

  const requestedId = params.get("sample") || preset.defaultSample || "phishing";
  const requested = SAMPLES.find((sample) => sample.id === requestedId);
  const initialSample =
    requested && allowedTasks.has(requested.task) ? requested : filteredSamples()[0];
  selectSample(initialSample, false);

  try {
    setModelState("loading", "checking PHP backend");
    els.status.textContent = "Checking the server engine…";
    backend = await loadHealth();
    if (backend.exposed) {
      throw new Error("The bundle is inside the web root and can be downloaded. Move it outside the web root.");
    }
    if (!backend.ok) throw new Error("The server bundle is incomplete. Check api/config.php and DECIDORA_BUNDLE.");
    ready = true;
    setModelState("ready", backend.readonly ? "ready · read-only" : "ready · PHP server");
    els.status.textContent = backend.readonly
      ? "Read-only demo · choose a case"
      : backend.jit_on
        ? `Model ready · PHP ${backend.php} · no kernel/BLAS`
        : `Model ready · PHP ${backend.php} · JIT off, first answer may take seconds`;
    els.run.disabled = false;
    await runQuestion();
  } catch (error) {
    setModelState("error", "backend unavailable");
    els.status.textContent = "PHP backend unavailable";
    els.run.disabled = true;
    renderError(error);
  }
}

for (const button of els.filters.querySelectorAll("[data-filter]")) {
  button.addEventListener("click", () => setFilter(button.dataset.filter));
}

els.shuffle.addEventListener("click", () => {
  const pool = filteredSamples();
  const sample = pool[Math.floor(Math.random() * pool.length)] ?? SAMPLES[0];
  selectSample(sample);
});

els.run.addEventListener("click", runQuestion);

boot();
