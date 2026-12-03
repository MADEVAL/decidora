// Decidora Guard: language-agnostic hashed n-gram spam model in plain JavaScript.
//
// Mirrors src/decidora/guard.py: NFKC normalization, format-character removal,
// char 2-5 grams over "\x02text\x03", word tokens, message/host/script features,
// FNV-1a 64 bucket hashing, mean pooling of one float32 weight per bucket, a
// scalar bias, sigmoid calibration and 1536/768 max-pooled chunking.
//
// Browser:
//   import { Guard } from "./guard.mjs";
//   const guard = await Guard.load("../models/decidora-13.8m-stage17b/guard/");
//   guard.predict("Выиграйте 100000 рублей", { lang: "ru" });
//
// Node:
//   import { Guard } from "./guard.mjs";
//   const guard = await Guard.load("models/decidora-13.8m-stage17b/guard");
//
// Bundle files: meta.json, model.bin (raw float32-le weights), calibration.json
// (optional, per-language temperature/threshold) and policy.json (optional,
// chunk_chars/chunk_stride).

const FNV_OFFSET = 0xcbf29ce484222325n;
const FNV_PRIME = 0x100000001b3n;
const MASK64 = (1n << 64n) - 1n;
const FORMAT = "decidora-guard";
const MAX_INPUT_CHARS = 200_000;

const ZERO_WIDTH = new Set(["\u200b", "\u200c", "\u200d", "\u2060", "\ufeff"]);
// Python str.isspace() also covers U+001C..U+001F and U+0085; JavaScript \s does not.
const PY_WS = "\\s\\u001c-\\u001f\\u0085";
const PY_WS_RUN = new RegExp(`[${PY_WS}]+`, "gu");
const PY_TRIM = new RegExp(`^[${PY_WS}]+|[${PY_WS}]+$`, "gu");
const FORMAT_CHAR = /\p{Cf}/u;
const LETTER = /\p{L}/u;
const UPPER = /\p{Uppercase}/u;
const DIGIT = /\p{Nd}/u;
// Python \w is Unicode alphanumeric plus underscore; JavaScript \w is ASCII-only.
const EMAIL_RE = /[\p{L}\p{N}_.+-]+@[\p{L}\p{N}_.-]+\.[A-Za-z]{2,}/gu;
const URL_RE = /(?:https?:\/\/|www\.)[^\s<>]+/gi;
const IP_RE = /\b(?:\d{1,3}\.){3}\d{1,3}\b/;
const CRYPTO_RE = /\b(?:bc1|[13])[a-zA-HJ-NP-Z0-9]{25,62}\b|\b0x[a-fA-F0-9]{40}\b/;
const SHORTENERS = [
  "bit.ly",
  "tinyurl.com",
  "t.co",
  "goo.gl",
  "ow.ly",
  "is.gd",
  "buff.ly",
  "cutt.ly",
  "rb.gy",
  "shorturl.at",
];
const SCRIPT_NAMES = ["latin", "cyrillic", "cjk", "arabic", "devanagari", "other"];

const ENCODER = new TextEncoder();

export const GUARD_DEFAULTS = {
  buckets: 1 << 20,
  maxChars: 1536,
  chunkChars: 1536,
  chunkStride: 768,
};

const codePoints = (text) => Array.from(text);

function pythonWhitespaceCount(text) {
  return text.split(PY_WS_RUN).filter(Boolean).length;
}

export function normalizeText(text) {
  let value = String(text ?? "").normalize("NFKC");
  const cleaned = [];
  for (const char of value) {
    if (ZERO_WIDTH.has(char) || FORMAT_CHAR.test(char)) continue;
    cleaned.push(char);
  }
  value = cleaned.join("").toLowerCase();
  return value.replace(PY_WS_RUN, " ").replace(PY_TRIM, "");
}

function scriptCounts(text) {
  const counts = { latin: 0, cyrillic: 0, cjk: 0, arabic: 0, devanagari: 0, other: 0 };
  for (const char of text) {
    const code = char.codePointAt(0);
    if (code >= 0x0041 && code <= 0x024f) counts.latin++;
    else if (code >= 0x0400 && code <= 0x04ff) counts.cyrillic++;
    else if (
      (code >= 0x3040 && code <= 0x9fff) ||
      (code >= 0xac00 && code <= 0xd7af)
    ) {
      counts.cjk++;
    } else if (code >= 0x0600 && code <= 0x06ff) counts.arabic++;
    else if (code >= 0x0900 && code <= 0x097f) counts.devanagari++;
  }
  return counts;
}

export function messageFeatures(text, normalized = null) {
  const raw = String(text ?? "");
  const value = normalized ?? normalizeText(raw);
  let letters = 0;
  let digits = 0;
  for (const char of value) {
    if (LETTER.test(char)) letters++;
    if (DIGIT.test(char)) digits++;
  }
  let upper = 0;
  for (const char of raw) {
    if (UPPER.test(char)) upper++;
  }
  const chars = codePoints(value).length;
  const urls = value.match(URL_RE) ?? [];
  const emails = value.match(EMAIL_RE) ?? [];
  const scripts = scriptCounts(value);
  const totalLetters = Math.max(letters, 1);
  const features = [
    `len:${Math.min(Math.floor(chars / 80), 31)}`,
    `words:${Math.min(Math.floor(pythonWhitespaceCount(value) / 10), 31)}`,
    `digit:${Math.min(Math.floor(Math.floor((100 * digits) / Math.max(chars, 1)) / 10), 10)}`,
    `upper:${Math.min(Math.floor(Math.floor((100 * upper) / totalLetters) / 10), 10)}`,
    `urls:${Math.min(urls.length, 5)}`,
    `emails:${Math.min(emails.length, 3)}`,
    `has_at:${value.includes("@") ? 1 : 0}`,
    `has_ip:${IP_RE.test(value) ? 1 : 0}`,
    `has_short:${SHORTENERS.some((host) => value.includes(host)) ? 1 : 0}`,
    `has_crypto:${CRYPTO_RE.test(raw) ? 1 : 0}`,
    `html:${raw.includes("<") && raw.includes(">") ? 1 : 0}`,
    `nonlatin:${
      SCRIPT_NAMES.reduce((total, name) => total + scripts[name], 0) - scripts.latin >
      Math.floor(totalLetters / 2)
        ? 1
        : 0
    }`,
  ];
  for (const name of SCRIPT_NAMES) {
    features.push(`script_${name}:${Math.min(Math.floor(scripts[name] / 20), 20)}`);
  }
  for (const url of urls.slice(0, 4)) {
    const host = url.replace(/^[a-z]+:\/\//, "").split("/")[0];
    features.push(`host:${codePoints(host).slice(0, 60).join("")}`);
    const dot = host.lastIndexOf(".");
    const tld = dot >= 0 ? host.slice(dot + 1) : host;
    features.push(`tld:${codePoints(tld).slice(0, 10).join("")}`);
  }
  for (const email of emails.slice(0, 2)) {
    const at = email.lastIndexOf("@");
    const domain = at >= 0 ? email.slice(at + 1) : email;
    features.push(`email_domain:${codePoints(domain).slice(0, 40).join("")}`);
  }
  return features;
}

export function textFeatures(text, maxChars = GUARD_DEFAULTS.maxChars) {
  let normalized = normalizeText(text);
  let chars = codePoints(normalized);
  if (chars.length > maxChars) {
    const half = Math.max(1, Math.floor(maxChars / 2));
    normalized = `${chars.slice(0, half).join("")} ${chars.slice(-half).join("")}`;
    chars = codePoints(normalized);
  }
  if (!normalized) return ["empty"];

  const features = [];
  const padded = codePoints(`\x02${normalized}\x03`);
  for (let n = 2; n <= 5; n++) {
    for (let index = 0; index + n <= padded.length; index++) {
      features.push(padded.slice(index, index + n).join(""));
    }
  }
  for (const token of normalized.split(PY_WS_RUN).filter(Boolean).slice(0, 256)) {
    features.push(`w:${codePoints(token).slice(0, 40).join("")}`);
  }
  features.push(...messageFeatures(text, normalized));
  return features;
}

export function hash64(value, seed = 0) {
  let result = (FNV_OFFSET ^ BigInt(seed)) & MASK64;
  const bytes = ENCODER.encode(value);
  for (let index = 0; index < bytes.length; index++) {
    result ^= BigInt(bytes[index]);
    result = (result * FNV_PRIME) & MASK64;
  }
  return result;
}

// 64-bit FNV-1a as two uint32 halves. FNV prime is 2^40 + 0x1B3, so
// h * prime = h * 0x1B3 + (h << 40), all exact in double precision.
function fnv1a64Parts(value) {
  let hi = 0xcbf29ce4;
  let lo = 0x84222325;
  const bytes = ENCODER.encode(value);
  for (let index = 0; index < bytes.length; index++) {
    lo = (lo ^ bytes[index]) >>> 0;
    const low = lo * 435;
    const nextLo = low % 4294967296;
    const carry = (low - nextLo) / 4294967296;
    hi = (hi * 435 + carry + (lo & 0xffffff) * 256) % 4294967296;
    lo = nextLo;
  }
  return [hi, lo];
}

export function bucketOf(value, buckets = GUARD_DEFAULTS.buckets) {
  // Release buckets are powers of two, so 2^32 mod buckets is zero.
  if (buckets > 0 && buckets <= 2147483648 && (buckets & (buckets - 1)) === 0) {
    return fnv1a64Parts(value)[1] % buckets;
  }
  return Number(hash64(value) % BigInt(buckets));
}

export function featureIds(text, buckets = GUARD_DEFAULTS.buckets, maxChars = GUARD_DEFAULTS.maxChars) {
  return textFeatures(text, maxChars).map((feature) => bucketOf(feature, buckets));
}

// Python split_chunks(): overlapping windows by code point, tail always covered.
export function splitChunks(text, chunkChars, stride) {
  const chars = codePoints(String(text ?? ""));
  if (chunkChars <= 0 || chars.length <= chunkChars) return [chars.join("")];
  if (stride <= 0) throw new RangeError("stride must be positive");
  const starts = [];
  const limit = Math.max(1, chars.length - chunkChars + 1);
  for (let start = 0; start < limit; start += stride) starts.push(start);
  if (starts[starts.length - 1] + chunkChars < chars.length) {
    starts.push(chars.length - chunkChars);
  }
  return starts.map((start) => chars.slice(start, start + chunkChars).join(""));
}

function sigmoid(value) {
  if (value >= 0) return 1 / (1 + Math.exp(-value));
  const exp = Math.exp(value);
  return exp / (1 + exp);
}

function asObject(value) {
  if (value === null || value === undefined) return null;
  return typeof value === "string" ? JSON.parse(value) : value;
}

export class Guard {
  constructor({ meta, bin, calibration = null, policy = null }) {
    const config = asObject(meta);
    if (!config || config.format !== FORMAT) {
      throw new Error(`guard meta: expected format "${FORMAT}"`);
    }
    if (config.dtype !== "float32") {
      throw new Error(`guard meta: unsupported dtype ${config.dtype}`);
    }
    if (config.byte_order && config.byte_order !== "little") {
      throw new Error(`guard meta: unsupported byte order ${config.byte_order}`);
    }
    const buckets = Number(config.buckets);
    if (!Number.isInteger(buckets) || buckets <= 0) {
      throw new Error(`guard meta: bad buckets ${config.buckets}`);
    }
    let buffer;
    if (bin instanceof ArrayBuffer) buffer = bin;
    else if (ArrayBuffer.isView(bin)) buffer = bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.byteLength);
    else throw new TypeError("model.bin must be an ArrayBuffer or a typed array");
    if (buffer.byteLength !== buckets * 4) {
      throw new Error(`model.bin: ${buffer.byteLength} bytes, expected ${buckets * 4}`);
    }

    this.meta = config;
    this.buckets = buckets;
    this.maxChars = Number(config.max_chars) || GUARD_DEFAULTS.maxChars;
    this.bias = Number(config.bias) || 0;
    this.weight = new Float32Array(buffer);
    this.policy = asObject(policy);
    this.calibration = asObject(calibration) ?? {
      global: { temperature: 1, threshold_05: 0.5 },
      languages: {},
    };
    this.chunkChars = Number(this.policy?.chunk_chars) || Number(config.chunk_chars) || GUARD_DEFAULTS.chunkChars;
    this.chunkStride =
      Number(this.policy?.chunk_stride) || Number(config.chunk_stride) || GUARD_DEFAULTS.chunkStride;
  }

  // Load a folder path (Node) or URL base (browser). calibration/policy are optional.
  static async load(source, { calibration = true, policy = true } = {}) {
    if (source && typeof source === "object") return Guard.fromFiles(source);
    if (typeof source !== "string" || source.length === 0) {
      throw new TypeError("load() needs a directory, URL base, or files object");
    }
    const base = source.endsWith("/") || source.endsWith("\\") ? source : `${source}/`;
    const isNode = typeof process !== "undefined" && !!process.versions?.node;
    const isUrl = /^(https?|blob|data):/i.test(base) || !isNode;
    const optional = { "calibration.json": calibration, "policy.json": policy };
    let metaText;
    let bin;
    let calibrationText = null;
    let policyText = null;

    if (isUrl) {
      const read = async (name, isOptional) => {
        const response = await fetch(base + name);
        if (!response.ok) {
          if (isOptional && response.status === 404) return null;
          throw new Error(`${name}: HTTP ${response.status}`);
        }
        return name === "model.bin" ? response.arrayBuffer() : response.text();
      };
      metaText = await read("meta.json", false);
      bin = await read("model.bin", false);
      calibrationText = await read("calibration.json", optional["calibration.json"]);
      policyText = await read("policy.json", optional["policy.json"]);
    } else {
      const { readFile } = await import("node:fs/promises");
      metaText = await readFile(base + "meta.json", "utf8");
      bin = await readFile(base + "model.bin");
      for (const [name, enabled] of Object.entries(optional)) {
        if (!enabled) continue;
        try {
          const text = await readFile(base + name, "utf8");
          if (name === "calibration.json") calibrationText = text;
          else policyText = text;
        } catch (error) {
          if (error.code !== "ENOENT") throw error;
        }
      }
    }
    return Guard.fromFiles({
      meta: JSON.parse(metaText),
      bin,
      calibration: calibrationText ? JSON.parse(calibrationText) : null,
      policy: policyText ? JSON.parse(policyText) : null,
    });
  }

  static fromFiles({ meta, bin, calibration = null, policy = null }) {
    return new Guard({ meta, bin, calibration, policy });
  }

  calibrationFor(language) {
    const lang = String(language ?? "").trim().toLowerCase();
    const key = lang === "auto" ? "" : lang;
    const entry = key ? this.calibration.languages?.[key] : null;
    if (entry) {
      return {
        temperature: Number(entry.temperature ?? 1),
        threshold: Number(entry.threshold_05 ?? 0.5),
        source: "language",
        lang: key,
      };
    }
    const global = this.calibration.global ?? {};
    return {
      temperature: Number(global.temperature ?? 1),
      threshold: Number(global.threshold_05 ?? 0.5),
      source: "global",
      lang: key || "auto",
    };
  }

  // One window: mean pooled weight sum plus bias. No truncation beyond max_chars.
  logit(text) {
    const features = textFeatures(text, this.maxChars);
    let total = 0;
    for (const feature of features) {
      total += this.weight[bucketOf(feature, this.buckets)];
    }
    return total / features.length + this.bias;
  }

  // Max-pooled logits over 1536/768 windows, as in predict_logits_chunked().
  logitChunked(text, chunkChars = this.chunkChars, stride = this.chunkStride) {
    let best = -Infinity;
    for (const chunk of splitChunks(text, chunkChars, stride)) {
      const value = this.logit(chunk);
      if (value > best) best = value;
    }
    return best;
  }

  predict(text, { lang = "auto", maxInputChars = MAX_INPUT_CHARS } = {}) {
    let chars = codePoints(String(text ?? ""));
    if (chars.length > maxInputChars) chars = chars.slice(0, maxInputChars);
    const value = chars.join("");
    const logit = this.logitChunked(value);
    const calibration = this.calibrationFor(lang);
    const pRaw = sigmoid(logit);
    const temperature = calibration.temperature > 0 ? calibration.temperature : 1;
    const p = sigmoid(logit / temperature);
    const longMinimum = Number(
      this.policy?.long_payload_min_chars ?? this.policy?.chunk_chars ?? Infinity,
    );
    const longThreshold = Number(this.policy?.long_payload_threshold);
    const useLong = Number.isFinite(longThreshold) && chars.length > longMinimum;
    const threshold = useLong ? longThreshold : calibration.threshold;
    return {
      p,
      p_raw: pRaw,
      logit,
      threshold,
      long_threshold: useLong ? longThreshold : null,
      temperature,
      lang: calibration.lang,
      source: useLong ? "long_payload" : calibration.source,
      decision: p >= threshold ? "spam" : "ham",
      chars: chars.length,
      words: pythonWhitespaceCount(value),
      windows: splitChunks(value, this.chunkChars, this.chunkStride).length,
    };
  }
}
