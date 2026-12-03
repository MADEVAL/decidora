// Decidora inference in plain JavaScript (ESM, Node 22+ and browsers).
//
// Mirrors the Python reference:
//   decidora/numpy_runtime.py   q4/int8/f32 dequantization and forward pass
//   decidora/data.py            RequestEncoder token layout
//   decidora/model.py           encoder blocks and typed heads
//   decidora/inference.py       temperatures and result shapes
//   decidora/tokenizer.py       WordPiece + HuggingFace tokenizer.json
//
// No dependencies. Static load() reads four files from a directory (Node) or a
// URL base (browser): meta.json, model.bin, tokenizer.json, temperatures.json.

const BLOCK = 32;
const TASK_TOKENS = {
  choice: "<choice>",
  noul: "<noul>",
  score: "<score>",
  span: "<span>",
};
const TYPE_TASKS = new Set(Object.keys(TASK_TOKENS));

// ------------------------------------------------------------------ tokenizer

const RE_CONTROL = /\p{C}/u;       // Cc, Cf, Cs, Co, Cn (Rust: char::is_other)
const RE_MARK_NONSPACING = /\p{Mn}/u;
const RE_PUNCT = /\p{P}/u;

function isWhitespace(cp) {
  return (
    (cp >= 0x09 && cp <= 0x0d) || cp === 0x20 || cp === 0x85 || cp === 0xa0 ||
    cp === 0x1680 || (cp >= 0x2000 && cp <= 0x200a) || cp === 0x2028 ||
    cp === 0x2029 || cp === 0x202f || cp === 0x205f || cp === 0x3000
  );
}

function isChinese(cp) {
  return (
    (cp >= 0x4e00 && cp <= 0x9fff) || (cp >= 0x3400 && cp <= 0x4dbf) ||
    (cp >= 0x20000 && cp <= 0x2a6df) || (cp >= 0x2a700 && cp <= 0x2b73f) ||
    (cp >= 0x2b740 && cp <= 0x2b81f) || (cp >= 0x2b920 && cp <= 0x2ceaf) ||
    (cp >= 0xf900 && cp <= 0xfaff) || (cp >= 0x2f800 && cp <= 0x2fa1f)
  );
}

function isPunctuation(ch) {
  const cp = ch.codePointAt(0);
  if (
    (cp >= 0x21 && cp <= 0x2f) || (cp >= 0x3a && cp <= 0x40) ||
    (cp >= 0x5b && cp <= 0x60) || (cp >= 0x7b && cp <= 0x7e)
  ) {
    return true;
  }
  return RE_PUNCT.test(ch);
}

function isControl(ch) {
  if (ch === "\t" || ch === "\n" || ch === "\r") return false;
  return RE_CONTROL.test(ch);
}

// WordPiece decoder cleanup(), same replacements and order as tokenizers 0.22.
function cleanupToken(token) {
  return token
    .replace(" .", ".")
    .replace(" ?", "?")
    .replace(" !", "!")
    .replace(" ,", ",")
    .replace(" ' ", "'")
    .replace(" n't", "n't")
    .replace(" 'm", "'m")
    .replace(" do not", " don't")
    .replace(" 's", "'s")
    .replace(" 've", "'ve")
    .replace(" 're", "'re");
}

export class WordPieceTokenizer {
  constructor(raw) {
    if (!raw || raw.model?.type !== "WordPiece") {
      throw new Error("tokenizer.json must contain a WordPiece model");
    }
    const model = raw.model;
    this.prefix = model.continuing_subword_prefix ?? "##";
    this.unkToken = model.unk_token ?? "[UNK]";
    this.maxChars = model.max_input_chars_per_word ?? 100;

    this.vocab = new Map();
    this.tokenById = new Map();
    for (const [token, id] of Object.entries(model.vocab)) {
      this.vocab.set(token, id);
      this.tokenById.set(id, token);
    }

    this.added = [];
    this.addedById = new Map();
    this.specialIds = new Set();
    const added = Array.isArray(raw.added_tokens) ? raw.added_tokens : [];
    for (const entry of added) {
      const content = entry.content;
      if (typeof content !== "string") continue;
      this.added.push({ content, id: entry.id, singleWord: !!entry.single_word });
      this.addedById.set(entry.id, content);
      this.tokenById.set(entry.id, content);
      if (entry.special) this.specialIds.add(entry.id);
    }
    // Longest first so the trie-equivalent scan prefers the longest match.
    // All Decidora markers use single_word=false and normalized=false.
    this.added.sort((a, b) => b.content.length - a.content.length);

    const normalizer = raw.normalizer ?? {};
    if (normalizer.type && normalizer.type !== "BertNormalizer") {
      throw new Error(`unsupported normalizer ${normalizer.type}`);
    }
    this.lowercase = normalizer.lowercase ?? true;
    this.stripAccents = normalizer.strip_accents ?? this.lowercase;
    this.cleanText = normalizer.clean_text ?? true;
    this.handleChinese = normalizer.handle_chinese_chars ?? true;

    this.unkId = this.tokenToId(this.unkToken);
    if (this.unkId === undefined) throw new Error(`tokenizer is missing ${this.unkToken}`);

    let maxId = -1;
    for (const id of this.vocab.values()) if (id > maxId) maxId = id;
    for (const id of this.addedById.keys()) if (id > maxId) maxId = id;
    this.size = maxId + 1;
  }

  static fromJSON(raw) {
    return new WordPieceTokenizer(raw);
  }

  tokenToId(token) {
    if (this.vocab.has(token)) return this.vocab.get(token);
    for (const entry of this.added) if (entry.content === token) return entry.id;
    return undefined;
  }

  idToToken(id) {
    return this.tokenById.get(id);
  }

  // Normalize one text segment with BertNormalizer semantics.
  normalize(text) {
    let out = "";
    for (const ch of text) {
      const cp = ch.codePointAt(0);
      if (cp === 0 || cp === 0xfffd || (this.cleanText && isControl(ch))) continue;
      if (this.cleanText && isWhitespace(cp)) out += " ";
      else out += ch;
    }
    if (this.handleChinese) {
      let withSpaces = "";
      for (const ch of out) {
        if (isChinese(ch.codePointAt(0))) withSpaces += ` ${ch} `;
        else withSpaces += ch;
      }
      out = withSpaces;
    }
    if (this.stripAccents) {
      let stripped = "";
      for (const ch of out.normalize("NFD")) {
        if (!RE_MARK_NONSPACING.test(ch)) stripped += ch;
      }
      out = stripped;
    }
    if (this.lowercase) {
      let lowered = "";
      for (const ch of out) lowered += ch.toLowerCase();
      out = lowered;
    }
    return out;
  }

  // BertPreTokenizer: split on whitespace (discarded), then isolate punctuation.
  preTokenize(text) {
    const words = [];
    let current = "";
    const flush = () => {
      if (current) words.push(current);
      current = "";
    };
    for (const ch of text) {
      const cp = ch.codePointAt(0);
      if (isWhitespace(cp)) {
        flush();
      } else if (isPunctuation(ch)) {
        flush();
        words.push(ch);
      } else {
        current += ch;
      }
    }
    flush();
    return words;
  }

  wordPiece(word, out) {
    const chars = Array.from(word);
    if (chars.length > this.maxChars) {
      out.push(this.unkId);
      return;
    }
    const pieces = [];
    let start = 0;
    while (start < chars.length) {
      let end = chars.length;
      let found = -1;
      while (start < end) {
        let piece = chars.slice(start, end).join("");
        if (start > 0) piece = this.prefix + piece;
        const id = this.vocab.get(piece);
        if (id !== undefined) {
          found = id;
          break;
        }
        end -= 1;
      }
      if (found < 0) {
        // Rust WordPiece marks the whole word bad and emits one [UNK].
        out.push(this.unkId);
        return;
      }
      pieces.push(found);
      start = end;
    }
    for (const id of pieces) out.push(id);
  }

  // Encode plain text (no added-token scan) into ids.
  encodePlain(text, out) {
    const normalized = this.normalize(text);
    for (const word of this.preTokenize(normalized)) this.wordPiece(word, out);
    return out;
  }

  encode(text) {
    if (typeof text !== "string") throw new TypeError("text must be a string");
    const ids = [];
    let index = 0;
    while (index < text.length) {
      let match = null;
      for (const entry of this.added) {
        if (text.startsWith(entry.content, index)) {
          match = entry;
          break;
        }
      }
      if (match) {
        ids.push(match.id);
        index += match.content.length;
        continue;
      }
      let next = text.length;
      for (const entry of this.added) {
        const at = text.indexOf(entry.content, index + 1);
        if (at >= 0 && at < next) next = at;
      }
      this.encodePlain(text.slice(index, next), ids);
      index = next;
    }
    return ids;
  }

  decode(ids, { skipSpecialTokens = true } = {}) {
    const pieces = [];
    for (const id of ids) {
      if (skipSpecialTokens && this.specialIds.has(id)) continue;
      const token = this.idToToken(id);
      if (token === undefined) continue;
      pieces.push(token);
    }
    const decoded = [];
    for (let i = 0; i < pieces.length; i++) {
      let token = pieces[i];
      if (i !== 0) {
        if (token.startsWith(this.prefix)) token = token.slice(this.prefix.length);
        else token = ` ${token}`;
      }
      decoded.push(cleanupToken(token));
    }
    return decoded.join("");
  }
}

// ------------------------------------------------------------------ weights

function dequantize(entry, bytes) {
  const shape = entry.shape;
  const count = shape.reduce((a, b) => a * b, 1);
  const dtype = entry.dtype;
  const out = new Float32Array(count);
  if (dtype === "f32") {
    const view = new Float32Array(bytes, entry.offset, count);
    out.set(view);
    return out;
  }
  if (dtype === "q4") {
    const rows = shape[0];
    const cols = shape[1];
    const blocks = cols / BLOCK;
    const packed = new Uint8Array(bytes, entry.offset, rows * blocks * (BLOCK / 2));
    const scales = new Uint16Array(bytes, entry.scale_offset, rows * blocks);
    const scratch = new Float32Array(1);
    const scratchBits = new Uint32Array(scratch.buffer);
    for (let r = 0; r < rows; r++) {
      for (let b = 0; b < blocks; b++) {
        scratchBits[0] = (scales[r * blocks + b] << 16) >>> 0;
        const scale = scratch[0];
        const packedOffset = (r * blocks + b) * (BLOCK / 2);
        const outOffset = r * cols + b * BLOCK;
        for (let k = 0; k < BLOCK / 2; k++) {
          const byte = packed[packedOffset + k];
          out[outOffset + k] = ((byte & 15) - 8) * scale;
          out[outOffset + k + BLOCK / 2] = ((byte >> 4) - 8) * scale;
        }
      }
    }
    return out;
  }
  if (dtype === "int8") {
    const rows = shape[0];
    const cols = shape[1];
    const quantized = new Int8Array(bytes, entry.offset, rows * cols);
    const scales = new Float32Array(bytes, entry.scale_offset, rows);
    for (let r = 0; r < rows; r++) {
      const scale = scales[r];
      const offset = r * cols;
      for (let c = 0; c < cols; c++) out[offset + c] = quantized[offset + c] * scale;
    }
    return out;
  }
  throw new Error(`unknown tensor dtype ${JSON.stringify(dtype)}`);
}

// ------------------------------------------------------------------ math

// y[t, j] = sum_i W[j, i] * x[t, i] + b[j]
function linear(x, rows, din, weight, bias, dout) {
  const y = new Float32Array(rows * dout);
  for (let t = 0; t < rows; t++) {
    const xo = t * din;
    const yo = t * dout;
    for (let j = 0; j < dout; j++) {
      const wo = j * din;
      let s = 0;
      let i = 0;
      for (; i + 3 < din; i += 4) {
        s += weight[wo + i] * x[xo + i] +
          weight[wo + i + 1] * x[xo + i + 1] +
          weight[wo + i + 2] * x[xo + i + 2] +
          weight[wo + i + 3] * x[xo + i + 3];
      }
      for (; i < din; i++) s += weight[wo + i] * x[xo + i];
      y[yo + j] = bias ? s + bias[j] : s;
    }
  }
  return y;
}

function layerNorm(x, rows, dim, weight, bias, eps) {
  const y = new Float32Array(rows * dim);
  for (let t = 0; t < rows; t++) {
    const offset = t * dim;
    let mean = 0;
    for (let i = 0; i < dim; i++) mean += x[offset + i];
    mean /= dim;
    let variance = 0;
    for (let i = 0; i < dim; i++) {
      const delta = x[offset + i] - mean;
      variance += delta * delta;
    }
    variance /= dim;
    const inverse = 1 / Math.sqrt(variance + eps);
    for (let i = 0; i < dim; i++) {
      y[offset + i] = (x[offset + i] - mean) * inverse * weight[i] + bias[i];
    }
  }
  return y;
}

// Abramowitz-Stegun 7.1.26, identical to numpy_runtime._gelu (max error 1.5e-7).
function gelu(x) {
  const scaled = x * 0.7071067811865476;
  const absolute = Math.abs(scaled);
  const t = 1 / (1 + 0.3275911 * absolute);
  const poly =
    ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t +
      0.254829592) * t;
  const erf = Math.sign(scaled) * (1 - poly * Math.exp(-absolute * absolute));
  return 0.5 * x * (1 + erf);
}

function softmax(values) {
  let max = -Infinity;
  for (let i = 0; i < values.length; i++) if (values[i] > max) max = values[i];
  const out = new Float64Array(values.length);
  let sum = 0;
  for (let i = 0; i < values.length; i++) {
    const value = Math.exp(values[i] - max);
    out[i] = value;
    sum += value;
  }
  for (let i = 0; i < out.length; i++) out[i] /= sum;
  return out;
}

function dot(a, ai, b, bi, length) {
  let sum = 0;
  for (let i = 0; i < length; i++) sum += a[ai + i] * b[bi + i];
  return sum;
}

// ------------------------------------------------------------------ model

export class Decidora {
  constructor(meta, buffer, tokenizerRaw, temperatures = null) {
    if (!meta || meta.format !== "decidora") {
      throw new Error("meta.json is not a Decidora bundle");
    }
    this.meta = meta;
    this.config = meta.config;
    this.tokenizer = new WordPieceTokenizer(tokenizerRaw);
    if (this.tokenizer.size !== this.config.vocab_size) {
      throw new Error(
        `tokenizer size ${this.tokenizer.size} does not match vocab_size ${this.config.vocab_size}`,
      );
    }

    const bytes = buffer instanceof ArrayBuffer
      ? buffer
      : buffer.buffer.slice(buffer.byteOffset, buffer.byteOffset + buffer.byteLength);
    this.tensors = new Map();
    for (const entry of meta.tensors) {
      this.tensors.set(entry.name, { data: dequantize(entry, bytes), shape: entry.shape });
    }

    this.temperatures = { choice: 1, noul: 1, score: 1, span: 1, ...(temperatures || {}) };
    for (const task of TYPE_TASKS) {
      const value = this.temperatures[task];
      if (!(value > 0)) throw new Error(`temperature for ${task} must be positive`);
    }

    const cfg = this.config;
    if (cfg.hidden_size % cfg.num_heads !== 0) {
      throw new Error("hidden_size must be divisible by num_heads");
    }
    this.hidden = cfg.hidden_size;
    this.embedding = cfg.emb_dim;
    this.heads = cfg.num_heads;
    this.attentionHeadDim = cfg.hidden_size / cfg.num_heads;
    this.headDim = cfg.head_dim;

    const specials = [
      "[PAD]", "[UNK]", "<state>", TASK_TOKENS.choice, TASK_TOKENS.noul,
      TASK_TOKENS.score, TASK_TOKENS.span, "<sep>", "<opt>", "<level>", "<ans>",
    ];
    this.special = {};
    const missing = [];
    for (const name of specials) {
      const id = this.tokenizer.tokenToId(name);
      if (id === undefined) missing.push(name);
      this.special[name] = id;
    }
    if (missing.length) {
      throw new Error(`tokenizer is missing special tokens: ${missing.join(", ")}`);
    }
  }

  // ---------------------------------------------------------------- loading

  // load(dirOrUrl) for a folder/URL, or load({meta, bin, tokenizer, temperatures}).
  static async load(source) {
    if (source && typeof source === "object") return Decidora.fromFiles(source);
    if (typeof source !== "string" || source.length === 0) {
      throw new TypeError("load() needs a directory, URL base, or files object");
    }
    const base = source.endsWith("/") || source.endsWith("\\") ? source : `${source}/`;
    const isNode = typeof process !== "undefined" && !!process.versions?.node;
    const isUrl = /^(https?|blob|data):/i.test(base) || !isNode;
    const names = ["meta.json", "model.bin", "tokenizer.json", "temperatures.json"];
    let metaText, bin, tokenizerText, temperaturesText = null;

    if (isUrl) {
      const read = async (name) => {
        const response = await fetch(base + name);
        if (!response.ok) {
          if (name === "temperatures.json" && response.status === 404) return null;
          throw new Error(`${name}: HTTP ${response.status}`);
        }
        return name === "model.bin" ? response.arrayBuffer() : response.text();
      };
      [metaText, bin, tokenizerText, temperaturesText] = await Promise.all(names.map(read));
    } else {
      const { readFile } = await import("node:fs/promises");
      [metaText, bin, tokenizerText] = await Promise.all([
        readFile(base + names[0], "utf8"),
        readFile(base + names[1]),
        readFile(base + names[2], "utf8"),
      ]);
      try {
        temperaturesText = await readFile(base + names[3], "utf8");
      } catch (error) {
        if (error.code !== "ENOENT") throw error;
      }
    }
    return Decidora.fromFiles({
      meta: JSON.parse(metaText),
      bin,
      tokenizer: JSON.parse(tokenizerText),
      temperatures: temperaturesText ? JSON.parse(temperaturesText) : null,
    });
  }

  // Synchronous constructor for already-loaded files (works in browser and Node).
  static fromFiles({ meta, bin, tokenizer, temperatures = null }) {
    const metaObject = typeof meta === "string" ? JSON.parse(meta) : meta;
    const tokenizerObject = typeof tokenizer === "string" ? JSON.parse(tokenizer) : tokenizer;
    if (!(bin instanceof ArrayBuffer) && !ArrayBuffer.isView(bin)) {
      throw new TypeError("model.bin must be an ArrayBuffer or a typed array");
    }
    return new Decidora(metaObject, bin, tokenizerObject, temperatures);
  }

  // ------------------------------------------------------------- tensor use

  w(name) {
    const entry = this.tensors.get(name);
    if (!entry) throw new Error(`missing tensor ${name}`);
    return entry.data;
  }

  // --------------------------------------------------------------- encoding

  _questionTokens(question) {
    if (!question || !TYPE_TASKS.has(question.task)) {
      throw new Error(`unknown task ${JSON.stringify(question?.task)}`);
    }
    const task = question.task;
    if (typeof question.text !== "string") throw new TypeError("question.text must be a string");
    const options = question.options ?? [];
    if (!Array.isArray(options)) throw new TypeError("question.options must be an array");
    const hasOptions = task === "choice" || task === "score";
    if (hasOptions) {
      if (options.length < 2 || options.length > this.config.option_max) {
        throw new Error(`${task} needs 2 to ${this.config.option_max} options`);
      }
    } else if (options.length) {
      throw new Error(`${task} takes no options`);
    }

    const questionIds = this.tokenizer.encode(question.text);
    const optionIds = options.map((option) => this.tokenizer.encode(option));
    const markerName = task === "score" ? "<level>" : "<opt>";
    const fixed = 1 + (options.length ? 1 : 0) +
      optionIds.reduce((sum, ids) => sum + ids.length + 1, 0) + 1;
    if (fixed + questionIds.length > this.config.question_max) {
      throw new Error(
        `question is too long (${fixed + questionIds.length} tokens, ` +
        `max ${this.config.question_max})`,
      );
    }

    const tokens = [this.special[TASK_TOKENS[task]], ...questionIds];
    const optionOffsets = [];
    if (options.length) {
      tokens.push(this.special["<sep>"]);
      for (const ids of optionIds) {
        tokens.push(...ids, this.special[markerName]);
        optionOffsets.push(tokens.length - 1);
      }
    }
    tokens.push(this.special["<ans>"]);
    return { tokens, optionOffsets, answerOffset: tokens.length - 1 };
  }

  // ids/positions/blocks for one state and any number of isolated questions.
  _layout(state, questions) {
    if (!Array.isArray(questions) || questions.length === 0) {
      throw new Error("at least one question is required");
    }
    let stateIds = this.tokenizer.encode(state);
    stateIds = stateIds.slice(0, this.config.state_max - 1);
    const ids = [this.special["<state>"], ...stateIds];
    const separate = Boolean(this.config.separate_positions);
    const positions = ids.map((_, index) => index);
    const blocks = ids.map(() => 0);
    const stateIndices = [];
    for (let index = 1; index < ids.length; index++) stateIndices.push(index);
    const slots = [];

    questions.forEach((question, index) => {
      const { tokens, optionOffsets, answerOffset } = this._questionTokens(question);
      const basePosition = separate ? 0 : this.config.p_q;
      if (basePosition + tokens.length > this.config.max_positions) {
        throw new Error("question positions exceed max_positions");
      }
      const base = ids.length;
      const block = index + 1;
      for (let offset = 0; offset < tokens.length; offset++) {
        ids.push(tokens[offset]);
        positions.push(basePosition + offset);
        blocks.push(block);
      }
      slots.push({
        task: question.task,
        block,
        answerIndex: base + answerOffset,
        optionIndices: optionOffsets.map((offset) => base + offset),
      });
    });

    return { ids, positions, blocks, stateIndices, stateIds, slots };
  }

  // Block-aware mask as explicit key lists: same block, plus state keys for
  // non-state queries. Matches numpy_runtime._block_mask exactly.
  _attentionKeys(blocks, jointBlock = null) {
    const byBlock = new Map();
    for (let i = 0; i < blocks.length; i++) {
      if (!byBlock.has(blocks[i])) byBlock.set(blocks[i], []);
      byBlock.get(blocks[i]).push(i);
    }
    const stateKeys = byBlock.get(0) ?? [];
    const jointKeys = jointBlock === null ? null : (byBlock.get(jointBlock) ?? []);
    const keys = new Array(blocks.length);
    for (let i = 0; i < blocks.length; i++) {
      const own = byBlock.get(blocks[i]) ?? [i];
      if (blocks[i] === 0) {
        keys[i] = jointKeys === null ? own : own.concat(jointKeys);
      } else {
        keys[i] = stateKeys.concat(own);
      }
    }
    return keys;
  }

  // ---------------------------------------------------------------- forward

  forward(ids, positions, blocks, jointBlock = null) {
    const cfg = this.config;
    const T = ids.length;
    const E = this.embedding;
    const H = this.hidden;
    const word = this.w("word.weight");
    const separate = Boolean(cfg.separate_positions);
    const position = separate ? null : this.w("position.weight");
    const statePosition = separate ? this.w("state_position.weight") : null;
    const questionPosition = separate ? this.w("question_position.weight") : null;
    const type0 = this.w("type0");

    let x = new Float32Array(T * E);
    for (let t = 0; t < T; t++) {
      const wordOffset = ids[t] * E;
      const table = separate ? (blocks[t] === 0 ? statePosition : questionPosition) : position;
      const positionOffset = positions[t] * E;
      const outOffset = t * E;
      for (let c = 0; c < E; c++) {
        x[outOffset + c] = word[wordOffset + c] + table[positionOffset + c] + type0[c];
      }
    }
    x = layerNorm(x, T, E, this.w("emb_norm.weight"), this.w("emb_norm.bias"), cfg.layer_norm_eps);
    x = linear(x, T, E, this.w("proj.weight"), this.w("proj.bias"), H);

    const keys = this._attentionKeys(blocks, jointBlock);
    const heads = this.heads;
    const dh = this.attentionHeadDim;
    const scale = 1 / Math.sqrt(dh);

    for (let index = 0; index < cfg.num_layers; index++) {
      const prefix = `blocks.${index}.`;
      const q = linear(x, T, H, this.w(`${prefix}q.weight`), this.w(`${prefix}q.bias`), H);
      const k = linear(x, T, H, this.w(`${prefix}k.weight`), this.w(`${prefix}k.bias`), H);
      const v = linear(x, T, H, this.w(`${prefix}v.weight`), this.w(`${prefix}v.bias`), H);

      const context = new Float32Array(T * H);
      const scores = new Float64Array(T);
      for (let i = 0; i < T; i++) {
        const allowed = keys[i];
        for (let h = 0; h < heads; h++) {
          const qOffset = i * H + h * dh;
          let max = -Infinity;
          for (let a = 0; a < allowed.length; a++) {
            const score = dot(q, qOffset, k, allowed[a] * H + h * dh, dh) * scale;
            scores[a] = score;
            if (score > max) max = score;
          }
          let sum = 0;
          for (let a = 0; a < allowed.length; a++) {
            const value = Math.exp(scores[a] - max);
            scores[a] = value;
            sum += value;
          }
          const outOffset = i * H + h * dh;
          for (let a = 0; a < allowed.length; a++) {
            const probability = scores[a] / sum;
            const valueOffset = allowed[a] * H + h * dh;
            for (let c = 0; c < dh; c++) {
              context[outOffset + c] += probability * v[valueOffset + c];
            }
          }
        }
      }

      let attention = linear(
        context, T, H, this.w(`${prefix}o.weight`), this.w(`${prefix}o.bias`), H,
      );
      for (let i = 0; i < T * H; i++) attention[i] += x[i];
      x = layerNorm(
        attention, T, H, this.w(`${prefix}ln1.weight`), this.w(`${prefix}ln1.bias`),
        cfg.layer_norm_eps,
      );

      let feed = linear(x, T, H, this.w(`${prefix}fc.weight`), this.w(`${prefix}fc.bias`), cfg.ff_size);
      for (let i = 0; i < feed.length; i++) feed[i] = gelu(feed[i]);
      let residual = linear(
        feed, T, cfg.ff_size, this.w(`${prefix}fc2.weight`), this.w(`${prefix}fc2.bias`), H,
      );
      for (let i = 0; i < T * H; i++) residual[i] += x[i];
      x = layerNorm(
        residual, T, H, this.w(`${prefix}ln2.weight`), this.w(`${prefix}ln2.bias`),
        cfg.layer_norm_eps,
      );
    }

    return layerNorm(
      x, T, H, this.w("head_norm.weight"), this.w("head_norm.bias"), cfg.head_norm_eps,
    );
  }

  // ------------------------------------------------------------------ heads

  _head(hidden, layout, slot, temperature, jointBlock = null) {
    const H = this.hidden;
    const answerOffset = slot.answerIndex * H;
    const answer = hidden.subarray(answerOffset, answerOffset + H);

    if (slot.task === "choice" || slot.task === "score") {
      const prefix = slot.task === "choice" ? "choice." : "score.";
      const queryWeight = this.w(`${prefix}question.weight`);
      const optionWeight = this.w(`${prefix}option.weight`);
      const query = linear(answer, 1, H, queryWeight, null, this.headDim);
      const optionRows = new Float32Array(slot.optionIndices.length * H);
      slot.optionIndices.forEach((index, row) => {
        optionRows.set(hidden.subarray(index * H, (index + 1) * H), row * H);
      });
      const options = linear(optionRows, slot.optionIndices.length, H, optionWeight, null, this.headDim);
      const scale = Math.exp(this.w(`${prefix}scale`)[0]);
      const logits = new Float64Array(slot.optionIndices.length);
      for (let j = 0; j < logits.length; j++) {
        logits[j] = scale * dot(query, 0, options, j * this.headDim, this.headDim) /
          Math.sqrt(this.headDim);
      }
      const probabilities = softmax(Array.from(logits, (value) => value / temperature));
      let entropy = 0;
      for (const probability of probabilities) {
        entropy -= probability * Math.log(Math.max(probability, 1e-12));
      }
      let pick = 0;
      for (let i = 1; i < probabilities.length; i++) {
        if (probabilities[i] > probabilities[pick]) pick = i;
      }
      const result = {
        type: slot.task,
        probabilities: Array.from(probabilities),
        pick,
        confidence: probabilities.length > 1 ? 1 - entropy / Math.log(probabilities.length) : 1,
      };
      if (slot.task === "score" && probabilities.length > 1) {
        let score = 0;
        for (let i = 0; i < probabilities.length; i++) {
          score += probabilities[i] * i / (probabilities.length - 1);
        }
        result.score = score;
      }
      return result;
    }

    if (slot.task === "noul") {
      const logit = dot(answer, 0, this.w("noul.proj.weight"), 0, H) +
        this.w("noul.proj.bias")[0];
      return { type: "noul", p: 1 / (1 + Math.exp(-logit / temperature)) };
    }

    return this._spanHead(hidden, layout, answer, temperature, jointBlock);
  }

  _spanHead(hidden, layout, answer, temperature, jointBlock = null) {
    const H = this.hidden;
    const stateIndices = layout.stateIndices;
    if (stateIndices.length === 0) {
      return { type: "span", tok: [0, -1], text: "", p_present: 0, p_span: 0 };
    }
    let stateRows = new Float32Array(stateIndices.length * H);
    stateIndices.forEach((index, row) => {
      stateRows.set(hidden.subarray(index * H, (index + 1) * H), row * H);
    });
    const count = stateIndices.length;

    // span_v2: let each state token attend to the question before pointing.
    if (this.config.span_v2 && jointBlock !== null) {
      const T = layout.ids.length;
      const query = linear(
        stateRows, count, H, this.w("span.cross_query.weight"), null, H,
      );
      const key = linear(hidden, T, H, this.w("span.cross_key.weight"), null, H);
      const value = linear(hidden, T, H, this.w("span.cross_value.weight"), null, H);
      const allowed = [];
      for (let t = 0; t < T; t++) if (layout.blocks[t] === jointBlock) allowed.push(t);
      if (allowed.length) {
        const scores = new Float64Array(allowed.length);
        const context = new Float32Array(count * H);
        const scale = 1 / Math.sqrt(H);
        for (let row = 0; row < count; row++) {
          let max = -Infinity;
          for (let a = 0; a < allowed.length; a++) {
            const score = dot(query, row * H, key, allowed[a] * H, H) * scale;
            scores[a] = score;
            if (score > max) max = score;
          }
          let sum = 0;
          for (let a = 0; a < allowed.length; a++) {
            const exponent = Math.exp(scores[a] - max);
            scores[a] = exponent;
            sum += exponent;
          }
          for (let a = 0; a < allowed.length; a++) {
            const probability = scores[a] / sum;
            const valueOffset = allowed[a] * H;
            const outOffset = row * H;
            for (let c = 0; c < H; c++) {
              context[outOffset + c] += probability * value[valueOffset + c];
            }
          }
        }
        const cross = linear(
          context, count, H, this.w("span.cross_out.weight"), null, H,
        );
        for (let i = 0; i < count * H; i++) cross[i] += stateRows[i];
        stateRows = layerNorm(
          cross, count, H, this.w("span.cross_norm.weight"),
          this.w("span.cross_norm.bias"), this.config.layer_norm_eps,
        );
      }
    }

    const startQuery = linear(answer, 1, H, this.w("span.start_question.weight"), null, this.headDim);
    const startKeys = linear(
      stateRows, count, H, this.w("span.start_key.weight"), null, this.headDim,
    );
    const nullLogit = dot(answer, 0, this.w("span.start_null.weight"), 0, H) +
      this.w("span.start_null.bias")[0];

    const startLogits = new Float64Array(count + 1);
    startLogits[0] = nullLogit;
    for (let t = 0; t < count; t++) {
      startLogits[t + 1] = dot(startQuery, 0, startKeys, t * this.headDim, this.headDim) /
        Math.sqrt(this.headDim);
    }
    const startProbabilities = softmax(Array.from(startLogits, (value) => value / temperature));
    let start = 0;
    for (let t = 1; t < count; t++) {
      if (startLogits[1 + t] > startLogits[1 + start]) start = t;
    }
    if (this.config.span_joint || this.config.span_null) {
      let best = -Infinity;
      for (let t = 0; t < count; t++) if (startLogits[1 + t] > best) best = startLogits[1 + t];
      if (startLogits[0] >= best) {
        return {
          type: "span",
          tok: [0, -1],
          text: "",
          p_present: 1 - startProbabilities[0],
          p_span: 0,
        };
      }
    }

    const endQuestion = linear(answer, 1, H, this.w("span.end_question.weight"), null, this.headDim);
    const endStart = linear(
      stateRows.subarray(start * H, (start + 1) * H), 1, H,
      this.w("span.end_start.weight"), null, this.headDim,
    );
    const endQuery = new Float32Array(this.headDim);
    for (let i = 0; i < this.headDim; i++) endQuery[i] = endQuestion[i] + endStart[i];
    const endKeys = linear(
      stateRows, count, H, this.w("span.end_key.weight"), null, this.headDim,
    );

    const valid = new Float64Array(count);
    for (let t = 0; t < count; t++) {
      valid[t] = t >= start && t < start + this.config.span_max
        ? dot(endKeys, t * this.headDim, endQuery, 0, this.headDim) / Math.sqrt(this.headDim)
        : -1e9;
    }
    const endProbabilities = softmax(Array.from(valid, (value) => value / temperature));
    let end = 0;
    for (let t = 1; t < count; t++) if (valid[t] > valid[end]) end = t;

    const text = this.tokenizer.decode(layout.stateIds.slice(start, end + 1));
    return {
      type: "span",
      tok: [start, end],
      text,
      p_present: 1 - startProbabilities[0],
      p_span: Math.exp(Math.log(startProbabilities[1 + start]) + Math.log(endProbabilities[end])),
    };
  }

  // ----------------------------------------------------------------- public

  // Answer several isolated questions about one state in one encoder pass.
  answer(state, questions) {
    if (typeof state !== "string") throw new TypeError("state must be a string");
    const hasSpan = questions.some((question) => question.task === "span");
    if (this.config.span_joint && hasSpan) {
      // Python answer() falls back to one joint pass per span question.
      return questions.map((question) => {
        const layout = this._layout(state, [question]);
        const jointBlock = question.task === "span" ? 1 : null;
        const hidden = this.forward(
          layout.ids, layout.positions, layout.blocks, jointBlock,
        );
        return this._head(
          hidden, layout, layout.slots[0],
          this.temperatures[question.task], jointBlock,
        );
      });
    }
    const layout = this._layout(state, questions);
    const hidden = this.forward(layout.ids, layout.positions, layout.blocks);
    return layout.slots.map((slot) =>
      this._head(
        hidden,
        layout,
        slot,
        this.temperatures[slot.task],
        slot.task === "span" ? slot.block : null,
      ),
    );
  }

  // Convenience: one state plus one question, same layout as answer().
  predict(state, question) {
    return this.answer(state, [question])[0];
  }
}

export default Decidora;
