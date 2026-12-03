// Rebuild demo/tools/cases.json from public/app.js samples and defaults.
// Usage: node demo/tools/extract_cases.cjs
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const here = __dirname;
const appPath = path.join(here, "..", "public", "app.js");
const outPath = path.join(here, "cases.json");
const text = fs.readFileSync(appPath, "utf8");

const samplesText = text.match(/const SAMPLES = (\[[\s\S]*?\n\]);/);
if (!samplesText) {
  throw new Error("SAMPLES not found in app.js");
}

const samples = vm.runInNewContext("(" + samplesText[1] + ")");
const cases = [];
const seen = new Set();

function add(id, state, question) {
  const key = JSON.stringify([state, question.type, question.text, question.options]);
  if (seen.has(key)) return;
  seen.add(key);
  cases.push({ id, state, question });
}

function options(value) {
  return value ? value.split("\n").map((line) => line.trim()).filter(Boolean) : [];
}

for (const sample of samples) {
  add(sample.id, sample.state, {
    type: sample.task,
    text: sample.question,
    options: options(sample.options),
  });
}

fs.writeFileSync(outPath, JSON.stringify(cases, null, 2) + "\n");
console.log(`wrote ${cases.length} cases to ${outPath}`);
