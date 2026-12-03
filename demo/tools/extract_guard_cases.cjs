// Rebuild demo/tools/guard_cases.json from public/guard-app.js samples.
// Usage: node demo/tools/extract_guard_cases.cjs
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const here = __dirname;
const appPath = path.join(here, "..", "public", "guard-app.js");
const outPath = path.join(here, "guard_cases.json");
const text = fs.readFileSync(appPath, "utf8");

const samplesText = text.match(/const SAMPLES = (\[[\s\S]*?\n\]);/);
if (!samplesText) {
  throw new Error("SAMPLES not found in guard-app.js");
}

const samples = vm.runInNewContext("(" + samplesText[1] + ")");
const cases = samples.map((sample, index) => ({
  id: sample.id || `guard-${index + 1}`,
  lang: sample.lang,
  text: sample.text,
}));

fs.writeFileSync(outPath, JSON.stringify(cases, null, 2) + "\n");
console.log(`wrote ${cases.length} cases to ${outPath}`);
