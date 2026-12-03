// Compare the JavaScript Guard port with golden outputs from guard_conformance.py.
//   python ports/js/guard_conformance.py --out golden_guard.json
//   node ports/js/guard_conformance.mjs golden_guard.json
import { readFile } from "node:fs/promises";
import { Guard, splitChunks, textFeatures } from "./guard.mjs";

const TOLERANCE = 1e-4;
const goldenPath = process.argv[2];
if (!goldenPath) {
  console.error("usage: node guard_conformance.mjs golden_guard.json");
  process.exit(2);
}

const golden = JSON.parse(await readFile(goldenPath, "utf8"));
const started = performance.now();
const guard = await Guard.load(golden.bundle);
console.log(
  `loaded guard in ${(performance.now() - started).toFixed(0)} ms: ` +
  `buckets=${guard.buckets} max_chars=${guard.maxChars} chunk=${guard.chunkChars}/${guard.chunkStride}`,
);

let failures = 0;
let worstLogit = 0;
let worstP = 0;
let exactFeatures = 0;

for (const [index, example] of golden.examples.entries()) {
  const label = `#${index} (${example.chars} chars) ${JSON.stringify(example.text.slice(0, 40))}`;
  const problems = [];
  const features = textFeatures(example.text, golden.max_chars);
  if (features.length !== example.feature_count) {
    problems.push(`feature count ${features.length} != ${example.feature_count}`);
  } else {
    const mismatch = features.findIndex((value, position) => value !== example.features[position]);
    if (mismatch >= 0) {
      problems.push(
        `feature ${mismatch}: ${JSON.stringify(features[mismatch])} != ` +
        `${JSON.stringify(example.features[mismatch])}`,
      );
    } else {
      exactFeatures++;
    }
  }

  const logitPlain = guard.logit(example.text);
  const logit = guard.logitChunked(example.text);
  const plainGap = Math.abs(logitPlain - example.logit_plain);
  const chunkGap = Math.abs(logit - example.logit);
  worstLogit = Math.max(worstLogit, plainGap, chunkGap);
  if (plainGap > TOLERANCE) problems.push(`plain logit gap ${plainGap.toExponential(2)}`);
  if (chunkGap > TOLERANCE) problems.push(`chunked logit gap ${chunkGap.toExponential(2)}`);
  const windows = splitChunks(example.text, guard.chunkChars, guard.chunkStride).length;
  if (windows !== example.windows) problems.push(`windows ${windows} != ${example.windows}`);

  for (const [language, expected] of Object.entries(example.calibration)) {
    const got = guard.predict(example.text, { lang: language });
    const gaps = {
      p: Math.abs(got.p - expected.p),
      p_raw: Math.abs(got.p_raw - expected.p_raw),
      threshold: Math.abs(got.threshold - expected.threshold),
      temperature: Math.abs(got.temperature - expected.temperature),
    };
    for (const [name, gap] of Object.entries(gaps)) {
      worstP = Math.max(worstP, gap);
      if (gap > TOLERANCE) problems.push(`${language}.${name} gap ${gap.toExponential(2)}`);
    }
    if (got.decision !== expected.decision) {
      problems.push(`${language} decision ${got.decision} != ${expected.decision}`);
    }
    if (got.source !== expected.source) {
      problems.push(`${language} source ${got.source} != ${expected.source}`);
    }
    if (got.lang !== expected.lang) {
      problems.push(`${language} lang ${got.lang} != ${expected.lang}`);
    }
    if (got.chars !== example.chars) problems.push(`${language} chars ${got.chars} != ${example.chars}`);
    if (got.words !== example.words) problems.push(`${language} words ${got.words} != ${example.words}`);
    if (got.windows !== example.windows) problems.push(`${language} windows ${got.windows} != ${example.windows}`);
  }

  if (problems.length) {
    failures++;
    console.log(`FAIL ${label}: ${problems.slice(0, 6).join("; ")}`);
  }
}

console.log(`exact feature lists ${exactFeatures}/${golden.examples.length}`);
console.log(`worst logit gap ${worstLogit.toExponential(3)}`);
console.log(`worst probability gap ${worstP.toExponential(3)}`);
if (failures || exactFeatures !== golden.examples.length) {
  console.log(`FAIL (${failures} examples)`);
  process.exitCode = 1;
} else {
  console.log("PASS");
}
