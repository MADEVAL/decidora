//! Minimal Decidora int8 `noul` runtime for the cross-engine e2e benchmark.
//!
//! Supported: `separate_positions`, `state_max`, 12 encoder blocks, noul head.
//! Not supported: choice/score heads, span_v2/span_joint. The benchmark only
//! sends noul cases, so this keeps the port small and the comparison honest.

use std::collections::HashMap;
use std::env;
use std::fs;
use std::time::Instant;

use serde_json::Value;
use tokenizers::Tokenizer;

#[derive(Clone)]
struct Tensor {
    data: Vec<f32>,
    rows: usize,
    cols: usize,
}

impl Tensor {
    fn row(&self, index: usize) -> &[f32] {
        &self.data[index * self.cols..(index + 1) * self.cols]
    }
}

fn read_f32(bytes: &[u8], offset: usize) -> f32 {
    f32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}

fn load_tensor(meta: &Value, bin: &[u8], name: &str) -> Result<Tensor, String> {
    let tensors = meta["tensors"].as_array().ok_or("meta.tensors missing")?;
    let entry = tensors
        .iter()
        .find(|item| item["name"].as_str() == Some(name))
        .ok_or_else(|| format!("tensor {name} not found"))?;
    let shape: Vec<usize> = entry["shape"]
        .as_array()
        .ok_or("shape missing")?
        .iter()
        .map(|value| value.as_u64().unwrap() as usize)
        .collect();
    let dtype = entry["dtype"].as_str().ok_or("dtype missing")?;
    let offset = entry["offset"].as_u64().ok_or("offset missing")? as usize;
    match dtype {
        "f32" => {
            let count = shape.iter().product::<usize>();
            let mut data = Vec::with_capacity(count);
            for index in 0..count {
                data.push(read_f32(bin, offset + index * 4));
            }
            let cols = *shape.last().unwrap_or(&1);
            Ok(Tensor {
                data,
                rows: count / cols.max(1),
                cols,
            })
        }
        "int8" => {
            let rows = shape[0];
            let cols = shape[1];
            let scale_offset = entry["scale_offset"]
                .as_u64()
                .ok_or("scale_offset missing")? as usize;
            let mut data = Vec::with_capacity(rows * cols);
            for row in 0..rows {
                let scale = read_f32(bin, scale_offset + row * 4);
                for col in 0..cols {
                    let value = bin[offset + row * cols + col] as i8 as f32;
                    data.push(value * scale);
                }
            }
            Ok(Tensor { data, rows, cols })
        }
        other => Err(format!("unsupported dtype {other}")),
    }
}

fn linear(x: &[f32], length: usize, weight: &Tensor, bias: &Tensor) -> Vec<f32> {
    let mut out = vec![0.0f32; length * weight.rows];
    unsafe {
        matrixmultiply::sgemm(
            length,
            weight.cols,
            weight.rows,
            1.0,
            x.as_ptr(),
            weight.cols as isize,
            1,
            weight.data.as_ptr(),
            1,
            weight.cols as isize,
            0.0,
            out.as_mut_ptr(),
            weight.rows as isize,
            1,
        );
    }
    for t in 0..length {
        for o in 0..weight.rows {
            out[t * weight.rows + o] += bias.data[o];
        }
    }
    out
}

fn layer_norm(
    x: &mut [f32],
    length: usize,
    width: usize,
    weight: &Tensor,
    bias: &Tensor,
    eps: f32,
) {
    for t in 0..length {
        let base = t * width;
        let mut mean = 0.0f32;
        for i in 0..width {
            mean += x[base + i];
        }
        mean /= width as f32;
        let mut variance = 0.0f32;
        for i in 0..width {
            let diff = x[base + i] - mean;
            variance += diff * diff;
        }
        variance /= width as f32;
        let denom = (variance + eps).sqrt();
        for i in 0..width {
            x[base + i] = (x[base + i] - mean) / denom * weight.data[i] + bias.data[i];
        }
    }
}

fn gelu(value: f32) -> f32 {
    let scaled = value * 0.70710678;
    let absolute = scaled.abs();
    let t = 1.0 / (1.0 + 0.3275911 * absolute);
    let poly = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
        + 0.254829592)
        * t;
    let erf = scaled.signum() * (1.0 - poly * (-absolute * absolute).exp());
    0.5 * value * (1.0 + erf)
}

fn softmax_row(values: &mut [f32]) {
    let mut max = f32::NEG_INFINITY;
    for value in values.iter() {
        if *value > max {
            max = *value;
        }
    }
    let mut total = 0.0f32;
    for value in values.iter_mut() {
        *value = (*value - max).exp();
        total += *value;
    }
    for value in values.iter_mut() {
        *value /= total;
    }
}

struct Model {
    tensors: HashMap<String, Tensor>,
    hidden: usize,
    heads: usize,
    head_dim: usize,
    layers: usize,
    state_max: usize,
    eps: f32,
    head_eps: f32,
    tokenizer: Tokenizer,
    special: HashMap<String, usize>,
    noul_temp: f32,
}

impl Model {
    fn load(bundle: &str) -> Result<Self, String> {
        let meta: Value = serde_json::from_slice(
            &fs::read(format!("{bundle}/meta.json")).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
        let bin = fs::read(format!("{bundle}/model.bin")).map_err(|e| e.to_string())?;
        let tokenizer =
            Tokenizer::from_file(format!("{bundle}/tokenizer.json")).map_err(|e| e.to_string())?;
        let cfg = &meta["config"];
        let hidden = cfg["hidden_size"].as_u64().unwrap() as usize;
        let layers = cfg["num_layers"].as_u64().unwrap() as usize;
        let heads = cfg["num_heads"].as_u64().unwrap() as usize;
        let state_max = cfg["state_max"].as_u64().unwrap() as usize;
        let eps = cfg["layer_norm_eps"].as_f64().unwrap_or(1e-12) as f32;
        let head_eps = cfg["head_norm_eps"].as_f64().unwrap_or(1e-5) as f32;

        let mut names = vec![
            "word.weight".to_string(),
            "state_position.weight".to_string(),
            "question_position.weight".to_string(),
            "type0".to_string(),
            "emb_norm.weight".to_string(),
            "emb_norm.bias".to_string(),
            "proj.weight".to_string(),
            "proj.bias".to_string(),
            "head_norm.weight".to_string(),
            "head_norm.bias".to_string(),
            "noul.proj.weight".to_string(),
            "noul.proj.bias".to_string(),
        ];
        for layer in 0..layers {
            for part in ["q", "k", "v", "o", "ln1", "ln2", "fc", "fc2"] {
                names.push(format!("blocks.{layer}.{part}.weight"));
                names.push(format!("blocks.{layer}.{part}.bias"));
            }
        }
        let mut tensors = HashMap::new();
        for name in names {
            tensors.insert(name.clone(), load_tensor(&meta, &bin, &name)?);
        }

        let mut special = HashMap::new();
        for name in ["<state>", "<noul>", "<ans>"] {
            let id = tokenizer
                .token_to_id(name)
                .ok_or_else(|| format!("tokenizer missing {name}"))? as usize;
            special.insert(name.to_string(), id);
        }
        let temperatures: Value = serde_json::from_slice(
            &fs::read(format!("{bundle}/temperatures.json")).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
        let noul_temp = temperatures["noul"].as_f64().unwrap_or(1.0) as f32;

        Ok(Self {
            tensors,
            hidden,
            heads,
            head_dim: hidden / heads,
            layers,
            state_max,
            eps,
            head_eps,
            tokenizer,
            special,
            noul_temp,
        })
    }

    fn tensor(&self, name: &str) -> &Tensor {
        self.tensors.get(name).unwrap()
    }

    fn forward(&self, ids: &[usize], positions: &[usize], blocks: &[usize]) -> Vec<f32> {
        let length = ids.len();
        let hidden = self.hidden;
        let emb = self.tensor("word.weight").cols;
        let mut x = vec![0.0f32; length * emb];
        let word = self.tensor("word.weight");
        let type0 = self.tensor("type0");
        for t in 0..length {
            let state_row = self.tensor("state_position.weight").row(positions[t]);
            let question_row = self.tensor("question_position.weight").row(positions[t]);
            let row = if blocks[t] == 0 {
                state_row
            } else {
                question_row
            };
            let word_row = word.row(ids[t]);
            for c in 0..emb {
                x[t * emb + c] = word_row[c] + row[c] + type0.data[c];
            }
        }
        layer_norm(
            &mut x,
            length,
            emb,
            self.tensor("emb_norm.weight"),
            self.tensor("emb_norm.bias"),
            self.eps,
        );
        let mut x = linear(
            &x,
            length,
            self.tensor("proj.weight"),
            self.tensor("proj.bias"),
        );

        let heads = self.heads;
        let dh = self.head_dim;
        for layer in 0..self.layers {
            let prefix = format!("blocks.{layer}.");
            let q = linear(
                &x,
                length,
                self.tensor(&format!("{prefix}q.weight")),
                self.tensor(&format!("{prefix}q.bias")),
            );
            let k = linear(
                &x,
                length,
                self.tensor(&format!("{prefix}k.weight")),
                self.tensor(&format!("{prefix}k.bias")),
            );
            let v = linear(
                &x,
                length,
                self.tensor(&format!("{prefix}v.weight")),
                self.tensor(&format!("{prefix}v.bias")),
            );

            let mut context = vec![0.0f32; length * hidden];
            let scale = 1.0 / (dh as f32).sqrt();
            for head in 0..heads {
                let offset = head * dh;
                let mut scores = vec![0.0f32; length * length];
                for t in 0..length {
                    for s in 0..length {
                        let allowed = blocks[t] == blocks[s] || (blocks[t] != 0 && blocks[s] == 0);
                        if !allowed {
                            scores[t * length + s] = f32::NEG_INFINITY;
                            continue;
                        }
                        let mut sum = 0.0f32;
                        for d in 0..dh {
                            sum += q[t * hidden + offset + d] * k[s * hidden + offset + d];
                        }
                        scores[t * length + s] = sum * scale;
                    }
                    softmax_row(&mut scores[t * length..(t + 1) * length]);
                }
                for t in 0..length {
                    for s in 0..length {
                        let weight = scores[t * length + s];
                        if weight == 0.0 {
                            continue;
                        }
                        for d in 0..dh {
                            context[t * hidden + offset + d] += weight * v[s * hidden + offset + d];
                        }
                    }
                }
            }
            let projected = linear(
                &context,
                length,
                self.tensor(&format!("{prefix}o.weight")),
                self.tensor(&format!("{prefix}o.bias")),
            );
            for i in 0..x.len() {
                x[i] += projected[i];
            }
            layer_norm(
                &mut x,
                length,
                hidden,
                self.tensor(&format!("{prefix}ln1.weight")),
                self.tensor(&format!("{prefix}ln1.bias")),
                self.eps,
            );
            let mut feed = linear(
                &x,
                length,
                self.tensor(&format!("{prefix}fc.weight")),
                self.tensor(&format!("{prefix}fc.bias")),
            );
            for value in feed.iter_mut() {
                *value = gelu(*value);
            }
            let feed = linear(
                &feed,
                length,
                self.tensor(&format!("{prefix}fc2.weight")),
                self.tensor(&format!("{prefix}fc2.bias")),
            );
            for i in 0..x.len() {
                x[i] += feed[i];
            }
            layer_norm(
                &mut x,
                length,
                hidden,
                self.tensor(&format!("{prefix}ln2.weight")),
                self.tensor(&format!("{prefix}ln2.bias")),
                self.eps,
            );
        }
        layer_norm(
            &mut x,
            length,
            hidden,
            self.tensor("head_norm.weight"),
            self.tensor("head_norm.bias"),
            self.head_eps,
        );
        x
    }

    fn predict_noul(&self, state: &str, question: &str) -> Result<f32, String> {
        let state_ids = self
            .tokenizer
            .encode(state, true)
            .map_err(|e| e.to_string())?
            .get_ids()
            .to_vec();
        let question_ids = self
            .tokenizer
            .encode(question, true)
            .map_err(|e| e.to_string())?
            .get_ids()
            .to_vec();
        let state_ids = &state_ids[..state_ids.len().min(self.state_max - 1)];

        let mut ids = vec![self.special["<state>"]];
        ids.extend(state_ids.iter().map(|id| *id as usize));
        let mut positions: Vec<usize> = (0..ids.len()).collect();
        let mut blocks = vec![0usize; ids.len()];
        ids.push(self.special["<noul>"]);
        positions.push(0);
        blocks.push(1);
        for (offset, id) in question_ids.iter().enumerate() {
            ids.push(*id as usize);
            positions.push(offset + 1);
            blocks.push(1);
        }
        ids.push(self.special["<ans>"]);
        positions.push(question_ids.len() + 1);
        blocks.push(1);

        let hidden = self.forward(&ids, &positions, &blocks);
        let answer = (ids.len() - 1) * self.hidden;
        let noul_weight = self.tensor("noul.proj.weight");
        let mut logit = self.tensor("noul.proj.bias").data[0];
        for i in 0..self.hidden {
            logit += hidden[answer + i] * noul_weight.data[i];
        }
        Ok(1.0 / (1.0 + (-logit / self.noul_temp).exp()))
    }
}

fn main() -> Result<(), String> {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        return Err("usage: decidora-e2e <bundle> <cases.jsonl> [iters]".to_string());
    }
    let bundle = &args[1];
    let cases_path = &args[2];
    let iters: usize = args
        .get(3)
        .and_then(|value| value.parse().ok())
        .unwrap_or(20);
    let model = Model::load(bundle)?;
    let cases_text = fs::read_to_string(cases_path).map_err(|e| e.to_string())?;
    let cases: Vec<Value> = cases_text
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    for case in cases {
        let state = case["state"].as_str().unwrap_or("");
        let question = case["text"].as_str().unwrap_or("This message is spam.");
        let _ = model.predict_noul(state, question)?;
        let mut times = Vec::with_capacity(iters);
        let mut probability = 0.0f32;
        for _ in 0..iters {
            let started = Instant::now();
            probability = model.predict_noul(state, question)?;
            times.push(started.elapsed().as_secs_f64() * 1000.0);
        }
        let payload = serde_json::json!({"p": probability, "ms": times});
        println!("{}", payload);
    }
    Ok(())
}
