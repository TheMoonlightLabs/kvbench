import test from "node:test";
import assert from "node:assert/strict";
import { computeKvVram } from "../extensions/kvbench_ext.mjs";

test("Llama-3.3-70B INT4 + K=FP8/V=INT4 fits on Apple M5 Ultra 256GB with >55% KV savings", () => {
  const r = computeKvVram({
    model: "llama-3.3-70b",
    gpu: "m5-ultra-256gb",
    seq_len: 32768,
    weight_quant: "int4",
    kv_quant: "k_fp8_v_int4",
  });
  assert.equal(r.fits_in_vram, true);
  assert.ok(r.kv_savings_vs_bf16_pct > 55, `Expected >55% savings, got ${r.kv_savings_vs_bf16_pct}`);
  assert.ok(r.est_decode_tok_s > 10, `Expected >10 tok/s, got ${r.est_decode_tok_s}`);
});

test("DeepSeek-V3-671B MLA 128K FP8 fits on 8x H200 with ~49.2% KV savings", () => {
  const r = computeKvVram({
    model: "deepseek-v3-671b",
    gpu: "h200-141gb",
    num_gpus: 8,
    seq_len: 131072,
    weight_quant: "fp8",
    kv_quant: "fp8",
  });
  assert.equal(r.fits_in_vram, true);
  assert.ok(r.kv_cache_gb < 6, `Expected <6GB MLA KV, got ${r.kv_cache_gb}`);
  assert.ok(r.kv_savings_vs_bf16_pct > 48 && r.kv_savings_vs_bf16_pct < 51);
});

test("AMD Strix Halo 128GB roofline computes exact Llama-3.3-70B INT4 decode ceiling", () => {
  const r = computeKvVram({
    model: "llama-3.3-70b",
    gpu: "strix-halo-128gb",
    seq_len: 32768,
    weight_quant: "int4",
    kv_quant: "k_fp8_v_int4",
  });
  assert.equal(r.fits_in_vram, true);
  assert.ok(r.est_decode_tok_s > 4 && r.est_decode_tok_s < 5);
});

test("Rejects unknown model or gpu cleanly", () => {
  assert.throws(() => computeKvVram({ model: "nonexistent-model" }), /Unknown model/);
  assert.throws(() => computeKvVram({ gpu: "nonexistent-gpu" }), /Unknown gpu/);
});
