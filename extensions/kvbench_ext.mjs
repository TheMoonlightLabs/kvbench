/**
 * kvbench_ext.mjs — Reusable Pi Extension for Frontier LLM KV-Cache VRAM & Roofline Sizing.
 * Registers a first-class `kvbench_vram` tool inside any Pi agent harness (zero dependencies).
 * Repo: https://github.com/TheMoonlightLabs/kvbench
 */

const GIB = 1024 ** 3;

const MODELS = {
  "llama-3.1-8b": { name: "Llama-3.1-8B", params_b: 8.03, layers: 32, kv_heads: 8, head_dim: 128, attn: "gqa" },
  "llama-3.3-70b": { name: "Llama-3.3-70B", params_b: 70.6, layers: 80, kv_heads: 8, head_dim: 128, attn: "gqa" },
  "qwen2.5-72b": { name: "Qwen2.5-72B", params_b: 72.7, layers: 80, kv_heads: 8, head_dim: 128, attn: "gqa" },
  "qwen3-32b": { name: "Qwen3-32B", params_b: 32.8, layers: 64, kv_heads: 8, head_dim: 128, attn: "gqa" },
  "deepseek-v3-671b": { name: "DeepSeek-V3-671B", params_b: 671.0, layers: 61, kv_heads: 128, head_dim: 128, attn: "mla", lora: 512, rope: 64 },
  "mistral-large-123b": { name: "Mistral-Large-123B", params_b: 123.0, layers: 88, kv_heads: 8, head_dim: 128, attn: "gqa" },
};

const GPUS = {
  "h100-80gb": { name: "NVIDIA H100 SXM 80GB", vram_gb: 80, bw_gb_s: 3350 },
  "h200-141gb": { name: "NVIDIA H200 SXM 141GB", vram_gb: 141, bw_gb_s: 4800 },
  "b200-192gb": { name: "NVIDIA B200 SXM 192GB", vram_gb: 192, bw_gb_s: 8000 },
  "rtx-4090-24gb": { name: "NVIDIA RTX 4090 24GB", vram_gb: 24, bw_gb_s: 1008 },
  "m4-max-128gb": { name: "Apple M4 Max 128GB", vram_gb: 128, bw_gb_s: 546 },
  "m5-ultra-256gb": { name: "Apple M5 Ultra 256GB", vram_gb: 256, bw_gb_s: 819 },
  "strix-halo-128gb": { name: "AMD Strix Halo 128GB", vram_gb: 128, bw_gb_s: 256 },
};

const WEIGHT_BPP = { bf16: 2.0, fp8: 1.0, int4: 0.5625 };
const KV_BITS = { bf16: 16.0, fp8: 8.0, k_fp8_v_int4: 6.0, int4: 4.0 };

export function computeKvVram({
  model = "llama-3.3-70b",
  gpu = "m5-ultra-256gb",
  seq_len = 32768,
  batch_size = 1,
  num_gpus = 1,
  weight_quant = "int4",
  kv_quant = "k_fp8_v_int4",
  local_bf16_window = 2048,
} = {}) {
  const m = MODELS[String(model).toLowerCase()];
  const g = GPUS[String(gpu).toLowerCase()];
  if (!m) throw new Error(`Unknown model '${model}'. Available: ${Object.keys(MODELS).join(", ")}`);
  if (!g) throw new Error(`Unknown gpu '${gpu}'. Available: ${Object.keys(GPUS).join(", ")}`);
  const wBpp = WEIGHT_BPP[String(weight_quant).toLowerCase()];
  const kvBits = KV_BITS[String(kv_quant).toLowerCase()];
  if (!wBpp) throw new Error(`Unsupported weight_quant '${weight_quant}'`);
  if (!kvBits) throw new Error(`Unsupported kv_quant '${kv_quant}'`);

  const sl = Math.max(1, Number(seq_len) || 32768);
  const bs = Math.max(1, Number(batch_size) || 1);
  const ng = Math.max(1, Number(num_gpus) || 1);
  const win = Math.min(sl, Math.max(0, Number(local_bf16_window) || 0));
  const elems = m.attn === "mla" ? m.layers * (m.lora + m.rope) : 2 * m.layers * m.kv_heads * m.head_dim;
  const effBits = m.attn === "mla" && kv_quant === "k_fp8_v_int4" ? 8.0 : kvBits;
  const kvBpt = (win * elems * 2.0 + (sl - win) * elems * (effBits / 8.0)) / sl;
  const bf16Bpt = elems * 2.0;

  const weightsGb = (m.params_b * 1e9 * wBpp) / GIB;
  const kvGb = (kvBpt * sl * bs * 1.04) / GIB;
  const bf16KvGb = (bf16Bpt * sl * bs * 1.04) / GIB;
  const totalGb = weightsGb + kvGb + 1.5 * ng;
  const availGb = g.vram_gb * ng;
  const decodeTokS = (g.bw_gb_s * ng * 0.72) / (weightsGb + kvGb);

  return {
    model: m.name,
    gpu: g.name,
    num_gpus: ng,
    seq_len: sl,
    batch_size: bs,
    weight_quant,
    kv_quant,
    weights_gb: Number(weightsGb.toFixed(2)),
    kv_cache_gb: Number(kvGb.toFixed(2)),
    kv_savings_vs_bf16_pct: Number(((1 - kvGb / bf16KvGb) * 100).toFixed(1)),
    total_vram_gb: Number(totalGb.toFixed(2)),
    available_vram_gb: availGb,
    fits_in_vram: availGb >= totalGb,
    est_decode_tok_s: Number(decodeTokS.toFixed(2)),
  };
}

export default function (pi) {
  pi.registerTool({
    name: "kvbench_vram",
    label: "KVBench VRAM & Roofline",
    description: "Compute exact Frontier LLM GQA/MLA KV-cache VRAM, asymmetric K=FP8/V=INT4 savings, and memory-bandwidth decode tok/s.",
    parameters: {
      type: "object",
      properties: {
        model: { type: "string", description: "Model key (e.g. llama-3.3-70b, deepseek-v3-671b, qwen3-32b)" },
        gpu: { type: "string", description: "GPU key (e.g. h100-80gb, m5-ultra-256gb, strix-halo-128gb, rtx-4090-24gb)" },
        seq_len: { type: "number", description: "Context length in tokens (default 32768)" },
        batch_size: { type: "number", description: "Concurrent sequences (default 1)" },
        num_gpus: { type: "number", description: "Number of GPUs (default 1)" },
        weight_quant: { type: "string", description: "bf16 | fp8 | int4 (default int4)" },
        kv_quant: { type: "string", description: "bf16 | fp8 | k_fp8_v_int4 | int4 (default k_fp8_v_int4)" },
      },
    },
    async execute(_toolCallId, params) {
      const res = computeKvVram(params || {});
      return {
        content: [{ type: "text", text: JSON.stringify(res, null, 2) }],
        details: res,
      };
    },
  });
}
