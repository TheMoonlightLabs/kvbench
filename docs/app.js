(() => {
  const MODELS = {
    "llama3-70b": { layers: 80, kvHeads: 8, headDim: 128, mlaFactor: 1.0 },
    "qwen25-72b": { layers: 80, kvHeads: 8, headDim: 128, mlaFactor: 1.0 },
    "deepseek-v3": { layers: 61, kvHeads: 1, headDim: 576, mlaFactor: 0.14 },
    "llama3-8b":  { layers: 32, kvHeads: 8, headDim: 128, mlaFactor: 1.0 }
  };
  const QUANT = { bf16: 2.0, fp8: 1.0, asym: 0.75, int4: 0.5 };
  const GPUS = { h100: 3350, a100: 2040, "4090": 1010 }; // GB/s

  const modelEl = document.getElementById("model-select");
  const ctxEl = document.getElementById("ctx-slider");
  const batchEl = document.getElementById("batch-slider");
  const quantEl = document.getElementById("quant-select");
  const gpuEl = document.getElementById("gpu-select");
  const canvas = document.getElementById("roof-canvas");
  const ctx = canvas.getContext("2d");

  [modelEl, ctxEl, batchEl, quantEl, gpuEl].forEach((el) => el.addEventListener("input", update));

  function calcVramGB(m, seqLen, batch, bytesPerElem) {
    // 2 (K+V) * layers * kvHeads * headDim * seqLen * batch * bytes * mlaFactor
    const bytes = 2 * m.layers * m.kvHeads * m.headDim * seqLen * batch * bytesPerElem * m.mlaFactor;
    return bytes / (1024 ** 3);
  }

  function update() {
    const m = MODELS[modelEl.value];
    const seqLen = Number(ctxEl.value);
    const batch = Number(batchEl.value);
    const qBytes = QUANT[quantEl.value];
    const bw = GPUS[gpuEl.value];

    document.getElementById("ctx-val").textContent = seqLen.toLocaleString();
    document.getElementById("batch-val").textContent = batch;

    const vram = calcVramGB(m, seqLen, batch, qBytes);
    const bf16Vram = calcVramGB(m, seqLen, batch, 2.0);
    const savings = ((1 - vram / bf16Vram) * 100).toFixed(0);
    const tpotMs = ((vram / bw) * 1000).toFixed(1);

    document.getElementById("kpi-vram").textContent = `${vram.toFixed(1)} GB`;
    document.getElementById("kpi-save").textContent = `${savings}%`;
    document.getElementById("kpi-tpot").textContent = `${tpotMs} ms`;

    drawChart(m, batch, qBytes);
  }

  function drawChart(m, batch, qBytes) {
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    ctx.strokeStyle = "rgba(148,163,184,0.12)";
    for (let y = 40; y < h - 30; y += 50) {
      ctx.beginPath(); ctx.moveTo(45, y); ctx.lineTo(w - 20, y); ctx.stroke();
    }

    const maxVram = Math.max(80, calcVramGB(m, 131072, batch, 2.0));
    const curves = [
      { label: "BF16", bytes: 2.0, color: "#94a3b8" },
      { label: "FP8", bytes: 1.0, color: "#38bdf8" },
      { label: "Asym K=FP8/V=INT4", bytes: 0.75, color: "#34d399" }
    ];

    curves.forEach((c) => {
      ctx.strokeStyle = c.color;
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      for (let i = 0; i <= 32; i++) {
        const s = 4096 + (i / 32) * (131072 - 4096);
        const v = calcVramGB(m, s, batch, c.bytes);
        const px = 45 + (i / 32) * (w - 65);
        const py = h - 30 - (v / maxVram) * (h - 60);
        i === 0 ? ctx.moveTo(px, py) : ctx.lineTo(px, py);
      }
      ctx.stroke();
    });

    ctx.fillStyle = "#94a3b8";
    ctx.font = "11px monospace";
    ctx.fillText("0 GB", 8, h - 28);
    ctx.fillText(`${Math.round(maxVram)} GB`, 4, 24);
    ctx.fillText("4K", 45, h - 10);
    ctx.fillText("128K", w - 45, h - 10);
  }

  update();
})();
