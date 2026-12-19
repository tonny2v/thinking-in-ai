// 图 2.19-2、7.9-1a。两个实验共用日程、原图与同一份 ε。
const fs = require("node:fs");
const path = require("node:path");
const sharp = require("sharp");
const file = name => path.join(__dirname, "../../../figures", name);

// 与 architectures/diffusion.py 一样，数组下标 0 已经加过一次噪声。
let cumulative = 1;
const schedule = Array.from({ length: 100 }, (_, t) => {
  cumulative *= 1 - (0.001 + (0.2 - 0.001) * t / 99);
  return { signal: Math.sqrt(cumulative), noise: Math.sqrt(1 - cumulative) };
});
const steps = [10, 50, 99];

// 固定种子，用 Box–Muller 生成各通道的标准正态样本。
function gaussian(size) {
  let seed = 7;
  function uniform() {
    seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
    return seed / 2 ** 32;
  }
  const epsilon = new Float32Array(size);
  for (let i = 0; i < size; i += 2) {
    const radius = Math.sqrt(-2 * Math.log(1 - uniform()));
    const angle = 2 * Math.PI * uniform();
    epsilon[i] = radius * Math.cos(angle);
    epsilon[i + 1] = radius * Math.sin(angle);
  }
  return epsilon;
}

// 在真实噪声上人为叠加一个局部偏差，各时刻、各颜色通道完全相同。
// 用浮点 x_t 反解，绝不能从已经裁剪、量化的 ch46-t*.png 反推。
async function reconstruct(pixels, epsilon, raw, t) {
  const { signal, noise } = schedule[t];
  const gain = noise / signal;
  const image = new Uint8ClampedArray(pixels.length);
  const heat = new Uint8ClampedArray(pixels.length);
  let peak = 0;
  for (let i = 0; i < pixels.length; i += 3) {
    const x = (i / 3) % raw.width;
    const y = Math.floor(i / 3 / raw.width);
    const bias = 0.1 * Math.exp(-((x - 148) ** 2 + (y - 28) ** 2) / 200);
    let error = 0;
    for (let c = 0; c < 3; c++) {
      const x0 = pixels[i + c] / 127.5 - 1;
      const xt = signal * x0 + noise * epsilon[i + c];
      const estimate = (xt - noise * (epsilon[i + c] + bias)) / signal;
      if (Math.abs(estimate - x0 + gain * bias) > 1e-10) {
        throw new Error("误差换算不一致");
      }
      error += Math.abs(estimate - x0) / 3;
      image[i + c] = 127.5 * (estimate + 1);
    }
    peak = Math.max(peak, error);
    // 绝对误差统一按 0 至 1 线性映射，超过 1 的区域使用端点色。
    const a = Math.min(1, error);
    heat[i] = 22 + a * 233;
    heat[i + 1] = 48 + a * 152;
    heat[i + 2] = 73 - a * 13;
  }
  await sharp(image, { raw }).png().toFile(file(`ch72-estimate-${t}.png`));
  await sharp(heat, { raw }).extract({ left: 116, top: 2, width: 64, height: 52 })
    .png().toFile(file(`ch72-error-${t}.png`));
  console.log(`t = ${t}   误差放大倍数 ${gain.toFixed(2)}   峰值 ${peak.toFixed(3)}`);
}

async function samples() {
  const raw = { width: 224, height: 224, channels: 3 };
  const pixels = await sharp(file("ch15-tabby.webp")).resize(224, 224)
    .removeAlpha().raw().toBuffer();
  const epsilon = gaussian(pixels.length);
  async function save(name, signal, noise) {
    const out = new Uint8ClampedArray(pixels.length);
    for (let i = 0; i < pixels.length; i++) {
      const x0 = pixels[i] / 127.5 - 1;
      // 仅在显示时裁剪，计算时保留 ε 的完整取值范围。
      out[i] = 127.5 * (1 + signal * x0 + noise * epsilon[i]);
    }
    await sharp(out, { raw }).png().toFile(file(`ch46-${name}.png`));
  }
  await save("epsilon", 0, 1);
  await save("clean", 1, 0);
  for (const t of steps) {
    const { signal, noise } = schedule[t];
    await save(`t${t}`, signal, noise);
    await reconstruct(pixels, epsilon, raw, t);
    console.log(`t = ${t}   ${signal.toFixed(3)} / ${noise.toFixed(3)}`);
  }
}

function plot() {
  const x = t => (36 + 306 * t / 99).toFixed(1);
  const y = v => (170 - 124 * v).toFixed(1);
  function curve(key, color, style) {
    const points = schedule.map((s, t) => `${x(t)},${y(s[key])}`).join(" ");
    const markers = steps.map(t =>
      `<circle cx="${x(t)}" cy="${y(schedule[t][key])}" r="3.5"/>`
    ).join("");
    return `<g stroke="${color}" fill="white" stroke-width="2">
    <polyline points="${points}" fill="none" ${style}/>
    ${markers}
  </g>`;
  }
  const ticks = steps.map(t => `<path d="M${x(t)} 46V170" stroke="#ddd" stroke-dasharray="3 3"/><text x="${x(t)}" y="193">${t}</text>`).join("\n    ");
  fs.writeFileSync(file("ch46-coefficients.svg"), `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 360 204" font-family="PingFang SC, Noto Sans CJK SC, Microsoft YaHei, sans-serif" font-size="14" fill="#222">
  <title>加噪系数随代码下标 t 的变化</title>
  <path d="M42 17H72" stroke="#0072B2" stroke-width="2"/>
  <text x="79" y="22">原图系数</text>
  <path d="M205 17H235" stroke="#D55E00" stroke-width="2" stroke-dasharray="6 4"/>
  <text x="242" y="22">噪声系数</text>
  <path d="M36 46H342M36 108H342M36 170H342" stroke="#e5e5e5"/>
  <path d="M36 46V170H342" fill="none" stroke="#666"/>
  <g text-anchor="end"><text x="29" y="51">1</text><text x="29" y="113">0.5</text><text x="29" y="175">0</text></g>
  <g text-anchor="middle">
    <text x="36" y="193">0</text>
    ${ticks}
  </g>
  ${curve("signal", "#0072B2", "")}
  ${curve("noise", "#D55E00", 'stroke-dasharray="6 4"')}
</svg>\n`);
}

samples().then(plot);
