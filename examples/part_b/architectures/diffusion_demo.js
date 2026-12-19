// 图 2.19-2。用 diffusion.py 的 100 步日程，直接比较同一张图在不同下标处的边缘样本。
(() => {
  const figure = document.getElementById("diffusion-example");
  const image = figure.querySelector("img");
  const canvas = figure.querySelector("canvas");
  const controls = figure.querySelector(".noise-controls");
  const buttons = controls.querySelectorAll("button");
  const output = controls.querySelector("output");

  function start() {
    if (!image.naturalWidth) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const { width, height } = canvas;
    ctx.drawImage(image, 0, 0, width, height);
    let pixels;
    try {
      pixels = ctx.getImageData(0, 0, width, height);
    } catch (error) {
      // 一些浏览器限制 file:// 下的像素读取，保留原图和静态说明。
      if (error.name === "SecurityError") return;
      throw error;
    }

    // Box–Muller。仅抽一次噪声，切换时刻时保持同一份 ε，便于比较。
    const noise = new Float32Array(pixels.data.length);
    for (let i = 0; i < noise.length; i += 2) {
      const radius = Math.sqrt(-2 * Math.log(1 - Math.random()));
      const angle = 2 * Math.PI * Math.random();
      noise[i] = radius * Math.cos(angle);
      noise[i + 1] = radius * Math.sin(angle);
    }

    function show(button) {
      const t = Number(button.value);
      let cumulative = 1;
      for (let i = 0; i <= t; i++) {
        const beta = 0.001 + (0.2 - 0.001) * i / 99;
        cumulative *= 1 - beta;
      }
      const signal = Math.sqrt(cumulative);
      const sigma = Math.sqrt(1 - cumulative);
      const sample = ctx.createImageData(width, height);
      for (let i = 0; i < pixels.data.length; i++) {
        if (i % 4 === 3) {
          sample.data[i] = 255;
          continue;
        }
        // RGB 先映射到 [-1, 1]。只在显示时由 Uint8ClampedArray 裁剪到 [0, 255]。
        const x0 = pixels.data[i] / 127.5 - 1;
        const xt = signal * x0 + sigma * noise[i];
        sample.data[i] = (xt + 1) * 127.5;
      }
      ctx.putImageData(sample, 0, 0);
      buttons.forEach(b => b.setAttribute("aria-pressed", String(b === button)));
      output.textContent = "原图系数 " + signal.toFixed(3) + "　噪声系数 " + sigma.toFixed(3);
    }

    buttons.forEach(button => button.addEventListener("click", () => show(button)));
    show(buttons[0]);
    image.parentElement.classList.add("illustration-pair");
    canvas.hidden = controls.hidden = false;
  }

  if (image.complete) start();
  else image.addEventListener("load", start, { once: true });
})();
