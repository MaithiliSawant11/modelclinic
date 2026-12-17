// Draw a twisted torus in perspective with a moving band of light.
(() => {
  const canvas = document.getElementById("mc-orbit");
  if (!canvas || canvas.dataset.ready) return;
  canvas.dataset.ready = "1";
  const ctx = canvas.getContext("2d");
  const hero = canvas.closest(".mc-hero");
  const toggle = hero.querySelector("button");
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  let paused = reduced.matches;
  try {
    paused = reduced.matches || localStorage.getItem("mc-pause") === "yes";
  } catch {}
  let w, h, frame, time = 0, last = 0, dx = 0, dy = 0, viewX = 0, viewY = 0;
  const tau = Math.PI * 2;
  const colors = Array.from({length: 101}, (_, i) => {
    const t = i / 100;
    return 'rgb(' + Math.round(60 + 143*t) + ',' + Math.round(255 - 115*t) + ',255)';
  });
  function draw() {
    ctx.clearRect(0, 0, w, h);
    const scale = Math.min(w * .244, h * .316);
    viewX += (dx - viewX) * .08;
    viewY += (dy - viewY) * .08;
    const tilt = .83 + viewY * .35 + .09 * Math.sin(time * .5);
    const rot = -.39 + viewX * .32;
    const ct = Math.cos(tilt), st = Math.sin(tilt);
    const cx = Math.cos(rot), sx = Math.sin(rot);
    for (let i = 0; i < 315; i++) {
      const a = tau * i / 315 + time * .09;
      const ca = Math.cos(a), sa = Math.sin(a);
      const pulse = Math.pow((1 + Math.cos(a - time * .68)) / 2, 9);
      const shade = Math.round(50 + 49 * Math.cos(a + .8));
      ctx.fillStyle = colors[shade];
      const twist = 3 * a + time * .53;
      const bend = .32 * Math.sin(twist);
      const radius = 1 + .14 * Math.cos(twist);
      for (let j = 0; j < 42; j++) {
        const b = j * tau / 42 + a * 2 + time * .21;
        const r = radius + .345 * Math.cos(b);
        const x = r * ca, y = r * sa, z = bend + .43 * Math.sin(b);
        const depth = y * st + z * ct;
        const k = scale * 4 / (4 - depth);
        const ry = y * ct - z * st;
        const px = w * .52 + (x * cx - ry * sx) * k;
        const py = h * .455 + (x * sx + ry * cx) * k;
        const brightness = .64 + .24 * depth + .19 * Math.sin(b * 3) + pulse * .26;
        ctx.globalAlpha = Math.min(1, Math.max(.12, brightness));
        const size = Math.max(.6, 1.35 + .45 * depth + .45 * pulse) * Math.min(1.2, scale / 94);
        ctx.fillRect(px, py, size, size);
      }
    }
    ctx.globalAlpha = 1;
  }
  function resize() {
    const density = Math.min(devicePixelRatio, 2);
    w = canvas.clientWidth;
    h = canvas.clientHeight;
    canvas.width = w * density;
    canvas.height = h * density;
    ctx.setTransform(density, 0, 0, density, 0, 0);
    draw();
  }
  function animate(now) {
    if (!canvas.isConnected || paused) return;
    if (now - last > 30) {
      time += Math.min(.06, (now - last) / 1000);
      last = now;
      draw();
    }
    frame = requestAnimationFrame(animate);
  }
  function play() {
    cancelAnimationFrame(frame);
    hero.classList.toggle("still", paused);
    toggle.setAttribute("aria-label", paused ? "Play motion" : "Pause motion");
    toggle.title = toggle.getAttribute("aria-label");
    if (!paused) frame = requestAnimationFrame(animate);
  }
  hero.addEventListener("pointermove", e => {
    const rect = hero.getBoundingClientRect();
    dx = (e.clientX - rect.left) / rect.width - .5;
    dy = (e.clientY - rect.top) / rect.height - .5;
  });
  hero.addEventListener("pointerleave", () => { dx = dy = 0; });
  toggle.addEventListener("click", () => {
    paused = !paused;
    try { localStorage.setItem("mc-pause", paused ? "yes" : "no"); } catch {}
    play();
  });
  new ResizeObserver(resize).observe(canvas);
  resize();
  play();
})();
