/* AHVP inference rollout, unrolled over time and revealed step by step:
     eps -> [noise predictor] -> x_T -> [policy] u_T -> (+) -> [frozen denoiser] -> x_{T-1} -> ...
         -> x_t -> [policy] u_t -> (+) -> [frozen denoiser] -> x_{t-1} -> ... -> x_0
   y and x_0 are the measurement and the AHVP sample from assets/sr4_comparison.jpg.
   The other images are illustrative: states are x_0 blended with one fixed noise field,
   controls are band-passed details of x_0. */
(async () => {
  const stage = document.getElementById("stage");
  const W = 1154, H = 372, NS = "http://www.w3.org/2000/svg";
  const STEP = 0.24;              // seconds between the staggered parts of one phase
  const DUR = 0.6;                // must match --dur in the stylesheet
  const RES = 192;                // canvas resolution of the image nodes

  /* ----- layout ----- */
  const RAIL = 36, MOD = 124, ST = 250;          // rows: measurement rail, networks and controls, states
  const R = 36, UR = 26, YR = 28, PR = 11, G = 5; // radii of state, control, measurement and plus nodes; arrow gap
  const BT = MOD - 28, BB = MOD + 28;            // top and bottom of the network boxes
  const X = { eps: 44, p1: 145, xT: 272, p2: 368, d1: 442, xT1: 541, dots1: 616,
              xt: 691, p3: 787, d2: 861, xt1: 960, dots2: 1035, x0: 1110 };
  const EW = 126, PW = 88, DW = 78, DH = 52;     // box sizes: noise predictor, policy, denoiser
  const INK = "#2E2E2E", PLUM = "#862862", RUST = "#C4502F", INDIGO = "#4B44B0";

  const CAPTIONS = [
    "Given a measurement $\\mathbf{y}$, draw Gaussian noise $\\epsilon \\sim \\mathcal{N}(\\mathbf{0}, \\mathbf{I})$.",
    "The noise predictor shifts it to the initial noise: $\\mathbf{x}_T = \\epsilon + E_\\phi(\\mathbf{y}, \\epsilon)$.",
    "The policy $\\boldsymbol{\\pi}_\\psi$ samples a control from the state and the measurement: $\\mathbf{u}_T \\sim q(\\mathbf{u}_T \\mid \\mathbf{x}_T, \\mathbf{y})$.",
    "The control is added to the state, and the frozen denoiser steps to $\\mathbf{x}_{T-1}$.",
    "Repeat at every step. At step $t$ the state is $\\mathbf{x}_t$.",
    "Again the policy samples a control $\\mathbf{u}_t$ from the state $\\mathbf{x}_t$ and the measurement $\\mathbf{y}$.",
    "Add it to the state and denoise to get $\\mathbf{x}_{t-1}$.",
    "After $T$ steps the rollout ends at the sample $\\mathbf{x}_0$, with no test-time optimization.",
  ];
  const N = CAPTIONS.length;

  /* ----- builders ----- */
  const svg = document.createElementNS(NS, "svg");
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  stage.appendChild(svg);
  const mk = (tag, attrs, parent = svg) => {
    const n = document.createElementNS(NS, tag);
    for (const k in attrs) n.setAttribute(k, attrs[k]);
    parent.appendChild(n);
    return n;
  };
  const tex = s => katex.renderToString(s, { throwOnError: false });
  const mixed = s => s.split("$").map((part, i) => (i % 2 ? tex(part) : part)).join("");
  const items = [];                      // { el, p }: el is shown from phase p on
  const lastDelay = Array(N).fill(0);    // longest stagger delay of each phase, in seconds
  const reg = (el, p, s) => {
    el.style.setProperty("--d", `${(s * STEP).toFixed(2)}s`);
    lastDelay[p] = Math.max(lastDelay[p], s * STEP);
    items.push({ el, p });
    return el;
  };

  // polyline arrow through pts, drawn on in phase p at stagger slot s
  function arrow(pts, p, s, o = {}) {
    const g = mk("g", { class: "arr" });
    if (o.color) g.style.setProperty("--c", o.color);
    const n = pts.length, [x2, y2] = pts[n - 1], [x1, y1] = pts[n - 2];
    const len = Math.hypot(x2 - x1, y2 - y1), ux = (x2 - x1) / len, uy = (y2 - y1) / len;
    const hl = o.head === false ? 0 : 10, hw = 4.3;
    const end = [x2 - ux * hl * 0.7, y2 - uy * hl * 0.7];
    mk("path", { class: "line", pathLength: 1, d: "M" + [...pts.slice(0, -1), end].map(q => q.join(",")).join(" L") }, g);
    if (hl) mk("path", { class: "head", d: `M${x2},${y2} L${x2 - ux * hl - uy * hw},${y2 - uy * hl + ux * hw} L${x2 - ux * hl + uy * hw},${y2 - uy * hl - ux * hw} Z` }, g);
    return reg(g, p, s);
  }
  function plus(cx, p, s) {
    const g = mk("g", { class: "fade plus" });
    mk("circle", { cx, cy: ST, r: PR }, g);
    mk("path", { d: `M${cx - 5.5},${ST} H${cx + 5.5} M${cx},${ST - 5.5} V${ST + 5.5}` }, g);
    return reg(g, p, s);
  }
  function dots(cx, p, s) {
    const g = mk("g", { class: "fade dots" });
    [-12, 0, 12].forEach(o => mk("circle", { cx: cx + o, cy: ST, r: 2.5 }, g));
    return reg(g, p, s);
  }
  const canvases = {};
  function node(id, kind, cx, cy, r, p, s) {
    const el = document.createElement("div");
    el.className = "node " + kind;
    el.style.cssText = `left:${cx - r}px;top:${cy - r}px;width:${2 * r}px;height:${2 * r}px`;
    const c = document.createElement("canvas");
    c.width = c.height = RES;
    el.appendChild(c);
    stage.appendChild(el);
    canvases[id] = c;
    return reg(el, p, s);
  }
  function box(kind, cx, cy, w, h, html, p, s) {
    const el = document.createElement("div");
    el.className = "fade box " + kind;
    el.style.cssText = `left:${cx}px;top:${cy}px;width:${w}px;height:${h}px`;
    el.innerHTML = html;
    stage.appendChild(el);
    return reg(el, p, s);
  }
  function label(html, x, y, p, s, cls = "") {
    const el = document.createElement("div");
    el.className = "fade lab " + cls;
    el.style.cssText = `left:${x}px;top:${y}px`;
    el.innerHTML = html;
    stage.appendChild(el);
    return reg(el, p, s);
  }
  const LOCK = `<svg viewBox="-11 -11 22 22"><circle r="10" fill="#fff" stroke="#8C8C8C" stroke-width="1.4"/>
    <path d="M-3,-1 V-3 A3,3 0 0 1 3,-3 V-1" fill="none" stroke="#8C8C8C" stroke-width="1.7"/>
    <rect x="-4.6" y="-1.4" width="9.2" height="7" rx="1.2" fill="#8C8C8C"/></svg>`;
  const xlab = (sub, cx, p, s) => label(tex(`\\mathbf{x}_{${sub}}`), cx, ST + R + 23, p, s);
  const ulab = (sub, cx, p, s) => label(tex(`\\mathbf{u}_{${sub}}`), cx, MOD - UR - 15, p, s, "u");

  // one denoising step whose state x_in sits at xa: policy, control, plus, frozen denoiser, next state.
  // pa is the phase that samples the control, pa + 1 the phase that denoises.
  function step(sub, nextSub, xa, xp, xd, xb, pa, ids) {
    arrow([[xa, ST - R - G], [xa, BB + G]], pa, 0);
    box("pol", xa, MOD, PW, 56, `Policy<br>${tex("\\boldsymbol{\\pi}_\\psi")}`, pa, 1);
    arrow([[xa + PW / 2 + 3, MOD], [xp - UR - G, MOD]], pa, 2);
    node(ids.u, "u", xp, MOD, UR, pa, 3);
    ulab(sub, xp, pa, 3);

    arrow([[xp, MOD + UR + G], [xp, ST - PR - G]], pa + 1, 0);
    arrow([[xa + R + G, ST], [xp - PR - G, ST]], pa + 1, 0);
    plus(xp, pa + 1, 1);
    arrow([[xp + PR + 3, ST], [xd - DW / 2 - G, ST]], pa + 1, 1);
    box("den", xd, ST, DW, DH, `Pretrained<br>Denoiser${LOCK}`, pa + 1, 2);
    arrow([[xd + DW / 2 + 3, ST], [xb - R - G, ST]], pa + 1, 3);
    node(ids.x, "x", xb, ST, R, pa + 1, 4);
    xlab(nextSub, xb, pa + 1, 4);
  }
  function ellipsis(xa, xdots, xb, p) {
    arrow([[xa + R + G, ST], [xdots - 18, ST]], p, 0);
    dots(xdots, p, 1);
    arrow([[xdots + 18, ST], [xb - R - G, ST]], p, 2);
  }

  /* ----- phase 0: measurement and Gaussian noise ----- */
  node("y", "y", X.eps, RAIL, YR, 0, 0);
  label(`${tex("\\mathbf{y}")}<i>measurement</i>`, X.eps + YR + 10, RAIL - 17, 0, 0, "left y");
  node("eps", "x", X.eps, ST, R, 0, 0);
  label(tex("\\epsilon \\sim \\mathcal{N}(\\mathbf{0}, \\mathbf{I})"), X.eps - 8, ST + R + 23, 0, 0, "left small");

  /* ----- phase 1: the noise predictor gives the initial noise x_T ----- */
  arrow([[X.eps + YR + 3, RAIL], [X.p1, RAIL], [X.p1, BT - G]], 1, 0, { color: PLUM });
  arrow([[X.eps, ST - R - G], [X.eps, MOD], [X.p1 - EW / 2 - G, MOD]], 1, 0);
  box("enc", X.p1, MOD, EW, 56, `Noise Predictor<br>${tex("E_\\phi")}`, 1, 1);
  arrow([[X.p1, BB + 3], [X.p1, ST - PR - G]], 1, 2);
  arrow([[X.eps + R + G, ST], [X.p1 - PR - G, ST]], 1, 2);
  plus(X.p1, 1, 3);
  arrow([[X.p1 + PR + 3, ST], [X.xT - R - G, ST]], 1, 3);
  node("xT", "x init", X.xT, ST, R, 1, 4);
  xlab("T", X.xT, 1, 4);

  /* ----- phases 2-3: first step, at t = T ----- */
  mk("circle", { class: "fade junction", cx: X.p1, cy: RAIL, r: 3.2 });
  reg(svg.lastChild, 2, 0);
  arrow([[X.p1, RAIL], [X.xT, RAIL], [X.xT, BT - G]], 2, 0, { color: PLUM });
  step("T", "T-1", X.xT, X.p2, X.d1, X.xT1, 2, { u: "uT", x: "xT1" });

  /* ----- phase 4: skip ahead to a generic step t ----- */
  ellipsis(X.xT1, X.dots1, X.xt, 4);
  node("xt", "x", X.xt, ST, R, 4, 3);
  xlab("t", X.xt, 4, 3);

  /* ----- phases 5-6: step t (the policy's dependence on the earlier controls u_{>t} is left out for simplicity) ----- */
  mk("circle", { class: "fade junction", cx: X.xT, cy: RAIL, r: 3.2 });
  reg(svg.lastChild, 5, 0);
  arrow([[X.xT, RAIL], [X.xt, RAIL], [X.xt, BT - G]], 5, 0, { color: PLUM });
  step("t", "t-1", X.xt, X.p3, X.d2, X.xt1, 5, { u: "ut", x: "xt1" });

  /* ----- phase 7: the remaining steps, down to x_0 ----- */
  ellipsis(X.xt1, X.dots2, X.x0, 7);
  node("x0", "x", X.x0, ST, R, 7, 3);
  xlab("0", X.x0, 7, 3);

  /* ----- stage brackets under the rollout ----- */
  const BY = 338, B1 = [8, X.xT - 10], B2 = [X.xT + 10, W - 8];
  const bracket = ([a, b], color) => mk("path", { class: "bracket", d: `M${a},${BY - 6} V${BY} H${b} V${BY - 6}`, stroke: color, pathLength: 1 });
  const b1 = bracket(B1, INDIGO), b2 = bracket(B2, RUST);
  b1.style.setProperty("--d", `${4 * STEP}s`);
  label("1 · Initial noise", B1[0], BY + 19, 1, 4, "left title").style.color = INDIGO;
  label("2 · Per-step control<span>, repeated for <i>t</i> = <i>T</i>, …, 1</span>", B2[0], BY + 19, 2, 3, "left title").style.color = RUST;
  // how far the second bracket has been drawn by the end of each phase (right edge, in stage px)
  const B2_REACH = [0, 0, X.p2 + UR + 12, X.xT1 + R + 12, X.xt + R + 12, X.p3 + UR + 12, X.xt1 + R + 12, Infinity];
  const b2Len = 12 + (B2[1] - B2[0]);
  const b2Frac = k => (B2_REACH[k] ? Math.min(1, (6 + B2_REACH[k] - B2[0]) / b2Len) : 0);

  /* ----- image nodes ----- */
  const load = src => new Promise((res, rej) => { const im = new Image(); im.onload = () => res(im); im.onerror = rej; im.src = src; });
  const [imgY, imgX0] = await Promise.all([load(IMAGES.y), load(IMAGES.x0)]);
  let seed = 20261130;                           // fixed seed: every render draws the same noise
  const rand = () => { seed |= 0; seed = (seed + 0x6D2B79F5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  const gauss = () => Math.sqrt(-2 * Math.log(rand() || 1e-9)) * Math.cos(2 * Math.PI * rand());
  const pixels = img => { const c = document.createElement("canvas"); c.width = c.height = RES; const x = c.getContext("2d"); x.drawImage(img, 0, 0, RES, RES); return x.getImageData(0, 0, RES, RES).data; };
  const x0 = pixels(imgX0);
  const eps = new Float32Array(RES * RES * 3).map(() => gauss());
  const put = (id, f) => {                       // f(i, k) -> value in 0..255 of pixel i, channel k
    const ctx = canvases[id].getContext("2d"), im = ctx.createImageData(RES, RES);
    for (let i = 0; i < RES * RES; i++) { for (let k = 0; k < 3; k++) im.data[4 * i + k] = f(i, k); im.data[4 * i + 3] = 255; }
    ctx.putImageData(im, 0, 0);
  };
  // state at noise level t: (1 - t) x_0 + t * noise, with the same noise field in every node
  const state = (id, t) => put(id, (i, k) => (1 - t) * x0[4 * i + k] + t * (128 + 64 * eps[3 * i + k]));
  // three box blurs of radius r, close to a Gaussian; edges are clamped
  function blur(src, r) {
    let a = Float32Array.from(src), b = new Float32Array(a.length);
    const pass = (dx, dy) => {
      for (let y = 0; y < RES; y++) for (let x = 0; x < RES; x++) for (let k = 0; k < 3; k++) {
        let s = 0;
        for (let o = -r; o <= r; o++) { const xx = Math.min(RES - 1, Math.max(0, x + o * dx)), yy = Math.min(RES - 1, Math.max(0, y + o * dy)); s += a[4 * (yy * RES + xx) + k]; }
        b[4 * (y * RES + x) + k] = s / (2 * r + 1);
      }
      [a, b] = [b, a];
    };
    for (let n = 0; n < 3; n++) { pass(1, 0); pass(0, 1); }
    return a;
  }
  // control: a band of x_0's detail around mid-gray, plus a little noise
  const control = (id, lo, hi, gain, noise) => {
    const a = lo ? blur(x0, lo) : x0, b = blur(x0, hi);
    put(id, (i, k) => 128 + gain * (a[4 * i + k] - b[4 * i + k]) + noise * gauss());
  };
  canvases.y.getContext("2d").drawImage(imgY, 0, 0, RES, RES);
  state("eps", 1); state("xT", 0.9); state("xT1", 0.8); state("xt", 0.5); state("xt1", 0.4); state("x0", 0);
  control("uT", 1, 5, 3.0, 14);
  control("ut", 0, 3, 3.4, 7);

  /* ----- phases ----- */
  const kEl = document.getElementById("k"), capEl = document.getElementById("cap");
  const captions = CAPTIONS.map(mixed);
  function setPhase(k, instant) {
    if (instant) stage.classList.add("instant");
    items.forEach(({ el, p }) => { el.classList.toggle("on", p <= k); el.classList.toggle("cur", p === k); });
    b1.style.strokeDashoffset = k >= 1 ? 0 : 1;
    b2.style.strokeDashoffset = 1 - b2Frac(k);
    kEl.textContent = `${k + 1} / ${N}`;
    capEl.innerHTML = captions[k];
    if (instant) { void stage.offsetWidth; stage.classList.remove("instant"); }
  }
  // hooks for capture.mjs
  window.__phases = N;
  window.__setPhase = setPhase;
  window.__transitionMs = k => Math.round(1000 * (lastDelay[k] + DUR) + 150);

  await document.fonts.ready;
  setPhase(0, true);
  window.__ready = true;
  if (new URLSearchParams(location.search).has("capture")) return;
  // preview: play on a loop
  let k = 0;
  const tick = () => { k = (k + 1) % N; setPhase(k, k === 0); setTimeout(tick, k === N - 1 ? 4500 : 3200); };
  setTimeout(tick, 2600);
})();
