(function () {
  "use strict";
  const $ = id => document.getElementById(id);
  const css = getComputedStyle(document.documentElement), v = n => css.getPropertyValue("--" + n).trim();
  const INK = v("ink"), INK2 = v("ink-2"), BAR = v("bar"), RULE = v("rule"), TRAFFIC = "#a9b5c9";
  const FONT = v("sans");
  const NAMES = {
    raw: "A 只看最近 8 槽", raw_H: "B 加上 Ĥ", raw_stats: "C 加上自相關與變異係數", raw_L: "D 直接看 256 槽", raw_trueH: "E 加上真正的 H",
    queue: "規則：只看排隊長度", ewma: "規則：EWMA 預測", hhat_lp: "規則：用 Ĥ 預測", fixed: "規則：固定給 16", movavg: "規則：移動平均預測", oracle_lp: "規則：用真正的 H 預測"
  };
  const COLOR = { raw: v("A"), raw_H: v("B"), raw_stats: v("C"), raw_L: v("D"), raw_trueH: v("E"), queue: v("queue"), ewma: v("ewma"), hhat_lp: v("hhat_lp"), fixed: v("fixed"), movavg: INK2, oracle_lp: INK2 };
  const short = id => id.startsWith("raw") ? NAMES[id].slice(0, 1) + " 組" : NAMES[id].replace("規則：", "") + "的規則";
  const num = (x, d = 2) => x.toFixed(d).replace("-", "−");
  const L = DRL.L;

  // ------------------------------------------------------------------ helpers
  function fit(cv) {
    const r = Math.min(window.devicePixelRatio || 1, 2), w = cv.clientWidth, h = +cv.getAttribute("height");
    if (!cv._h) cv._h = h;
    const H = cv._h;
    if (cv.width !== Math.round(w * r) || cv.height !== Math.round(H * r)) { cv.width = Math.round(w * r); cv.height = Math.round(H * r); cv.style.height = H + "px"; }
    const g = cv.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0); g.clearRect(0, 0, w, H);
    g.font = "13px " + FONT; g.textBaseline = "middle";
    return { g, w, h: H };
  }
  /* sprocket holes: one hole every 10 slots, they move with the data */
  function holes(g, x0, x1, ys, slot, px) {
    g.strokeStyle = RULE; g.fillStyle = "#fff"; g.lineWidth = 1;
    for (let s = Math.ceil(slot / 10) * 10; ; s += 10) {
      const x = x0 + (s - slot) * px; if (x > x1) break;
      for (const y of ys) { g.beginPath(); g.arc(x, y, 4.5, 0, 7); g.stroke(); }
    }
  }
  /* alternating green bars double as gridlines */
  function bands(g, x0, x1, y, lo, hi, step, label) {
    let k = 0;
    for (let a = lo; a < hi - 1e-9; a += step, k++) {
      const b = Math.min(a + step, hi);
      if (k % 2 === 0) { g.fillStyle = BAR; g.fillRect(x0, y(b), x1 - x0, y(a) - y(b)); }
    }
    g.fillStyle = INK2; g.textAlign = "right";
    for (let a = lo; a <= hi + 1e-9; a += step) if (label(a) !== null) g.fillText(label(a), x0 - 8, y(a));
    g.textAlign = "left";
  }
  function title(g, s, x, y) {
    g.save(); g.font = "600 14px " + FONT; g.fillStyle = INK; g.fillText(s, x, y); g.restore();
  }
  const loaded = {};
  function loadNet(mode, seed) {
    const k = mode + "_" + seed;
    if (!mode.startsWith("raw") || DRL.nets[k]) return Promise.resolve();
    return loaded[k] = loaded[k] || new Promise((ok, no) => {
      const s = document.createElement("script"); s.src = `data/nets/${k}.js`; s.onload = ok;
      s.onerror = () => { delete loaded[k]; no(new Error("agent 載入失敗，請確認網路後重新整理頁面。")); };
      document.head.appendChild(s);
    });
  }

  // ================================================================== 1. memory
  const mem = (() => {
    const cv = $("memCanvas"), sl = $("memSlider"), F = [1, 3, 10, 30, 100, 300, 1000];
    const real = DRL.bytes(DRL.bellcore), shuf = real.slice(), u = DRL.rng(7);
    for (let i = shuf.length - 1; i > 0; i--) { const j = Math.floor(u() * (i + 1)), t = shuf[i]; shuf[i] = shuf[j]; shuf[j] = t; }
    let mean = 0; for (const x of real) mean += x; mean /= real.length;
    const agg = (x, m) => { const n = Math.floor(x.length / m), o = new Float64Array(n); for (let i = 0; i < n; i++) { let s = 0; for (let j = 0; j < m; j++) s += x[i * m + j]; o[i] = s / m / mean; } return o; };
    const cvar = x => { let m = 0, s = 0; for (const a of x) m += a; m /= x.length; for (const a of x) s += (a - m) ** 2; return Math.sqrt(s / x.length) / m; };
    const cache = {}, get = i => cache[i] || (cache[i] = (() => { const r = agg(real, F[i]), s = agg(shuf, F[i]); return { r, s, cr: cvar(r), cs: cvar(s) }; })());
    function draw() {
      const i = +sl.value, d = get(i), { g, w, h } = fit(cv), x0 = 46, x1 = w - 12;
      const n = Math.min(Math.floor((x1 - x0) / (w < 640 ? 4 : 6)), d.r.length), px = (x1 - x0) / n, start = Math.floor((d.r.length - n) * 0.35);
      let top = 0; for (let k = 0; k < n; k++) top = Math.max(top, d.r[start + k], d.s[start + k]);
      const step = top > 4 ? 1 : top > 2 ? 0.5 : 0.25; top = Math.ceil(top / step) * step;
      const ph = (h - 40) / 2 - 24;
      [[d.r, 42, "真實流量", INK], [d.s, 42 + ph + 26, "打亂順序", INK2]].forEach(([a, y0, name, col]) => {
        const y = q => y0 + ph - q / top * ph;
        bands(g, x0, x1, y, 0, top, step, a => a % 1 === 0 ? a + " 倍" : null);
        g.fillStyle = col; for (let k = 0; k < n; k++) { const q = a[start + k]; g.fillRect(x0 + k * px + .5, y(q), Math.max(1, px - 1), y(0) - y(q)); }
        title(g, name, x0, y0 - 12);
      });
      holes(g, x0, x1, [9, h - 9], start % 10, px);
      const sec = F[i] / 100; $("memScale").textContent = sec + " 秒";
      $("memRead").textContent = `每根長條的起伏大約是平均的 ${Math.round(d.cr * 100)}%（真實流量）和 ${Math.round(d.cs * 100)}%（打亂順序）。` + (i === 0 ? "這時候兩條的起伏一樣大。" : i >= 5 ? `真實流量的起伏是打亂後的 ${Math.round(d.cr / d.cs)} 倍。` : "");
    }
    sl.addEventListener("input", draw); return { draw };
  })();

  // ================================================================== shared time chart
  /* one frame of the strip chart: arrivals + bandwidth, queue, H */
  function strip(cv, o) {
    const { g, w, h } = fit(cv), x0 = 46, x1 = w - 12, n = o.window, px = (x1 - x0) / n, s = o.s, t0 = o.t0;
    const yTop = 42, yBot = h - 20, parts = o.showH ? [.56, .22, .22] : [.70, .30], gap = 28, tot = yBot - yTop - gap * (parts.length - 1);
    const rects = []; parts.reduce((y, p) => { rects.push([y, p * tot]); return y + p * tot + gap; }, yTop);
    const X = t => x0 + (t - t0) * px, Y = (r, lo, hi) => q => r[0] + r[1] - (Math.max(lo, Math.min(hi, q)) - lo) / (hi - lo) * r[1];
    const end = Math.min(o.end, t0 + n);
    const yA = Y(rects[0], 0, o.maxA), stepA = o.maxA > 40 ? 10 : 5;
    bands(g, x0, x1, yA, 0, o.maxA, stepA, a => String(a));
    g.fillStyle = TRAFFIC; for (let t = Math.max(t0, 0); t < end; t++) g.fillRect(X(t) + .5, yA(s.a[t]), Math.max(1, px - 1), yA(0) - yA(s.a[t]));
    const yQ = Y(rects[1], 0, o.maxQ); bands(g, x0, x1, yQ, 0, o.maxQ, o.maxQ > 15 ? 10 : 5, a => String(a));
    o.lines.forEach((l, i) => {
      const lw = o.lines.length === 1 ? 3 : i === 0 ? 5 : 2.25;
      g.strokeStyle = l.color; g.lineWidth = lw; g.lineJoin = "round";
      for (const [arr, y] of [[l.c, yA], [l.q, yQ]]) {
        g.beginPath(); let on = false;
        for (let t = Math.max(t0, l.t0); t < end && t - l.t0 < l.len; t++) { const q = y(arr[t - l.t0]); on ? g.lineTo(X(t), q) : g.moveTo(X(t), q); g.lineTo(X(t + 1), q); on = true; }
        g.stroke();
      }
      g.fillStyle = v("hhat_lp"); for (let t = Math.max(t0, l.t0); t < end && t - l.t0 < l.len; t++) if (l.drop[t - l.t0] > 0) { g.beginPath(); g.moveTo(X(t + .5) - 5, rects[1][0] - 1); g.lineTo(X(t + .5) + 5, rects[1][0] - 1); g.lineTo(X(t + .5), rects[1][0] + 8); g.fill(); }
    });
    title(g, o.lines.length > 1 ? "到達的封包（灰）和分到的頻寬（線）" : "到達的封包（灰）和你給的頻寬（線）", x0, rects[0][0] - 12); title(g, "排隊長度", x0, rects[1][0] - 12);
    if (o.showH) {
      const yH = Y(rects[2], .3, 1.1); bands(g, x0, x1, yH, .3, 1.1, .2, a => a.toFixed(1));
      if (s.H && o.trueH) { g.strokeStyle = INK2; g.lineWidth = 1.5; g.setLineDash([6, 4]); g.beginPath(); for (let t = t0; t < end; t++) { t === t0 ? g.moveTo(X(t), yH(s.H[t])) : g.lineTo(X(t), yH(s.H[t])); g.lineTo(X(t + 1), yH(s.H[t])); } g.stroke(); g.setLineDash([]); }
      g.strokeStyle = INK; g.lineWidth = 2; g.beginPath(); for (let t = t0; t < end; t++) { const q = yH(s.Hhat[t]); t === t0 ? g.moveTo(X(t), q) : g.lineTo(X(t), q); g.lineTo(X(t + 1), q); } g.stroke();
      title(g, s.H && o.trueH ? "Ĥ（實線）和真正的 H（虛線）" : "Ĥ", x0, rects[2][0] - 12);
    }
    if (o.end < t0 + n) { g.strokeStyle = INK; g.lineWidth = 1; g.beginPath(); g.moveTo(X(o.end) + .5, yTop - 4); g.lineTo(X(o.end) + .5, yBot); g.stroke(); }
    holes(g, x0, x1, [9, h - 9], t0, px);
    return { x0, x1, px, X };
  }

  // ================================================================== 2. lab
  const lab = (() => {
    const cv = $("labCanvas"), mini = $("miniCanvas"), S = { s: null, r: [], pos: 0, playing: false, idx: 0, seed: 11, geo: null, t0: 0, ids: ["raw", "raw_H"] };
    const COUNT = { fgn: 3, onoff: 2, lan: 3, wan: 3 };
    for (const sel of [$("p1"), $("p2")]) sel.innerHTML = `<optgroup label="DQN agent">${["raw", "raw_H", "raw_stats", "raw_L", "raw_trueH"].map(i => `<option value="${i}">${NAMES[i]}</option>`).join("")}</optgroup><optgroup label="人工規則">${["hhat_lp", "ewma", "queue", "fixed"].map(i => `<option value="${i}">${NAMES[i].replace("規則：", "")}</option>`).join("")}</optgroup>`;
    $("p1").value = "raw"; $("p2").value = "raw_H";
    const win = () => Math.max(50, Math.min(150, Math.floor(cv.clientWidth / 7)));

    let token = 0;
    async function setup(keep) {
      const kind = $("labTraffic").value, my = ++token; $("tip").hidden = true;
      $("labHWrap").hidden = kind !== "custom";
      $("labNext").textContent = kind === "custom" ? "重新產生" : "換一段流量";
      S.s = kind === "custom" ? DRL.customTraffic(+$("labH").value, 6000, S.seed) : DRL.traffic[kind + S.idx % COUNT[kind]];
      const noH = !S.s.H;
      $("miniHint").textContent = "這條是整段流量的縮圖，線是 Ĥ" + (noH ? "" : "，深色底是真的有長記憶的時段") + "。點一下可以跳到那裡。";
      for (const sel of [$("p1"), $("p2")]) { sel.querySelector('[value="raw_trueH"]').disabled = noH; if (noH && sel.value === "raw_trueH") sel.value = sel.id === "p1" ? "raw" : "raw_H"; }
      const ids = [$("p1").value, $("p2").value], seed = +$("labSeed").value;
      $("labRead").textContent = "計算中…";
      try { await Promise.all(ids.map(i => loadNet(i, seed))); } catch (e) { if (my === token) $("labRead").textContent = e.message; return; }
      if (my !== token) return;
      S.ids = ids; S.r = ids.map(i => Object.assign(DRL.run(S.s, i, seed), { len: 1e9, color: COLOR[i] }));
      $("sw1").style.setProperty("--c", COLOR[ids[0]]); $("sw2").style.setProperty("--c", COLOR[ids[1]]);
      let ma = 0, mq = 0; for (let t = L; t < S.s.T; t++) ma = Math.max(ma, S.s.a[t]); S.r.forEach(r => r.q.forEach(q => { mq = Math.max(mq, q); }));
      S.maxA = ma > 32 ? Math.ceil(ma / 10) * 10 : 30; S.maxQ = mq > 20 ? 30 : mq > 15 ? 20 : Math.max(10, Math.ceil(mq / 5) * 5);
      if (!keep) S.pos = Math.min(400, S.r[0].n);
      draw();
    }
    function draw() {
      if (!S.r.length) return;
      const n = win(), end = L + Math.floor(S.pos), t0 = Math.max(L - 20, end - Math.floor(n * .92));
      S.t0 = t0; S.end = end; S.win = n;
      S.geo = strip(cv, { s: S.s, t0, end, window: n, maxA: S.maxA, maxQ: S.maxQ, showH: true, trueH: true, lines: S.r });
      drawMini(); score();
    }
    function drawMini() {
      const { g, w, h } = fit(mini), T = S.s.T - L, X = t => t / T * w;
      g.fillStyle = "#fff"; g.fillRect(0, 0, w, h);
      if (S.s.H) { g.fillStyle = "#cfe6d5"; let a = -1; for (let t = 0; t <= T; t++) { const on = t < T && S.s.H[t + L] > .7; if (on && a < 0) a = t; if (!on && a >= 0) { g.fillRect(X(a), 0, X(t) - X(a), h); a = -1; } } }
      g.strokeStyle = INK2; g.lineWidth = 1; g.beginPath(); for (let t = 0; t < T; t += 8) { const y = h - 4 - (Math.max(.3, Math.min(1.1, S.s.Hhat[t + L])) - .3) / .8 * (h - 8); t ? g.lineTo(X(t), y) : g.moveTo(X(t), y); } g.stroke();
      g.strokeStyle = RULE; g.strokeRect(.5, .5, w - 1, h - 1);
      const a = X(S.t0 - L), b = X(Math.min(T, S.t0 - L + S.win)); g.strokeStyle = INK; g.lineWidth = 2; g.strokeRect(a + 1, 1, Math.max(6, b - a), h - 2);
      mini.setAttribute("aria-valuenow", Math.round(S.pos / T * 100));
    }
    function score() {
      const n = Math.max(1, Math.floor(S.pos)), T = S.r[0].n, m = S.r.map(r => ({ c: r.sum[n] / n, bw: r.sc[n] / n, q: r.sq[n] / n, d: r.sd[n] / n }));
      $("scoreCap").textContent = n === T ? `整段 ${T} 個時槽的平均` : `從頭到現在，${n} 個時槽的平均`;
      $("score").tBodies[0].innerHTML = m.map((x, i) => `<tr><th scope="row"><i class="sw" style="--c:${S.r[i].color}"></i>${NAMES[S.ids[i]]}</th><td>${num(x.c, 3)}</td><td>${num(x.bw)}</td><td>${num(x.q)}</td><td>${num(x.d)}</td></tr>`).join("");
      const d = m[1].c - m[0].c, [a, b] = S.ids.map(short);
      $("labRead").textContent = S.ids[0] === S.ids[1] ? "兩邊選了同一個，換一個來比比看。" : Math.abs(d) < .0005 ? `到目前為止，${a}和${b}一樣。` : `到目前為止，${d < 0 ? b : a}每槽比 ${d < 0 ? a : b}少花 ${num(Math.abs(d), 3)}。只看一段流量，輸贏可能是運氣，全部流量的平均在最下面。`;
    }
    let last = 0;
    function tick(ts) {
      if (!S.playing) return;
      const dt = Math.min(.1, (ts - last) / 1000 || 0); last = ts;
      $("tip").hidden = true; S.pos = Math.min(S.r[0].n, S.pos + dt * +document.querySelector("[name=speed]:checked").value);
      draw(); if (S.pos >= S.r[0].n) return stop(); requestAnimationFrame(tick);
    }
    function stop() { S.playing = false; $("play").textContent = "播放"; }
    $("play").onclick = () => { if (S.playing) return stop(); if (!S.r.length) return; if (S.pos >= S.r[0].n) S.pos = 0; S.playing = true; last = performance.now(); $("play").textContent = "暫停"; requestAnimationFrame(tick); };
    $("toEnd").onclick = () => { stop(); if (S.r.length) { S.pos = S.r[0].n; draw(); } };
    $("labTraffic").onchange = () => { stop(); setup(); };
    $("labNext").onclick = () => { stop(); S.idx++; S.seed = (Math.random() * 1e9) | 0; setup(); };
    $("labH").oninput = () => { $("labHOut").textContent = (+$("labH").value).toFixed(2); };
    $("labH").onchange = () => { stop(); setup(); };
    for (const i of ["p1", "p2", "labSeed"]) $(i).onchange = () => setup(true);
    const seek = e => { const b = mini.getBoundingClientRect(); S.pos = Math.max(1, Math.min(S.r[0].n, (e.clientX - b.left) / b.width * S.r[0].n)); draw(); };
    mini.addEventListener("pointerdown", e => { if (!S.r.length) return; stop(); seek(e); mini.setPointerCapture(e.pointerId); mini.onpointermove = seek; });
    mini.addEventListener("pointerup", () => { mini.onpointermove = null; }); mini.addEventListener("pointercancel", () => { mini.onpointermove = null; });
    mini.addEventListener("keydown", e => { const k = { ArrowRight: 50, ArrowLeft: -50 }[e.key]; if (k && S.r.length) { e.preventDefault(); stop(); S.pos = Math.max(1, Math.min(S.r[0].n, S.pos + k)); draw(); } });
    const tip = $("tip");
    cv.addEventListener("pointermove", e => {
      if (!S.geo) return; const b = cv.getBoundingClientRect(), x = e.clientX - b.left, t = S.t0 + Math.floor((x - S.geo.x0) / S.geo.px);
      if (x < S.geo.x0 || t >= S.end || t < L) { tip.hidden = true; return; }
      const i = t - L; tip.innerHTML = `第 ${i + 1} 槽，到達 ${num(S.s.a[t], 1)} 個封包<br>` + S.r.map((r, k) => `<i class="sw" style="--c:${r.color}"></i>${short(S.ids[k])}：頻寬 ${r.c[i]}，排隊 ${num(r.q[i], 1)}${r.drop[i] > 0 ? "，掉包 " + num(r.drop[i], 1) : ""}`).join("<br>") + `<br>Ĥ ${num(S.s.Hhat[t])}` + (S.s.H ? `，真正的 H ${num(S.s.H[t])}` : "");
      tip.hidden = false; const tw = tip.offsetWidth; tip.style.left = Math.max(0, x + 16 + tw > b.width ? x - tw - 16 : x + 16) + "px";
    });
    cv.addEventListener("pointerleave", () => { tip.hidden = true; });
    return { setup, draw };
  })();

  // ================================================================== 3. game
  const game = (() => {
    const cv = $("gameCanvas"), N = 120, G = { on: false, lv: 3 }, box = $("levels");
    box.innerHTML = DRL.LEVELS.map((l, i) => `<button type="button" data-i="${i}" aria-label="頻寬 ${l}">${l}</button>`).join("");
    const setLv = i => { G.lv = Math.max(0, Math.min(6, i)); [...box.children].forEach((b, k) => b.setAttribute("aria-pressed", k === G.lv)); if (!G.on && !G.i) draw(); };
    box.onclick = e => { const b = e.target.closest("button"); if (b) setLv(+b.dataset.i); };
    function pick() {                                     // a stretch well inside one regime, so Ĥ has settled
      const s = DRL.traffic["fgn" + Math.floor(Math.random() * 3)], ok = [];
      for (let t = L + 60; t + N < s.T; t += 20) if (s.H[t - 280 > 0 ? t - 280 : 0] === s.H[t + N] && s.H[t] === s.H[t + N]) ok.push(t);
      G.s = s; G.t0 = ok[Math.floor(Math.random() * ok.length)];
      G.i = 0; G.q = 0; G.sum = 0; G.line = { t0: G.t0, len: 0, c: new Float32Array(N), q: new Float32Array(N), drop: new Float32Array(N), color: v("me") };
    }
    function draw() {
      const n = cv.clientWidth < 640 ? 60 : N, show = $("gameH").checked, back = 30;
      G.line.len = G.i;
      strip(cv, { s: G.s, t0: Math.max(G.t0 - back, G.t0 + G.i - Math.floor((n) * .9) + (n === N ? 0 : 0)), end: G.t0 + G.i, window: n, maxA: 30, maxQ: (m => m > 20 ? 30 : m > 15 ? 20 : Math.max(10, Math.ceil(m / 5) * 5))(Math.max(...G.line.q)), showH: show, trueH: G.done, lines: [G.line] });
    }
    let last = 0, acc = 0;
    function tick(ts) {
      if (!G.on) return; acc += Math.min(.25, (ts - last) / 1000 || 0) * +document.querySelector("[name=gspeed]:checked").value; last = ts;
      while (acc >= 1 && G.i < N) {
        acc--; const c = DRL.LEVELS[G.lv], o = DRL.step(G.q, G.s.a[G.t0 + G.i], c);
        G.line.c[G.i] = c; G.line.q[G.i] = o.q; G.line.drop[G.i] = o.drop; G.q = o.q; G.sum += o.cost; G.i++;
      }
      draw(); $("gameLive").textContent = `第 ${G.i} / ${N} 槽，平均成本 ${num(G.sum / Math.max(1, G.i))}，現在排隊 ${num(G.q, 1)} 個封包`;
      if (G.i >= N) return finish(); requestAnimationFrame(tick);
    }
    async function finish() {
      G.on = false; G.done = true; $("gameStart").textContent = "再玩一次"; draw();
      const ids = ["raw", "raw_H", "raw_stats", "raw_L", "raw_trueH", "hhat_lp", "ewma", "queue", "fixed"];
      try { await Promise.all(ids.map(i => loadNet(i, 0))); } catch (e) { $("gameLive").textContent = e.message; return; }
      let need = 0; for (let i = 0; i < N; i++) need += G.s.a[G.t0 + i]; need /= N;
      const rows = ids.map(id => { const r = DRL.run(G.s, id, 0, G.t0, G.t0 + N); return { id, cost: r.sum[N] / N }; });
      rows.push({ id: "me", cost: G.sum / N }); rows.sort((a, b) => a.cost - b.cost);
      const me = rows.findIndex(r => r.id === "me"), a = rows.find(r => r.id === "raw").cost, mine = G.sum / N, H = G.s.H[G.t0];
      $("gameSay").textContent = `你是 ${rows.length} 個裡的第 ${me + 1} 名，平均成本 ${num(mine)}，${mine < a ? "贏過" : "還沒贏過"}只看最近 8 槽的 A 組（${num(a)}）。這段流量${H > .7 ? "有長記憶（H = 0.85），忙的時候可以提早多給一點" : "沒有記憶（H = 0.5），追著剛才的流量跑其實沒有用，穩穩給中間的頻寬比較省"}。`;
      $("gameTable").tBodies[0].innerHTML = rows.map((r, k) => `<tr class="${r.id === "me" ? "you" : ""}"><td class="left">${k + 1}</td><th scope="row"><i class="sw" style="--c:${r.id === "me" ? v("me") : COLOR[r.id]}"></i>${r.id === "me" ? "你" : NAMES[r.id]}</th><td>${num(r.cost)}</td><td>${num(r.cost - need)}</td></tr>`).join("");
      $("gameEnd").hidden = false;
    }
    $("gameStart").onclick = () => { if (G.on) { G.on = false; $("gameStart").textContent = "重新開始"; return; } pick(); G.done = false; G.on = true; acc = 0; $("gameEnd").hidden = true; $("gameStart").textContent = "停止"; last = performance.now(); requestAnimationFrame(tick); };
    $("gameH").onchange = () => { if (!G.on) draw(); };
    addEventListener("keydown", e => {
      if (!G.on || !["ArrowLeft", "ArrowRight"].includes(e.key) || /INPUT|SELECT/.test(e.target.tagName) || e.target.id === "miniCanvas") return;
      e.preventDefault(); setLv(G.lv + (e.key === "ArrowRight" ? 1 : -1));
    });
    pick(); return { init() { setLv(3); draw(); $("gameLive").textContent = "準備好就按開始，總共 " + N + " 個時槽。"; }, draw };
  })();

  // ================================================================== 4. results
  const results = (() => {
    const AX = { fgn: [13.8, 14.7, .2], onoff: [14.2, 14.9, .2], lan: [14, 15, .2], wan: [14, 17, 1] };
    const SAY = {
      fgn: "加上 Ĥ 的 B 組比 A 組每槽少花 0.059，五次訓練都比較好。但 C 組也做得到，手寫的 Ĥ 規則更好。",
      onoff: "換一種產生流量的方式，B 組還是比 A 組好一點，但差距縮小到 0.025。所有人工規則都比 DQN 好。",
      lan: "在真實的區域網路流量上，B 組和 A 組的差距小到可能只是運氣（p = 0.142）。人工規則大多比較好。",
      wan: "廣域網路偶爾有訓練時沒看過的大尖峰，C 組和 D 組明顯變差。A、B 兩組的平均成本比所有規則都低，不過 B 組和 EWMA 的差距還不到顯著。"
    };
    function draw() {
      const key = document.querySelector("[name=res]:checked").value, R = DRL.results[key], [lo, hi, st] = AX[key], X = x => (x - lo) / (hi - lo) * 100;
      const ticks = []; for (let a = Math.ceil(lo / st - 1e-9) * st; a <= hi + 1e-9; a += st) ticks.push(a);
      $("resAxis").innerHTML = `<svg aria-hidden="true">${ticks.map(a => `<text x="${X(a)}%" y="16" text-anchor="middle" font-size="13" fill="${INK2}">${st < 1 ? a.toFixed(1) : a.toFixed(0)}</text>`).join("")}</svg>`;
      const grid = ticks.map(a => `<line x1="${X(a)}%" x2="${X(a)}%" y1="0" y2="100%" stroke="${RULE}"/>`).join("");
      const row = (id, mean, ci, d) => {
        const c = COLOR[id], out = mean > hi;
        const mark = out ? `<text x="100%" y="25" text-anchor="end" font-size="13" fill="${INK}">超出圖外</text>`
          : ci !== undefined ? `<line x1="${Math.max(0, X(mean - ci))}%" x2="${Math.min(100, X(mean + ci))}%" y1="20" y2="20" stroke="${c}" stroke-width="3"/><circle cx="${X(mean)}%" cy="20" r="6.5" fill="${c}"/>`
          : `<svg x="${X(mean)}%" y="20" overflow="visible"><path d="M0-7 7 0 0 7-7 0z" fill="#fff" stroke="${INK}" stroke-width="2"/></svg>`;
        return `<tr><th scope="row">${id.startsWith("raw") ? `<i class="sw" style="--c:${c}"></i>` : ""}${NAMES[id]}</th><td class="plot"><svg aria-hidden="true">${grid}${mark}</svg></td><td>${num(mean, 3)}</td><td>${d && d.diff !== undefined ? `${d.diff > 0 ? "+" : ""}${num(d.diff, 3)}` : ""}</td><td>${d && d.p !== undefined ? (d.p < .001 ? "&lt; 0.001" : num(d.p, 3)) : ""}</td></tr>`;
      };
      $("resTable").tBodies[0].innerHTML = ["raw", "raw_H", "raw_stats", "raw_L", "raw_trueH"].filter(m => R.dqn[m]).map(m => row(m, R.dqn[m].mean, R.dqn[m].ci, R.dqn[m])).join("") + ["queue", "movavg", "ewma", "hhat_lp", "oracle_lp"].filter(m => R.rules[m]).map(m => row(m, R.rules[m])).join("");
      $("resSay").textContent = SAY[key];
    }
    $("resTabs").onchange = draw; return { draw };
  })();

  // ------------------------------------------------------------------ start
  const redraw = () => { mem.draw(); lab.draw(); game.draw(); };
  mem.draw(); game.init(); results.draw(); lab.setup();
  let rz; addEventListener("resize", () => { cancelAnimationFrame(rz); rz = requestAnimationFrame(redraw); });
  if (document.fonts) document.fonts.ready.then(redraw);
})();
