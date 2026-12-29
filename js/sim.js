/* Simulation core: a line-by-line port of the Python experiment (env.py, features.py, traffic.py, baselines.py).
   Runs in the browser and in Node (used by tools/check.js to compare against the Python results). */
(function (root) {
  "use strict";
  const MU = 10, SIGMA = 4, L = 256, W = 8, STRIDE = 8, B = 30;
  const ALPHA = 1, BETA = 2, GAMMA_DROP = 5;
  const LEVELS = [6, 8, 10, 12, 14, 16, 18];
  const K_LAGS = 64;

  const DRL = root.DRL = root.DRL || {};
  DRL.nets = {}; DRL.traffic = {};

  // ---------------------------------------------------------------- data loading
  function bytes(b64) {
    if (typeof Buffer !== "undefined") return new Uint8Array(Buffer.from(b64, "base64"));
    const s = atob(b64), u = new Uint8Array(s.length);
    for (let i = 0; i < s.length; i++) u[i] = s.charCodeAt(i);
    return u;
  }
  const floats = b64 => new Float32Array(bytes(b64).slice().buffer);

  DRL.addNet = (mode, seed, shapes, b64) => {
    const f = floats(b64); let p = 0;
    DRL.nets[mode + "_" + seed] = shapes.map(([o, i]) => {
      const layer = { o, i, W: f.subarray(p, p + o * i), b: f.subarray(p + o * i, p + o * i + o) };
      p += o * i + o; return layer;
    });
  };
  DRL.addTraffic = (key, seg, b64) => {
    const a = Float64Array.from(floats(b64));
    let H = null;
    if (seg) {
      H = new Float64Array(a.length);
      seg.forEach(([s, h], k) => H.fill(h, s, k + 1 < seg.length ? seg[k + 1][0] : a.length));
    }
    DRL.traffic[key] = makeSeries(a, H);
  };

  // ---------------------------------------------------------------- features (causal, updated every 8 slots)
  function dfaHurst(x, off) {
    const scales = [4, 8, 16, 32, 64], Y = new Float64Array(L);
    let m = 0; for (let i = 0; i < L; i++) m += x[off + i]; m /= L;
    let c = 0; for (let i = 0; i < L; i++) { c += x[off + i] - m; Y[i] = c; }
    const lf = [], ls = [];
    for (const s of scales) {
      const ns = Math.floor(L / s), xm = (s - 1) / 2; let sxx = 0, ss = 0;
      for (let j = 0; j < s; j++) sxx += (j - xm) * (j - xm);
      for (let k = 0; k < ns; k++) {
        let ym = 0, sxy = 0;
        for (let j = 0; j < s; j++) ym += Y[k * s + j]; ym /= s;
        for (let j = 0; j < s; j++) sxy += Y[k * s + j] * (j - xm);
        const sl = sxy / sxx;
        for (let j = 0; j < s; j++) { const r = Y[k * s + j] - ym - sl * (j - xm); ss += r * r; }
      }
      lf.push(Math.log(Math.sqrt(ss / (ns * s)) + 1e-12)); ls.push(Math.log(s));
    }
    const a = ls.reduce((p, q) => p + q) / 5, b = lf.reduce((p, q) => p + q) / 5;
    let n = 0, d = 0; for (let i = 0; i < 5; i++) { n += (ls[i] - a) * (lf[i] - b); d += (ls[i] - a) ** 2; }
    return n / d;
  }

  function makeSeries(a, H) {
    const T = a.length, Hhat = new Float64Array(T).fill(0.5), rho1 = new Float64Array(T), cv = new Float64Array(T).fill(SIGMA / MU);
    for (let i = 0; i + L < T; i += STRIDE) {
      const h = dfaHurst(a, i);
      let m = 0; for (let j = 0; j < L; j++) m += a[i + j]; m /= L;
      let v = 0, r = 0;
      for (let j = 0; j < L; j++) { const d = a[i + j] - m; v += d * d; if (j) r += d * (a[i + j - 1] - m); }
      const t1 = Math.min(i + L + STRIDE, T);
      Hhat.fill(h, i + L, t1); rho1.fill(r / (v + 1e-12), i + L, t1); cv.fill(Math.sqrt(v / L) / (m + 1e-9), i + L, t1);
    }
    return { a, H, Hhat, rho1, cv, T };
  }

  // ---------------------------------------------------------------- fractional Gaussian noise (Davies-Harte)
  const autocov = (k, H) => { k = Math.abs(k); return 0.5 * ((k + 1) ** (2 * H) - 2 * k ** (2 * H) + Math.abs(k - 1) ** (2 * H)); };

  function fft(re, im) {
    const n = re.length;
    for (let i = 1, j = 0; i < n; i++) {
      let bit = n >> 1; for (; j & bit; bit >>= 1) j ^= bit; j ^= bit;
      if (i < j) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]]; }
    }
    for (let len = 2; len <= n; len <<= 1) {
      const ang = -2 * Math.PI / len, h = len >> 1;
      for (let k = 0; k < h; k++) {
        const wr = Math.cos(ang * k), wi = Math.sin(ang * k);
        for (let i = k; i < n; i += len) {
          const j = i + h, xr = re[j] * wr - im[j] * wi, xi = re[j] * wi + im[j] * wr;
          re[j] = re[i] - xr; im[j] = im[i] - xi; re[i] += xr; im[i] += xi;
        }
      }
    }
  }
  function rng(seed) { let s = seed >>> 0; return () => { s = (s + 0x6D2B79F5) | 0; let t = Math.imul(s ^ (s >>> 15), 1 | s); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
  const normal = u => Math.sqrt(-2 * Math.log(1 - u())) * Math.cos(2 * Math.PI * u());

  function fgn(n, H, u) {
    const out = new Float64Array(n);
    if (Math.abs(H - 0.5) < 1e-9) { for (let i = 0; i < n; i++) out[i] = normal(u); return out; }
    let m = 1; while (m < 2 * (n - 1)) m *= 2;
    const re = new Float64Array(m), im = new Float64Array(m);
    for (let i = 0; i <= m / 2; i++) { re[i] = autocov(i, H); if (i && i < m / 2) re[m - i] = re[i]; }
    fft(re, im);
    for (let i = 0; i < m; i++) { const s = Math.sqrt(Math.max(re[i], 0) / m); re[i] = s * normal(u); im[i] = s * normal(u); }
    fft(re, im);
    return re.slice(0, n);
  }
  function customTraffic(H, T, seed) {
    const g = fgn(T, H, rng(seed)), a = new Float64Array(T);
    for (let i = 0; i < T; i++) a[i] = Math.max(0, MU + SIGMA * g[i]);
    return makeSeries(a, new Float64Array(T).fill(H));
  }

  // ---------------------------------------------------------------- rule: best linear prediction for fGn (Levinson recursion)
  const phiCache = {};
  function lpCoeffs(H) {
    const key = Math.round(H * 1000) / 1000;
    if (phiCache[key]) return phiCache[key];
    let phi = new Float64Array(K_LAGS);
    if (Math.abs(key - 0.5) >= 1e-6) {
      const r = Array.from({ length: K_LAGS + 1 }, (_, k) => autocov(k, key));
      let v = r[0]; phi = [];
      for (let k = 0; k < K_LAGS; k++) {
        let s = r[k + 1]; for (let j = 0; j < k; j++) s -= phi[j] * r[k - j];
        const c = s / v, old = phi.slice();
        for (let j = 0; j < k; j++) phi[j] = old[j] - c * old[k - 1 - j];
        phi.push(c); v *= 1 - c * c;
      }
    }
    return phiCache[key] = phi;
  }

  // ---------------------------------------------------------------- policies: (series, t, q, cPrev) -> index into LEVELS
  function dqnPolicy(mode, seed) {
    const net = DRL.nets[mode + "_" + seed], nRaw = mode === "raw_L" ? L : W;
    const buf = [new Float64Array(net[0].i), ...net.map(l => new Float64Array(l.o))], f32 = new Float32Array(1);
    // column-major copies: skipping inactive ReLU units makes inference about 3x faster
    net.forEach(l => { if (!l.C) { l.C = new Float64Array(l.o * l.i); for (let o = 0; o < l.o; o++) for (let i = 0; i < l.i; i++) l.C[i * l.o + o] = l.W[o * l.i + i]; } });
    const set = (i, v) => { f32[0] = Math.max(-10, Math.min(10, v)); buf[0][i] = f32[0]; };
    return (s, t, q, c) => {
      for (let i = 0; i < nRaw; i++) set(i, (s.a[t - nRaw + i] - MU) / SIGMA);
      set(nRaw, q / B); set(nRaw + 1, (c - 12) / 4);
      if (mode === "raw_H") set(nRaw + 2, (s.Hhat[t] - 0.5) / 0.25);
      if (mode === "raw_stats") { set(nRaw + 2, s.rho1[t] / 0.5); set(nRaw + 3, (s.cv[t] - SIGMA / MU) / 0.1); }
      if (mode === "raw_trueH") set(nRaw + 2, (s.H[t - 1] - 0.5) / 0.25);
      for (let k = 0; k < net.length; k++) {
        const { o: no, i: ni, C, b } = net[k], x = buf[k], y = buf[k + 1];
        for (let o = 0; o < no; o++) y[o] = b[o];
        for (let i = 0; i < ni; i++) { const v = x[i]; if (v !== 0) for (let o = 0, p = i * no; o < no; o++) y[o] += C[p + o] * v; }
        if (k < net.length - 1) for (let o = 0; o < no; o++) if (y[o] < 0) y[o] = 0;
      }
      const y = buf[net.length];
      let best = 0; for (let i = 1; i < y.length; i++) if (y[i] > y[best]) best = i;
      return best;
    };
  }
  function rulePolicy(kind, params) {
    if (kind === "fixed") return () => params;
    const [tau, margin] = params, lam = 0.3; let ew = null, ewT = -1;
    return (s, t, q) => {
      let pred = MU;
      const avg = () => { let m = 0; for (let i = t - W; i < t; i++) m += s.a[i]; return m / W; };
      if (kind === "movavg") pred = avg();
      if (kind === "ewma") { if (ewT !== t - 1) ew = avg(); ew = lam * s.a[t - 1] + (1 - lam) * ew; ewT = t; pred = ew; }
      if (kind === "hhat_lp" || kind === "oracle_lp") {
        const phi = lpCoeffs(kind === "oracle_lp" ? s.H[t - 1] : Math.max(0.5, Math.min(0.95, s.Hhat[t])));
        pred = MU; for (let i = 0; i < K_LAGS; i++) pred += phi[i] * (s.a[t - 1 - i] - MU);
      }
      const target = pred + q / tau + margin, i = LEVELS.findIndex(l => l >= target);
      return i < 0 ? LEVELS.length - 1 : i;
    };
  }
  DRL.ruleParams = { queue: [1, 2], movavg: [1, 1], ewma: [1, 1], hhat_lp: [1, 1], oracle_lp: [1, 1], fixed: 5 };
  const policy = (id, seed) => id.startsWith("raw") ? dqnPolicy(id, seed) : rulePolicy(id, DRL.ruleParams[id]);

  // ---------------------------------------------------------------- one slot of the queue
  function step(q, a, c) {
    const back = q + a; let qn = back - Math.min(back, c); const drop = Math.max(0, qn - B);
    qn = Math.min(qn, B);
    return { q: qn, drop, cost: ALPHA * c + BETA * qn + GAMMA_DROP * drop };
  }
  /* run one policy over slots [t0, t1); returns per-slot arrays indexed from t0 */
  function run(s, id, seed, t0 = L, t1 = s.T) {
    const n = t1 - t0, pi = policy(id, seed), r = { t0, n, c: new Float32Array(n), q: new Float32Array(n), drop: new Float32Array(n), sum: new Float64Array(n + 1), sc: new Float64Array(n + 1), sq: new Float64Array(n + 1), sd: new Float64Array(n + 1) };
    let q = 0, c = 12;
    for (let i = 0; i < n; i++) {
      c = LEVELS[pi(s, t0 + i, q, c)];
      const o = step(q, s.a[t0 + i], c); q = o.q;
      r.c[i] = c; r.q[i] = q; r.drop[i] = o.drop;
      r.sum[i + 1] = r.sum[i] + o.cost; r.sc[i + 1] = r.sc[i] + ALPHA * c; r.sq[i + 1] = r.sq[i] + BETA * q; r.sd[i + 1] = r.sd[i] + GAMMA_DROP * o.drop;
    }
    return r;
  }

  Object.assign(DRL, { MU, SIGMA, L, B, LEVELS, bytes, rng, fgn, dfaHurst, makeSeries, customTraffic, run, step, policy });
  if (typeof module !== "undefined") module.exports = DRL;
})(typeof window !== "undefined" ? window : globalThis);
