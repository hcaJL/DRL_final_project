/* Compares the browser simulator with the Python experiment.  usage: node tools/check.js reference.json
   reference.json comes from: python tools/reference.py /path/to/fractal_bw */
const fs = require("fs"), path = require("path"), vm = require("vm");
const DRL = require("../js/sim.js"), dir = path.join(__dirname, "../data");
globalThis.DRL = DRL;
for (const f of ["traffic.js", "results.js"]) vm.runInThisContext(fs.readFileSync(path.join(dir, f), "utf8"));
for (const f of fs.readdirSync(path.join(dir, "nets"))) vm.runInThisContext(fs.readFileSync(path.join(dir, "nets", f), "utf8"));
const ref = JSON.parse(fs.readFileSync(process.argv[2]));
let worst = 0, n = 0, worstH = 0;
for (const [key, r] of Object.entries(ref)) {
  const s = DRL.traffic[key];
  r.Hhat.forEach((h, i) => { worstH = Math.max(worstH, Math.abs(h - s.Hhat[256 + i * 97])); });
  for (const [id, cost] of Object.entries(r.cost)) {
    const [mode, seed] = id.split("#"), o = DRL.run(s, mode, +seed || 0), d = Math.abs(o.sum[o.n] / o.n - cost);
    worst = Math.max(worst, d); n++;
    if (d > 1e-3) console.log("DIFF", key, id, (o.sum[o.n] / o.n).toFixed(5), cost.toFixed(5));
  }
}
console.log(`${n} runs compared, largest cost difference ${worst.toExponential(2)}, largest H-hat difference ${worstH.toExponential(2)}`);
const u = DRL.rng(1); for (const H of [0.5, 0.7, 0.85]) {
  let h = 0, m = 0, v = 0, k = 200; for (let i = 0; i < k; i++) { const x = DRL.fgn(1024, H, u); h += DRL.dfaHurst(x, 300) / k; for (const y of x) { m += y; v += y * y; } }
  console.log(`fGn generator H=${H}: mean H-hat ${h.toFixed(3)}, sd ${Math.sqrt(v / (k * 1024)).toFixed(3)}`);
}
