// Checks the browser version of the models (rulmodel.js) against PyTorch.
// reference_cases.json holds PyTorch predictions written by export_models.py.
// Usage, from the repository root:   node docs/check_port.js
const path = require('path');
require(path.join(__dirname, 'rulmodel.js'));
const spec = require(path.join(__dirname, 'models.json'));
const cases = require(path.join(__dirname, 'reference_cases.json'));

const predictor = new globalThis.RULPredictor(spec);
let worst = 0;
for (const c of cases) {
  const r = predictor.predict(c.cap, c.efc, c.c_chg, c.c_dis, c.dod);
  for (const key of ['mean', 'low', 'high'])
    r[key].forEach((v, t) => { worst = Math.max(worst, Math.abs(v - c[key][t]) / c[key][t]); });
  const T = c.cap.length - 1;
  console.log(`${c.name.padEnd(14)} browser ${r.mean[T].toFixed(1)} [${r.low[T].toFixed(1)}, ${r.high[T].toFixed(1)}]` +
              `   PyTorch ${c.mean[T].toFixed(1)} [${c.low[T].toFixed(1)}, ${c.high[T].toFixed(1)}]`);
}
console.log(`Largest relative difference: ${worst.toExponential(1)}`);
process.exit(worst < 1e-5 ? 0 : 1);
