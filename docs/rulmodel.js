// Forward pass of the notebook's RULNet / QuantileRULNet (PyTorch) in plain JavaScript.
// LSTM (32 hidden) -> one-head causal self-attention -> [state, context] -> Linear 64->32 -> Swish -> Linear 32->k
(function (root) {
  'use strict';

  function decode(b64) {
    var bin = typeof atob === 'function' ? atob(b64) : Buffer.from(b64, 'base64').toString('binary');
    var bytes = new Uint8Array(bin.length);
    for (var i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    return new Float32Array(bytes.buffer);
  }

  function prepare(m) {
    var w = {};
    Object.keys(m.w).forEach(function (k) { w[k] = { shape: m.w[k].shape, data: decode(m.w[k].data) }; });
    return { mean: m.mean, std: m.std, w: w };
  }

  // y = W x + b, W stored row-major (rows x cols) from offset `row0`
  function affine(W, cols, row0, rows, x, b, b0) {
    var y = new Float64Array(rows);
    for (var r = 0; r < rows; r++) {
      var s = b ? b[b0 + r] : 0, o = (row0 + r) * cols;
      for (var c = 0; c < cols; c++) s += W[o + c] * x[c];
      y[r] = s;
    }
    return y;
  }

  function sigmoid(v) { return 1 / (1 + Math.exp(-v)); }

  function forward(model, xs) {           // xs: array of standardized feature vectors, one per test
    var w = model.w, H = 32, F = xs[0].length, T = xs.length;
    var Wih = w['lstm.weight_ih_l0'].data, Whh = w['lstm.weight_hh_l0'].data;
    var bih = w['lstm.bias_ih_l0'].data, bhh = w['lstm.bias_hh_l0'].data;
    var h = new Float64Array(H), c = new Float64Array(H), states = [];
    for (var t = 0; t < T; t++) {          // gate order in PyTorch: input, forget, cell, output
      var a = affine(Wih, F, 0, 4 * H, xs[t], bih, 0), r = affine(Whh, H, 0, 4 * H, h, bhh, 0);
      var hn = new Float64Array(H), cn = new Float64Array(H);
      for (var j = 0; j < H; j++) {
        var ig = sigmoid(a[j] + r[j]), fg = sigmoid(a[H + j] + r[H + j]);
        var gg = Math.tanh(a[2 * H + j] + r[2 * H + j]), og = sigmoid(a[3 * H + j] + r[3 * H + j]);
        cn[j] = fg * c[j] + ig * gg;
        hn[j] = og * Math.tanh(cn[j]);
      }
      h = hn; c = cn; states.push(hn);
    }
    var Win = w['attention.in_proj_weight'].data, bin = w['attention.in_proj_bias'].data;
    var Wo = w['attention.out_proj.weight'].data, bo = w['attention.out_proj.bias'].data;
    var q = [], k = [], v = [], scale = 1 / Math.sqrt(H);
    for (t = 0; t < T; t++) {
      q.push(affine(Win, H, 0, H, states[t], bin, 0));
      k.push(affine(Win, H, H, H, states[t], bin, H));
      v.push(affine(Win, H, 2 * H, H, states[t], bin, 2 * H));
    }
    var W1 = w['head.0.weight'].data, b1 = w['head.0.bias'].data;
    var W2 = w['head.2.weight'].data, b2 = w['head.2.bias'].data, K = w['head.2.bias'].shape[0];
    var out = [];
    for (t = 0; t < T; t++) {             // step t attends to steps 0..t only
      var scores = [], mx = -Infinity;
      for (j = 0; j <= t; j++) {
        var s = 0;
        for (var d = 0; d < H; d++) s += q[t][d] * k[j][d];
        s *= scale; scores.push(s); if (s > mx) mx = s;
      }
      var z = 0;
      for (j = 0; j <= t; j++) { scores[j] = Math.exp(scores[j] - mx); z += scores[j]; }
      var ctx = new Float64Array(H);
      for (j = 0; j <= t; j++) for (d = 0; d < H; d++) ctx[d] += scores[j] / z * v[j][d];
      var att = affine(Wo, H, 0, H, ctx, bo, 0);
      var cat = new Float64Array(2 * H);
      cat.set(states[t], 0); cat.set(att, H);
      var hid = affine(W1, 2 * H, 0, 32, cat, b1, 0);
      for (j = 0; j < 32; j++) hid[j] = hid[j] * sigmoid(hid[j]);   // Swish (SiLU)
      out.push(Array.from(affine(W2, 32, 0, K, hid, b2, 0)));
    }
    return out;                            // T x K, log RUL
  }

  function features(capPct, efc, cond, ratedAh) {
    var cap = capPct.map(function (p) { return p / 100 * ratedAh; });
    return cap.map(function (cv, t) {
      var slope = t >= 2 ? (cap[t] - cap[t - 2]) / (efc[t] - efc[t - 2]) : 0;
      return [cv, efc[t], cap[0] - cv, slope, cond[0], cond[1], cond[2]];
    });
  }

  function Predictor(spec) {
    this.point = spec.point.map(prepare);
    this.quantile = spec.quantile.map(prepare);
    this.range = spec.cond_range;
    this.ratedAh = spec.rated_ah;
  }

  // capPct: capacity in % of rated, oldest first; efc: EFC used before each test; dod as a fraction
  Predictor.prototype.predict = function (capPct, efc, cChg, cDis, dod) {
    if (!capPct.length || capPct.length !== efc.length) throw new Error('Give one EFC value for every capacity value.');
    for (var i = 1; i < efc.length; i++) if (!(efc[i] > efc[i - 1])) throw new Error('EFC used must increase from one test to the next.');
    var names = ['c_chg', 'c_dis', 'dod'], raw = [cChg, cDis, dod], cond = [], clipped = [];
    for (i = 0; i < 3; i++) {
      var lo = this.range[names[i]][0], hi = this.range[names[i]][1], v = Math.min(Math.max(raw[i], lo), hi);
      if (Math.abs(v - raw[i]) > 1e-9) clipped.push({ name: names[i], value: raw[i], used: v, lo: lo, hi: hi });
      cond.push(v);
    }
    var feats = features(capPct, efc, cond, this.ratedAh), T = feats.length;
    function scaled(m) { return feats.map(function (f) { return f.map(function (x, j) { return (x - m.mean[j]) / m.std[j]; }); }); }
    var mean = new Array(T).fill(0), low = new Array(T).fill(0), high = new Array(T).fill(0);
    this.point.forEach(function (m) {
      forward(m, scaled(m)).forEach(function (o, t) { mean[t] += Math.exp(o[0]); });
    });
    this.quantile.forEach(function (m) {
      forward(m, scaled(m)).forEach(function (o, t) {
        var s = o.slice().sort(function (a, b) { return a - b; });   // sorting stops the quantiles from crossing
        low[t] += Math.exp(s[0]); high[t] += Math.exp(s[2]);
      });
    });
    var np = this.point.length, nq = this.quantile.length;
    return {
      mean: mean.map(function (v) { return v / np; }),
      low: low.map(function (v) { return v / nq; }),
      high: high.map(function (v) { return v / nq; }),
      clipped: clipped
    };
  };

  root.RULPredictor = Predictor;
})(typeof window !== 'undefined' ? window : globalThis);
