// The trained network from airtime/model.py, written out in plain JavaScript.
// tests/test_demo.py checks that it gives the same answers as PyTorch.
function airTimeModel(shapes, base64) {
  const bytes = Uint8Array.from(atob(base64), c => c.charCodeAt(0)), half = new Uint16Array(bytes.buffer), W = {};
  const wide = h => {
    const sign = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, f = h & 1023;
    return sign * (e ? 2 ** (e - 15) * (1 + f / 1024) : 2 ** -14 * (f / 1024));
  };
  let at = 0;
  for (const [name, size] of shapes) { W[name] = Float64Array.from(half.subarray(at, at + size), wide); at += size; }

  const sigmoid = x => 1 / (1 + Math.exp(-x));
  const gelu = x => {
    const z = Math.abs(x) / Math.SQRT2, t = 1 / (1 + 0.3275911 * z);
    const erf = 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-z * z);
    return x * 0.5 * (1 + Math.sign(x) * erf);
  };
  const times = (w, b, x) => {
    const out = new Float64Array(b.length), n = x.length;
    for (let i = 0; i < out.length; i++) { let s = b[i]; for (let j = 0; j < n; j++) s += w[i * n + j] * x[j]; out[i] = s; }
    return out;
  };
  const linear = (name, x) => times(W[name + '.weight'], W[name + '.bias'], x);
  const add = (a, b) => a.map((v, i) => v + b[i]);
  const norm = (name, x) => {
    const mean = x.reduce((s, v) => s + v, 0) / x.length, sd = Math.sqrt(x.reduce((s, v) => s + (v - mean) ** 2, 0) / x.length + 1e-5);
    return x.map((v, i) => (v - mean) / sd * W[name + '.weight'][i] + W[name + '.bias'][i]);
  };
  const width = W['join.0.bias'].length, heads = 4, size = width / heads;

  const gru = steps => {
    let h = new Float64Array(width);
    for (const x of steps) {
      const a = times(W['motion.weight_ih_l0'], W['motion.bias_ih_l0'], x), b = times(W['motion.weight_hh_l0'], W['motion.bias_hh_l0'], h);
      h = h.map((old, i) => {
        const reset = sigmoid(a[i] + b[i]), keep = sigmoid(a[width + i] + b[width + i]);
        return (1 - keep) * Math.tanh(a[2 * width + i] + reset * b[2 * width + i]) + keep * old;
      });
    }
    return h;
  };
  const attend = (name, xs) => {
    const qkv = xs.map(x => times(W[name + '.in_proj_weight'], W[name + '.in_proj_bias'], x));
    return xs.map((_, i) => {
      const mixed = new Float64Array(width);
      for (let h = 0; h < heads; h++) {
        const from = h * size, score = qkv.map(o => { let s = 0; for (let d = from; d < from + size; d++) s += qkv[i][d] * o[width + d]; return s / Math.sqrt(size); });
        const top = Math.max(...score), e = score.map(s => Math.exp(s - top)), sum = e.reduce((a, b) => a + b, 0);
        qkv.forEach((o, j) => { for (let d = from; d < from + size; d++) mixed[d] += e[j] / sum * o[2 * width + d]; });
      }
      return linear(name + '.out_proj', mixed);
    });
  };

  // players: [{role, history: [[x, y, vx, vy, facing_x, facing_y] * 10]}], ball: [x, y], frames: air time in tenths of a second.
  return (players, ball, frames) => {
    let z = players.map(p => {
      const now = p.history[p.history.length - 1], gap = [ball[0] - now[0], ball[1] - now[1]], role = [0, 0, 0, 0];
      role[p.role] = 1;
      const motion = p.history.map(h => [(h[0] - now[0]) / 5, (h[1] - now[1]) / 5, h[2] / 8, h[3] / 8, h[4], h[5], 1]);
      const fixed = [...role, gap[0] / 15, gap[1] / 15, now[0] / 120, now[1] / 53.3, Math.hypot(...gap) / (frames / 10) / 10, frames / 20];
      return linear('join.0', [...gru(motion), ...fixed]).map(gelu);
    });
    for (let l = 0; W[`interact.layers.${l}.linear1.bias`]; l++) {
      const n = `interact.layers.${l}`, a = attend(n + '.self_attn', z.map(x => norm(n + '.norm1', x)));
      z = z.map((x, i) => add(x, a[i]));
      z = z.map(x => add(x, linear(n + '.linear2', linear(n + '.linear1', norm(n + '.norm2', x)).map(v => Math.max(0, v)))));
    }
    return players.map((p, i) => {
      const now = p.history[p.history.length - 1], path = [];
      for (let f = 1; f <= frames; f++) {
        const s = f / 10, u = f / frames;
        const fix = linear('decode.4', linear('decode.2', linear('decode.0', [...z[i], s, u, u * u]).map(gelu)).map(gelu));
        path.push([now[0] + (now[2] + fix[0]) * s, now[1] + (now[3] + fix[1]) * s]);
      }
      return path;
    });
  };
}
if (typeof module !== 'undefined') module.exports = airTimeModel;
