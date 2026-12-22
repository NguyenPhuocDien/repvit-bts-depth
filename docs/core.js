// Tiền xử lý và tô màu dùng chung cho trang web và bài kiểm tra Node. Ảnh vào: RGBA kích thước W×H (đã cắt và đổi cỡ).
const MEAN = [0.485, 0.456, 0.406], STD = [0.229, 0.224, 0.225];
function toTensor(rgba, W, H) {
  const n = W * H, out = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) out[c * n + i] = (rgba[4 * i + c] / 255 - MEAN[c]) / STD[c];
  return out;
}
function percentile(d, q) {
  const step = Math.max(1, Math.floor(d.length / 20000)), s = [];
  for (let i = 0; i < d.length; i += step) s.push(d[i]);
  s.sort((a, b) => a - b); return s[Math.min(s.length - 1, Math.floor(q * (s.length - 1)))];
}
function colorize(d, W, H, LUT, lo, hi) {
  if (lo === undefined) { lo = percentile(d, 0.02); hi = percentile(d, 0.98); }
  const out = new Uint8ClampedArray(4 * W * H);
  for (let i = 0; i < W * H; i++) {
    const t = Math.min(255, Math.max(0, Math.round(255 * (d[i] - lo) / Math.max(hi - lo, 1e-6))));
    out[4 * i] = LUT[3 * t]; out[4 * i + 1] = LUT[3 * t + 1]; out[4 * i + 2] = LUT[3 * t + 2]; out[4 * i + 3] = 255;
  }
  return { rgba: out, lo, hi };
}
if (typeof module !== 'undefined') module.exports = { toTensor, colorize, percentile };
