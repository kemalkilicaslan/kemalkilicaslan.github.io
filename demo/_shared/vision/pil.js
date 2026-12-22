// Pillow's Image.resize(size, Image.BILINEAR) on one 8-bit channel, step for step as Resample.c computes it (the
// coefficients, their 22-bit fixed point form, the horizontal pass and then the vertical one), so that a demo feeds a
// model the same pixels as torchvision's Resize does in Python. Ultralytics' classification models resize this way.
const PRECISION_BITS = 22, ONE = 2 ** PRECISION_BITS;

function coeffs(inSize, outSize) {
  const scale = inSize / outSize, filterscale = Math.max(scale, 1), support = filterscale; // bilinear support is 1
  const ksize = Math.ceil(support) * 2 + 1, kk = new Int32Array(outSize * ksize), bounds = new Int32Array(outSize * 2);
  const w = new Float64Array(ksize);
  for (let xx = 0; xx < outSize; xx++) {
    const center = (xx + 0.5) * scale, ss = 1 / filterscale;
    const xmin = Math.max(Math.trunc(center - support + 0.5), 0);
    const xmax = Math.min(Math.trunc(center + support + 0.5), inSize) - xmin;
    let ww = 0;
    for (let x = 0; x < xmax; x++) {
      const t = Math.abs((x + xmin - center + 0.5) * ss);
      w[x] = t < 1 ? 1 - t : 0;
      ww += w[x];
    }
    for (let x = 0; x < xmax; x++) {
      const v = ww !== 0 ? w[x] / ww : w[x];
      kk[xx * ksize + x] = v < 0 ? Math.trunc(-0.5 + v * ONE) : Math.trunc(0.5 + v * ONE);
    }
    bounds[2 * xx] = xmin;
    bounds[2 * xx + 1] = xmax;
  }
  return { ksize, kk, bounds };
}

const clip8 = (v) => (v >= ONE * 256 ? 255 : v <= 0 ? 0 : Math.floor(v / ONE));

// src: Uint8Array of w x h gray pixels (row by row); returns a Uint8Array of ow x oh pixels
export function pilResize(src, w, h, ow, oh) {
  if (ow === w && oh === h) return Uint8Array.from(src);
  const H = coeffs(w, ow), V = coeffs(h, oh);
  let img = src, iw = w;
  let rows = 0; // first source row the vertical pass reads
  if (ow !== w) {
    // only the rows the vertical pass uses are resized horizontally
    const first = V.bounds[0], last = V.bounds[2 * oh - 2] + V.bounds[2 * oh - 1];
    const tmp = new Uint8Array(ow * (last - first));
    for (let y = 0; y < last - first; y++) {
      const row = (y + first) * w;
      for (let xx = 0; xx < ow; xx++) {
        const xmin = H.bounds[2 * xx], xmax = H.bounds[2 * xx + 1], k = xx * H.ksize;
        let ss = ONE / 2;
        for (let x = 0; x < xmax; x++) ss += src[row + xmin + x] * H.kk[k + x];
        tmp[y * ow + xx] = clip8(ss);
      }
    }
    img = tmp;
    iw = ow;
    rows = first;
  }
  if (oh === h) return img;
  const out = new Uint8Array(ow * oh);
  for (let yy = 0; yy < oh; yy++) {
    const ymin = V.bounds[2 * yy] - rows, ymax = V.bounds[2 * yy + 1], k = yy * V.ksize;
    for (let xx = 0; xx < ow; xx++) {
      let ss = ONE / 2;
      for (let y = 0; y < ymax; y++) ss += img[(ymin + y) * iw + xx] * V.kk[k + y];
      out[yy * ow + xx] = clip8(ss);
    }
  }
  return out;
}

// torchvision's Resize(size) (the short side to size, the long side to int(size * long / short)) and CenterCrop(size)
// on a gray image, as Ultralytics' classify transforms apply them
export function resizeCenterCrop(src, w, h, size) {
  const short = Math.min(w, h), long = Math.max(w, h);
  const nl = Math.trunc((size * long) / short);
  const [nw, nh] = w <= h ? [size, nl] : [nl, size];
  const r = pilResize(src, w, h, nw, nh);
  if (nw === size && nh === size) return r;
  // crop_top = int(round((h - size) / 2.0)), Python's round: a half goes to the even neighbour
  const pyRound = (v) => {
    const f = Math.floor(v), d = v - f;
    return d > 0.5 || (d === 0.5 && f % 2 !== 0) ? f + 1 : f;
  };
  const top = pyRound((nh - size) / 2), left = pyRound((nw - size) / 2), out = new Uint8Array(size * size);
  for (let y = 0; y < size; y++) out.set(r.subarray((y + top) * nw + left, (y + top) * nw + left + size), y * size);
  return out;
}

// Pillow's Image.resize(size, Image.NEAREST), as Keras' load_img(path, target_size=...) resizes by default: the source
// position of every output column and row is accumulated in double precision from half a step, as ImagingScaleAffine
// in Geometry.c does, and truncated. src: w x h pixels of ch interleaved 8-bit channels; returns ow x oh of the same.
export function pilNearest(src, w, h, ow, oh, ch = 4) {
  if (ow === w && oh === h) return Uint8Array.from(src);
  const at = (n, size, step) => {
    const tab = new Int32Array(n);
    let v = step * 0.5;
    for (let i = 0; i < n; i++, v += step) {
      const c = v < 0 ? -1 : Math.trunc(v);
      tab[i] = c >= 0 && c < size ? c : -1;
    }
    return tab;
  };
  const xs = at(ow, w, w / ow), ys = at(oh, h, h / oh), out = new Uint8Array(ow * oh * ch);
  for (let y = 0; y < oh; y++) {
    if (ys[y] < 0) continue;
    const row = ys[y] * w;
    for (let x = 0; x < ow; x++) {
      if (xs[x] < 0) continue;
      const s = (row + xs[x]) * ch, o = (y * ow + x) * ch;
      for (let c = 0; c < ch; c++) out[o + c] = src[s + c];
    }
  }
  return out;
}
