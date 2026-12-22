// The frame rate that OpenCV's VideoCapture reports for an MP4 or MOV file (CAP_PROP_FPS): FFmpeg's avg_frame_rate,
// the number of video samples times the track's timescale over the sum of their durations in the 'stts' box,
// reduced as av_reduce() does. The browser only gives the time of each frame, so a demo whose project computes
// speeds or times from CAP_PROP_FPS reads it here. Returns null for other files.

const BOX_HEADER = 8;

function fourcc(dv, at) {
  return String.fromCharCode(dv.getUint8(at), dv.getUint8(at + 1), dv.getUint8(at + 2), dv.getUint8(at + 3));
}

// the boxes inside [start, end) of a DataView: [{ type, start (of the content), end }]
function boxes(dv, start, end) {
  const out = [];
  for (let pos = start; pos + BOX_HEADER <= end; ) {
    let size = dv.getUint32(pos), head = BOX_HEADER;
    if (size === 1) (size = Number(dv.getBigUint64(pos + 8))), (head = 16);
    else if (size === 0) size = end - pos;
    if (size < head || pos + size > end) break;
    out.push({ type: fourcc(dv, pos + 4), start: pos + head, end: pos + size });
    pos += size;
  }
  return out;
}

const child = (dv, box, type) => boxes(dv, box.start, box.end).find((b) => b.type === type);

// av_reduce(): num / den with both at most max, by continued fractions when they do not fit
function avReduce(num, den, max = 2147483647n) {
  const gcd = (a, b) => (b ? gcd(b, a % b) : a);
  const g = gcd(num, den);
  if (g) (num /= g), (den /= g);
  let a0 = [0n, 1n], a1 = [1n, 0n];
  if (num <= max && den <= max) return [num, den];
  while (den) {
    let x = num / den;
    const next = num - den * x, a2n = x * a1[0] + a0[0], a2d = x * a1[1] + a0[1];
    if (a2n > max || a2d > max) {
      if (a1[0]) x = (max - a0[0]) / a1[0];
      if (a1[1]) {
        const y = (max - a0[1]) / a1[1];
        if (y < x) x = y;
      }
      if (den * (2n * x * a1[1] + a0[1]) > num * a1[1]) a1 = [x * a1[0] + a0[0], x * a1[1] + a0[1]];
      break;
    }
    a0 = a1;
    a1 = [a2n, a2d];
    num = den;
    den = next;
  }
  return a1;
}

export async function mp4FrameRate(file) {
  if (!file?.size) return null;
  try {
    // the top-level boxes, read header by header (the media data can be gigabytes) until the movie box
    let moov = null;
    for (let pos = 0; pos + BOX_HEADER <= file.size; ) {
      const h = new DataView(await file.slice(pos, pos + 16).arrayBuffer());
      let size = h.getUint32(0), head = BOX_HEADER;
      if (size === 1) (size = Number(h.getBigUint64(8))), (head = 16);
      else if (size === 0) size = file.size - pos;
      if (size < head) return null;
      if (fourcc(h, 4) === "moov") {
        moov = new DataView(await file.slice(pos, pos + size).arrayBuffer());
        break;
      }
      pos += size;
    }
    if (!moov) return null;
    const top = boxes(moov, 0, moov.byteLength)[0];
    for (const trak of boxes(moov, top.start, top.end).filter((b) => b.type === "trak")) {
      const mdia = child(moov, trak, "mdia"), hdlr = mdia && child(moov, mdia, "hdlr");
      if (!hdlr || fourcc(moov, hdlr.start + 8) !== "vide") continue;
      const mdhd = child(moov, mdia, "mdhd"), version = moov.getUint8(mdhd.start);
      const timescale = BigInt(moov.getUint32(mdhd.start + (version === 1 ? 20 : 12)));
      const minf = child(moov, mdia, "minf"), stbl = minf && child(moov, minf, "stbl"), stts = stbl && child(moov, stbl, "stts");
      if (!stts) return null;
      const entries = moov.getUint32(stts.start + 4);
      let frames = 0n, duration = 0n;
      for (let i = 0, at = stts.start + 8; i < entries && at + 8 <= stts.end; i++, at += 8) {
        const count = BigInt(moov.getUint32(at)), delta = BigInt(moov.getUint32(at + 4));
        frames += count;
        duration += count * delta;
      }
      if (!(frames > 0n && duration > 0n && timescale > 0n)) return null;
      const [n, d] = avReduce(timescale * frames, duration);
      return Number(n) / Number(d);
    }
  } catch {
    return null;
  }
  return null;
}
