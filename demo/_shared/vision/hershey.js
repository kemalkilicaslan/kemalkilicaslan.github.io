// Text placed and sized like OpenCV's putText() with its Hershey fonts, for the demos that copy a project's drawing.
// textSize() is cv::getTextSize(): the advance of every character (from OpenCV's font tables) times the scale, plus
// the thickness, rounded half to even. putText() draws with the page's font at the Hershey cap height (21 px at
// scale 1) and stretches it to the Hershey width, so text sits where the project's text sits.
const ADV = {
  SIMPLEX: "@:@FDHJ8>>@J:J:FDDDDDDDDDD::HJHBMBEEECBEF8@EAHFFEFED@FBHDBD>F>FB<CCBCB<CC8:A8NCCCC=A<C@FA@A>8>H",
  DUPLEX: "@;BGCHI9>>@I;I;GDDDDDDDDDD;;HIHCKDDEECBEF9AEAHFFDFDDAFDJDCD>F>FB<DDBDB>DD99C9ODCDD>A;D@HB@B?8?H",
};

// cvRound(): half to even
export const cvRound = (v) => {
  const f = Math.floor(v), d = v - f;
  return d > 0.5 || (d === 0.5 && f % 2 !== 0) ? f + 1 : f;
};

export function textSize(text, scale, thickness = 1, font = "SIMPLEX") {
  const adv = ADV[font];
  let x = 0;
  for (const ch of text) {
    const c = ch.charCodeAt(0);
    x += (adv.charCodeAt(c >= 32 && c < 127 ? c - 32 : 31) - 48) * scale;
  }
  return { width: cvRound(x + thickness), height: cvRound(21 * scale + ((thickness + 1) >> 1)), baseline: cvRound(9 * scale + thickness * 0.5) };
}

// (x, y): the left end of the baseline, as in cv2.putText
export function putText(ctx, text, x, y, scale, color, thickness = 1, font = "SIMPLEX") {
  ctx.save();
  ctx.font = `${thickness >= 2 ? 700 : 500} ${(21 * scale) / 0.71}px system-ui, -apple-system, "Segoe UI", Roboto, sans-serif`;
  const want = textSize(text, scale, thickness, font).width - thickness, have = ctx.measureText(text).width;
  ctx.translate(x, y);
  if (have > 0) ctx.scale(want / have, 1);
  ctx.fillStyle = color;
  ctx.textBaseline = "alphabetic";
  ctx.fillText(text, 0, 0);
  ctx.restore();
}
