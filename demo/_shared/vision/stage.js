// The video stage of the demos: opens a video, photo or camera, hands every frame to the demo, and lets the user
// drag the corners of the demo's regions and lines on top of the picture.
//
// Video files are processed frame by frame, as cv2.VideoCapture reads them: the frame interval is measured from the
// first frames (requestVideoFrameCallback, played slowly), then the video is stepped by seeking to the middle of each
// frame in turn, the demo runs its model on it, and the next frame follows, never faster than the video plays.
// No frame is skipped or shown twice when the model is slower than the video (pausing a playing video drops frames
// when the page draws a lot), and every frame carries its own media time, so speeds and durations stay right on slow
// devices. Files never leave the browser.

const fmt = (s) => (Number.isFinite(s) ? `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}` : "0:00");

// Why the camera did not start, in words, and what to do about it on this device
// picture: the camera was granted but its video did not play
function cameraTrouble(e, picture = false) {
  const ua = navigator.userAgent, platform = navigator.platform || "";
  const ios = /iPhone|iPad|iPod/.test(ua) || (platform === "MacIntel" && navigator.maxTouchPoints > 1);
  const android = /Android/.test(ua);
  const mac = !ios && /Mac/.test(platform);
  const win = /Win/.test(platform);
  const name = picture ? "" : e?.name || "";
  if (name === "NotAllowedError" || name === "PermissionDeniedError") {
    if (/system/i.test(e.message || "")) {
      return {
        short: "the device settings block it for this browser",
        text: mac
          ? "macOS has not given this browser the camera. Open System Settings › Privacy & Security › Camera, turn your browser on, then quit and reopen the browser."
          : win
            ? "Windows has not given this browser the camera. Open Settings › Privacy & security › Camera and allow it for desktop apps, then reopen the browser."
            : "The device settings block the camera for this browser. Allow it there, then reopen the browser.",
      };
    }
    return {
      short: "camera access was blocked",
      text: ios
        ? "Allow the camera for this site: in Safari, tap the page menu at the left of the address bar › Website Settings › Camera › Allow (or Settings › Apps › Safari › Camera), then try again."
        : android
          ? "Allow the camera for this site: tap the icon at the left of the address bar › Permissions › Camera, then try again."
          : "Allow the camera for this site: click the icon at the left of the address bar, set Camera to Allow, then try again.",
    };
  }
  if (name === "NotReadableError" || name === "TrackStartError" || name === "AbortError") {
    return { short: "the camera could not start", text: "Another app or browser tab is probably using the camera (FaceTime, Zoom, Teams, another demo tab). Close it and try again." };
  }
  if (name === "NotFoundError" || name === "DevicesNotFoundError" || name === "OverconstrainedError") {
    return { short: "no camera was found", text: "The browser found no camera on this device. Connect one, or open a photo or video instead." };
  }
  if (name === "SecurityError") {
    return { short: "this page does not allow the camera", text: "The page that shows this demo does not allow the camera. Open the demo on its own page and try again." };
  }
  if (name === "NoMediaDevices") {
    return { short: "this browser cannot use the camera here", text: "Browsers allow the camera only on secure (https) pages. Open the demo over https, in an up-to-date browser." };
  }
  return { short: "its picture did not start", text: "The camera turned on, but the browser did not show its picture. Reload the page and try again; if it keeps happening, try another browser." };
}

export class Stage {
  // draw: the user places the points of the shapes (see setShapes); onActive(key): the shape being edited changed;
  // waitFor(): what is still to be placed (a message) or null, a video does not play until it is null
  constructor({ pane, view, overlay, onFrame, onReset, onShapes, onActive, onStatus, waitFor, ui = {}, maxWidth = 1920, placeholder = [1920, 1080], emptyText = "", draw = false }) {
    Object.assign(this, { pane, view, overlay, onFrame, onReset, onShapes, onActive, onStatus, waitFor, ui, maxWidth, emptyText, draw });
    this.active = null; // key of the shape that a click adds a point to
    this.gaps = []; // places of points deleted from the middle of a shape: [{ si, pi }]
    this.selected = null; // [shape index, point index] of the point clicked last
    this.vctx = view.getContext("2d");
    this.octx = overlay.getContext("2d");
    this.frame = document.createElement("canvas");
    this.fctx = this.frame.getContext("2d", { willReadFrequently: true });
    this.shapes = [];
    this.kind = null; // video | image | camera
    this.playing = false;
    this.video = null;
    this.stream = null;
    this.facing = null; // the camera in use: "user" (front) or "environment" (back) on phones and tablets, else null
    this.deviceId = null; // and its id
    this.cameraIds = []; // the cameras of the device, known once one of them is on
    this.switching = false;
    this.fps = 30;
    this.step = 1 / 30; // seconds between frames
    this.t0 = 0; // media time of the first frame
    this.next = 0; // index of the next frame to process
    this.current = null; // the frame being processed
    this.lastMedia = null;
    this.rate = 0;
    this.processed = 0;
    this.interval = this.lastWall = this.frameStart = 0;
    this.drag = null;
    this.setSize(...placeholder);
    this.drawEmpty();
    this.#bindEditor();
    this.#bindUi();
    new ResizeObserver(() => this.drawOverlay()).observe(overlay);
    window.addEventListener("themechange", () => {
      if (!this.kind) this.drawEmpty();
      this.drawOverlay();
    });
  }

  get width() {
    return this.frame.width;
  }
  get height() {
    return this.frame.height;
  }
  // the front camera is shown as a mirror image, the way people see themselves in a mirror; the back camera as it is.
  // A camera that does not say which way it faces (most computer webcams) faces the user and counts as a front camera.
  // The demos work on the frame as it is shown, so their boxes and points sit on the mirrored picture.
  get mirrored() {
    return this.kind === "camera" && this.facing !== "environment";
  }

  setSize(w, h) {
    const k = Math.min(1, this.maxWidth / w);
    this.frame.width = this.view.width = Math.round(w * k);
    this.frame.height = this.view.height = Math.round(h * k);
    this.pane.style.setProperty("--aspect", `${this.frame.width} / ${this.frame.height}`);
  }

  status(text) {
    this.onStatus?.(text);
  }

  // a message on top of the picture (why the camera did not start); notice(null) removes it
  notice(title, text = "", detail = "") {
    this.noticeEl?.remove();
    this.noticeEl = null;
    if (!title) return;
    const box = document.createElement("div");
    box.className = "stage-notice";
    box.setAttribute("role", "alert");
    const close = document.createElement("button");
    close.type = "button";
    close.className = "stage-notice-close";
    close.setAttribute("aria-label", "Close the message");
    close.textContent = "×";
    close.addEventListener("click", () => this.notice(null));
    const head = document.createElement("strong");
    head.textContent = title;
    const body = document.createElement("p");
    body.textContent = text;
    box.append(close, head, body);
    if (detail) {
      const small = document.createElement("small");
      small.textContent = detail;
      box.append(small);
    }
    this.view.parentElement.append(box);
    this.noticeEl = box;
  }

  // ---- what is shown before anything is opened -----------------------------------------------------------------
  drawEmpty() {
    const c = this.vctx, w = this.view.width, h = this.view.height;
    const g = c.createLinearGradient(0, 0, 0, h);
    g.addColorStop(0, "#1b2027");
    g.addColorStop(1, "#0e1116");
    c.fillStyle = g;
    c.fillRect(0, 0, w, h);
    c.fillStyle = "#c9d1d9";
    c.textAlign = "center";
    c.font = `600 ${Math.round(w / 40)}px system-ui, sans-serif`;
    c.fillText(this.emptyText || "Open a video", w / 2, h * 0.16);
    c.font = `${Math.round(w / 64)}px system-ui, sans-serif`;
    c.fillStyle = "#8b949e";
    c.fillText("or drop a file here; it is processed in this tab and never uploaded", w / 2, h * 0.16 + w / 30);
    c.textAlign = "start";
  }

  // ---- sources -------------------------------------------------------------------------------------------------------
  #stopSource() {
    this.playing = false;
    this.opening = (this.opening || 0) + 1; // a camera still starting is not wanted any more (see openCamera)
    this.notice(null);
    if (this.video) {
      this.video.pause();
      if (this.video.src.startsWith("blob:")) URL.revokeObjectURL(this.video.src);
      this.video.removeAttribute("src");
      if (this.video.srcObject) this.video.srcObject = null;
      this.video.remove(); // the camera's video element sits in the page (see openCamera)
      this.video = null;
    }
    if (this.stream) {
      this.stream.getTracks().forEach((t) => t.stop());
      this.stream = null;
    }
    this.#syncUi();
  }

  // stop the camera or video and keep the last frame on screen
  close() {
    this.#stopSource();
  }

  async openFile(file) {
    if (!file) return;
    if (file.type.startsWith("image/")) return this.openImage(URL.createObjectURL(file), file.name, true, file);
    return this.openVideo(URL.createObjectURL(file), file.name, file);
  }

  // file: the File the video came from (stage.file), for demos that read the container themselves
  openVideo(url, label, file = null) {
    this.#stopSource();
    return new Promise((resolve) => {
      const v = document.createElement("video");
      Object.assign(v, { muted: true, playsInline: true, preload: "auto", src: url });
      v.addEventListener("loadeddata", async () => {
        await this.#measure(v);
        this.video = v;
        this.kind = "video";
        this.label = label;
        this.file = file;
        this.setSize(v.videoWidth, v.videoHeight);
        this.next = 0;
        this.lastMedia = null;
        this.processed = 0;
        this.interval = this.lastWall = 0;
        this.onReset?.({ width: this.width, height: this.height, kind: "video", label });
        this.#syncUi();
        this.drawOverlay();
        this.waiting = this.waitFor?.() || null;
        if (this.waiting) {
          // the first frame stays on screen until the regions are placed
          this.status(this.waiting);
          await this.#preview();
        } else this.play();
        resolve(true);
      }, { once: true });
      v.addEventListener("error", () => {
        this.status(`This browser cannot decode ${label}. MP4 (H.264) and WebM work everywhere.`);
        resolve(false);
      }, { once: true });
    });
  }

  openImage(url, label, revoke = false, file = null) {
    this.#stopSource();
    return new Promise((resolve) => {
      const img = new Image();
      img.onload = async () => {
        this.kind = "image";
        this.label = label;
        this.file = file;
        this.setSize(img.naturalWidth, img.naturalHeight);
        this.fctx.drawImage(img, 0, 0, this.width, this.height);
        if (revoke) URL.revokeObjectURL(url);
        this.onReset?.({ width: this.width, height: this.height, kind: "image", label });
        this.#syncUi();
        this.drawOverlay();
        this.waiting = this.waitFor?.() || null;
        if (this.waiting) this.status(this.waiting);
        await this.#process(0);
        resolve(true);
      };
      img.onerror = () => {
        this.status(`Could not open ${label}.`);
        resolve(false);
      };
      img.src = url;
    });
  }

  // want: { facing: "user" | "environment" } or { deviceId }; by default the camera used last, else the device's own
  // default camera (the front one on phones)
  async openCamera(want = {}) {
    this.#stopSource();
    // Something else opened in the meantime (a second tap while the browser asks for the camera, a file, a sample): it
    // wins, and this camera is turned off again. Without this, two cameras ran and a stray one stayed in the page.
    const ticket = this.opening, stale = () => ticket !== this.opening;
    // on any failure: turn the camera off again and say why, on the picture and in the status line
    const fail = (e, stream = null, v = null, picture = false) => {
      stream?.getTracks().forEach((t) => t.stop());
      if (v) {
        v.srcObject = null;
        v.remove();
      }
      if (stale()) return false;
      const why = cameraTrouble(e, picture);
      this.status(`The camera is not available: ${why.short}.`);
      this.notice("The camera did not start", why.text, e?.name ? `${e.name}${e.message ? `: ${e.message}` : ""}` : "");
      return false;
    };
    if (!navigator.mediaDevices?.getUserMedia) return fail({ name: "NoMediaDevices", message: "navigator.mediaDevices is not available on this page" });
    // no size asked for: the camera opens at the device's own default size and orientation. A front or back camera is
    // asked for, not demanded; a camera by its id is demanded (browsers may ignore a wish for one), and when the one used
    // last is gone, the default camera opens.
    const facing = want.deviceId ? null : want.facing ?? this.facing;
    const deviceId = want.deviceId ?? (facing ? null : this.deviceId);
    const open = (video) => navigator.mediaDevices.getUserMedia({ video, audio: false });
    let stream, video = facing ? { facingMode: facing } : deviceId ? { deviceId: { exact: deviceId } } : true;
    for (let tries = 0; ; tries++) {
      try {
        stream = await open(video);
        break;
      } catch (e) {
        if (video !== true && !want.deviceId && (e?.name === "OverconstrainedError" || e?.name === "NotFoundError")) video = true;
        // the camera that was just turned off may not be free yet (switching cameras on a phone): try once more
        else if (tries === 0 && (e?.name === "NotReadableError" || e?.name === "AbortError")) await new Promise((resolve) => setTimeout(resolve, 500));
        else return fail(e);
      }
      if (stale()) return fail(null);
    }
    if (stale()) return fail(null, stream);
    // Safari gives the picture of a camera only to a video element that is in the page: keep it there, out of sight.
    // No autoplay attribute: Safari on iPhone pauses a muted video that has one whenever it counts it as out of sight
    // (here at once, while the picture starts, on iOS 16), and play() then fails with an AbortError. play() below
    // starts it instead, and Safari lets a page that is using the camera play its picture.
    const v = document.createElement("video");
    v.muted = v.defaultMuted = true;
    v.playsInline = true;
    v.setAttribute("aria-hidden", "true");
    v.style.cssText = "position:fixed;left:0;top:0;width:2px;height:2px;opacity:0;pointer-events:none";
    document.body.append(v);
    v.srcObject = stream;
    try {
      // A browser may pause the video as it starts: play() then fails with an AbortError, or succeeds and the video
      // is paused right after. Try again until it plays, for up to 10 s.
      const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
      const started = performance.now();
      let paused = null;
      for (;;) {
        if (stale()) return fail(null, stream, v);
        const left = 10000 - (performance.now() - started);
        if (left <= 0) throw paused || new DOMException("the picture did not start within 10 s", "TimeoutError");
        const error = await Promise.race([
          v.play().then(() => null, (e) => e),
          wait(left).then(() => new DOMException("the picture did not start within 10 s", "TimeoutError")),
        ]);
        if (error && error.name !== "AbortError") throw error;
        await wait(300);
        if (!v.paused) break;
        paused = error || new DOMException("the browser paused the picture as it started", "AbortError");
      }
      if (!v.videoWidth) await new Promise((resolve) => { v.addEventListener("resize", resolve, { once: true }); setTimeout(resolve, 3000); });
      if (!v.videoWidth || !v.videoHeight) throw new DOMException("the camera sent no picture", "NoPictureError");
    } catch (e) {
      return fail(e, stream, v, true);
    }
    if (stale()) return fail(null, stream, v);
    this.stream = stream;
    this.video = v;
    this.kind = "camera";
    this.label = "Camera";
    // which camera this is, and which others there are (their list is complete only while a camera is on)
    const settings = stream.getVideoTracks()[0]?.getSettings?.() || {};
    this.facing = settings.facingMode === "user" || settings.facingMode === "environment" ? settings.facingMode : null;
    this.deviceId = settings.deviceId || null;
    navigator.mediaDevices.enumerateDevices?.().then(
      (list) => {
        this.cameraIds = list.filter((d) => d.kind === "videoinput").map((d) => d.deviceId);
        this.#syncUi();
      },
      () => {},
    );
    this.setSize(v.videoWidth, v.videoHeight);
    this.onReset?.({ width: this.width, height: this.height, kind: "camera", label: "Camera" });
    this.playing = true;
    this.#syncUi();
    this.drawOverlay();
    // the picture changes size when the device turns or the camera settles on another size: follow it, never stretch it
    const follow = () => {
      if (this.video !== v || !v.videoWidth || !v.videoHeight) return;
      const k = Math.min(1, this.maxWidth / v.videoWidth);
      if (Math.round(v.videoWidth * k) === this.width && Math.round(v.videoHeight * k) === this.height) return;
      this.setSize(v.videoWidth, v.videoHeight);
      this.onReset?.({ width: this.width, height: this.height, kind: "camera", label: "Camera" });
      this.drawOverlay();
    };
    v.addEventListener("resize", follow);
    // the camera has no Pause button: a paused picture was paused by the browser (a call, a notification, the
    // page shown again), so start it again, at most once a second
    let nudged = 0;
    const loop = async () => {
      if (this.video !== v || !this.playing) return;
      if (v.paused && performance.now() - nudged > 1000) {
        nudged = performance.now();
        v.play().catch(() => {});
      }
      follow();
      await this.#process(performance.now() / 1000);
      requestAnimationFrame(loop);
    };
    loop();
    return true;
  }

  // the other camera: the back one after the front one and the other way round on phones and tablets, else the next
  // camera of the device. A phone runs one camera at a time, so the camera in use is turned off first.
  async switchCamera() {
    if (this.kind !== "camera" || !this.playing || this.switching) return false;
    const want = this.facing
      ? { facing: this.facing === "user" ? "environment" : "user" }
      : { deviceId: this.cameraIds[(this.cameraIds.indexOf(this.deviceId) + 1) % this.cameraIds.length] };
    this.switching = true;
    this.#syncUi();
    try {
      return await this.openCamera(want);
    } finally {
      this.switching = false;
      this.#syncUi();
    }
  }

  // ---- the frame loop ------------------------------------------------------------------------------------------------
  // the frame interval and the time of the first frame, from the media times of the first frames played slowly
  async #measure(v) {
    const times = [];
    if ("requestVideoFrameCallback" in v) {
      v.playbackRate = 0.25;
      await new Promise((resolve) => {
        let done = false;
        const finish = () => {
          if (done) return;
          done = true;
          v.pause();
          resolve();
        };
        const cb = (_, m) => {
          times.push(m.mediaTime);
          if (times.length >= 6) finish();
          else v.requestVideoFrameCallback(cb);
        };
        v.requestVideoFrameCallback(cb);
        v.addEventListener("ended", finish, { once: true });
        setTimeout(finish, 5000);
        v.play().catch(finish);
      });
      v.playbackRate = 1;
    }
    const d = times.slice(1).map((t, i) => t - times[i]).filter((x) => x > 1e-4).sort((a, b) => a - b);
    this.step = d.length ? d[Math.floor(d.length / 2)] : 1 / 30;
    this.t0 = times.length ? Math.max(0, times[0] - Math.floor(times[0] / this.step + 1e-3) * this.step) : 0;
    this.fps = 1 / this.step;
  }

  #frameTime(k) {
    return this.t0 + k * this.step;
  }

  // the first frame of a new video, drawn without being counted as processed: play() starts from it
  async #preview() {
    const v = this.video, t = this.#frameTime(0);
    await this.#seekTo(v, Math.min(t + this.step / 2, v.duration));
    if (v !== this.video || this.playing) return;
    this.fctx.drawImage(v, 0, 0, this.width, this.height);
    this.current = this.#process(t, true);
    await this.current;
  }

  // a photo: run the demo on it again, one run at a time
  #rerun() {
    if (this.rerunning) return void (this.rerunAgain = true);
    this.rerunning = true;
    this.current = (async () => {
      try {
        do {
          this.rerunAgain = false;
          await this.#process(0);
        } while (this.rerunAgain && this.kind === "image");
      } finally {
        this.rerunning = false;
      }
    })();
  }

  #seekTo(v, t) {
    return new Promise((resolve) => {
      v.addEventListener("seeked", resolve, { once: true });
      v.currentTime = t;
    });
  }

  // seek, and the media time of the frame shown there; null when the browser does not say (no new frame is shown at
  // the end of the video, so a short wait stands in for it)
  #seekFrame(v, t) {
    return new Promise((resolve) => {
      let media = null, seeked = false, timer = 0, id = 0;
      const done = () => {
        clearTimeout(timer);
        if (media == null && id) v.cancelVideoFrameCallback(id);
        resolve(media);
      };
      if ("requestVideoFrameCallback" in v)
        id = v.requestVideoFrameCallback((_, m) => {
          media = m.mediaTime;
          if (seeked) done();
        });
      v.addEventListener("seeked", () => {
        seeked = true;
        if (media != null || !id) done();
        else timer = setTimeout(done, 250);
      }, { once: true });
      v.currentTime = t;
    });
  }

  play() {
    if (this.kind !== "video" || !this.video) return;
    const wait = this.waitFor?.();
    if (wait) return this.status(wait);
    if (this.#frameTime(this.next) > this.video.duration - this.step / 4) this.restart();
    this.playing = true;
    this.#syncUi();
    this.#pump();
  }

  pause() {
    this.playing = false;
    this.video?.pause();
    this.#syncUi();
  }

  restart() {
    if (this.kind !== "video") return;
    this.next = 0;
    this.lastMedia = null;
    this.processed = 0;
    this.interval = this.lastWall = 0;
    this.onReset?.({ width: this.width, height: this.height, kind: "video", label: this.label, restart: true });
  }

  async #pump() {
    const v = this.video;
    if (!this.playing || !v || this.pumping) return;
    this.pumping = true;
    v.pause();
    try {
      const finish = () => {
        this.playing = false;
        this.#syncUi();
        this.status(`Finished: ${this.processed} frames processed.`);
      };
      while (this.playing && v === this.video) {
        const k = this.next, t = this.#frameTime(k);
        if (t > v.duration - this.step / 4) {
          finish();
          break;
        }
        // never faster than the video plays
        const wait = this.frameStart + this.step * 1000 - performance.now();
        if (wait > 0) await new Promise((r) => setTimeout(r, wait));
        this.frameStart = performance.now();
        const media = await this.#seekFrame(v, Math.min(t + this.step / 2, v.duration));
        if (!this.playing || v !== this.video) break;
        if (k !== this.next) continue; // restarted or moved while seeking
        if (v.currentTime + this.step / 4 < t) {
          finish(); // past the end of a video without a known length
          break;
        }
        if (media != null && this.lastMedia != null && media <= this.lastMedia + 1e-6) {
          this.next = k + 1; // the same frame again: past the last frame, or a frame shown longer than the others
          continue;
        }
        this.current = this.#process(media ?? t);
        await this.current;
        if (k === this.next) this.next = k + 1;
      }
    } finally {
      this.pumping = false;
    }
  }

  async #process(t, refresh = false) {
    if (!refresh) {
      if (this.mirrored) {
        this.fctx.setTransform(-1, 0, 0, 1, this.width, 0);
        this.fctx.drawImage(this.video, 0, 0, this.width, this.height);
        this.fctx.setTransform(1, 0, 0, 1, 0, 0);
      } else if (this.kind === "video" || this.kind === "camera") this.fctx.drawImage(this.video, 0, 0, this.width, this.height);
      if (this.kind === "video") this.lastMedia = t;
      this.processed++;
    }
    try {
      await this.onFrame?.({ frame: this.frame, t, kind: this.kind, refresh, fps: this.fps });
    } catch (e) {
      console.error(e);
      this.status(`Error: ${e.message}`);
      this.pause();
    }
    if (!refresh) {
      // frames per second of wall-clock time, decoding included; a gap of over 2 s (a pause) starts again
      const now = performance.now(), gap = this.lastWall ? now - this.lastWall : 0;
      this.lastWall = now;
      if (gap > 0 && gap < 2000) this.interval = this.interval ? 0.9 * this.interval + 0.1 * gap : gap;
      this.rate = this.interval ? 1000 / this.interval : 0;
    }
    this.#syncTime();
  }

  // run the demo again on the frame on screen, e.g. after a setting changed while paused
  refresh() {
    if (!this.kind || this.playing) return;
    this.#process(this.kind === "video" ? (this.lastMedia ?? 0) : 0, true);
  }

  // ---- regions and lines that the user can place and drag -----------------------------------------------------------
  // shapes: [{ key, points: [[x, y], ...] in frame pixels, closed, label, color, max (most points, default no limit),
  // numbered (number the points, when their order matters), prompts (what each point is, shown while it is missing) }]
  // The points are edited in place. With draw on, a click on the picture adds a point to the active shape (setActive)
  // and a click and drag places it; any point can be dragged; a right click on a point, or Delete after clicking it,
  // removes it; deletePoint() and clearShape() do the same from the demo's buttons.
  setShapes(shapes) {
    this.shapes = shapes;
    this.gaps = [];
    if (this.selected && !this.shapes[this.selected[0]]?.points[this.selected[1]]) this.selected = null;
    this.drawOverlay();
  }

  setActive(key) {
    this.active = key;
    if (this.selected && this.shapes[this.selected[0]]?.key !== key) this.selected = null;
    this.drawOverlay();
  }

  // the selected point, or else the last point of the active shape
  deletePoint() {
    if (this.selected) return this.#remove(this.selected);
    const si = this.shapes.findIndex((s) => s.key === this.active);
    if (si >= 0 && this.shapes[si].points.length) this.#remove([si, this.shapes[si].points.length - 1]);
  }

  clearShape(key = this.active) {
    const sh = this.shapes.find((s) => s.key === key);
    if (!sh || !sh.points.length) return;
    sh.points.length = 0;
    const si = this.shapes.indexOf(sh);
    this.gaps = this.gaps.filter((g) => g.si !== si);
    this.selected = null;
    this.#changed(sh);
  }

  // the demo changed the points itself
  shapesChanged() {
    this.gaps = [];
    if (this.selected && !this.shapes[this.selected[0]]?.points[this.selected[1]]) this.selected = null;
    this.#changed(null);
  }

  #remove([si, pi]) {
    const sh = this.shapes[si];
    if (!sh?.points[pi]) return;
    sh.points.splice(pi, 1);
    // the next click on this shape fills the place of a point taken from the middle, so the order of the points holds
    const n = sh.points.length;
    this.gaps = this.gaps.map((g) => (g.si === si && g.pi > pi ? { si, pi: g.pi - 1 } : g)).filter((g) => g.si !== si || g.pi < n);
    if (pi < n) this.gaps.push({ si, pi });
    this.selected = null;
    this.#changed(sh);
  }

  // where the next point of shape si goes: the first gap left by a deleted point, or the end
  #nextIndex(si) {
    const g = this.gaps.filter((g) => g.si === si).sort((a, b) => a.pi - b.pi)[0];
    return g ? g.pi : this.shapes[si].points.length;
  }

  #insert(si, pt) {
    const sh = this.shapes[si], pi = this.#nextIndex(si);
    if (pi < sh.points.length) {
      const k = this.gaps.findIndex((g) => g.si === si && g.pi === pi);
      this.gaps.splice(k, 1);
      this.gaps = this.gaps.map((g) => (g.si === si && g.pi >= pi ? { si, pi: g.pi + 1 } : g));
    }
    sh.points.splice(pi, 0, pt);
    return pi;
  }

  #changed(sh) {
    this.drawOverlay();
    if (sh) this.onShapes?.(sh);
    const was = this.waiting;
    this.waiting = this.waitFor?.() || null;
    if (this.waiting) {
      if (this.playing) this.pause();
      if (this.kind) this.status(this.waiting);
    } else if (was && this.kind) this.status(this.kind === "video" ? "Ready. Press Play to analyse the video." : "Ready.");
    // a photo is analysed again with the new points, a paused video is drawn again
    if (this.kind === "image" && !this.waiting) this.#rerun();
    else this.refresh();
  }

  #box() {
    const r = this.overlay.getBoundingClientRect();
    const s = Math.min(r.width / this.width, r.height / this.height);
    return { r, s, x: (r.width - this.width * s) / 2, y: (r.height - this.height * s) / 2 };
  }

  // the point the active shape takes next, or null when it is full
  #wanting() {
    if (!this.draw) return null;
    const sh = this.shapes.find((s) => s.key === this.active);
    return sh && sh.points.length < (sh.max ?? Infinity) ? sh : null;
  }

  drawOverlay() {
    const dpr = window.devicePixelRatio || 1;
    const { r, s, x, y } = this.#box();
    const c = this.octx;
    this.overlay.width = Math.round(r.width * dpr);
    this.overlay.height = Math.round(r.height * dpr);
    c.setTransform(dpr, 0, 0, dpr, 0, 0);
    const accent = getComputedStyle(document.documentElement).getPropertyValue("--accent").trim() || "#58a6ff";
    const clampX = (a) => Math.min(Math.max(a, 7), r.width - 7), clampY = (b) => Math.min(Math.max(b, 7), r.height - 7);
    // the shape being edited last, on top of corners it shares with others
    const order = this.shapes.map((sh, si) => [sh, si]).sort(([a], [b]) => (a.key === this.active) - (b.key === this.active));
    order.forEach(([sh, si]) => {
      const pts = sh.points.map(([px, py]) => [x + px * s, y + py * s]);
      if (!pts.length) return;
      const active = this.draw && sh.key === this.active, closed = sh.closed && pts.length >= 3;
      c.save();
      c.lineWidth = active ? 2 : 1.5;
      c.setLineDash([6, 5]);
      c.strokeStyle = active ? accent : "#ffffff";
      c.shadowColor = "#000a";
      c.shadowBlur = 3;
      c.beginPath();
      pts.forEach(([a, b], i) => (i ? c.lineTo(a, b) : c.moveTo(a, b)));
      if (closed) c.closePath();
      c.stroke();
      c.setLineDash([]);
      if (sh.label && pts.length >= (sh.closed ? 3 : 2)) {
        const [lx, ly] = pts.reduce(([sx, sy], [a, b]) => [sx + a / pts.length, sy + b / pts.length], [0, 0]);
        c.font = "600 12px system-ui, sans-serif";
        c.fillStyle = "#fff";
        c.textAlign = "center";
        c.fillText(sh.label, lx, closed ? ly : ly - 10);
      }
      pts.forEach(([a, b], pi) => {
        const sel = this.draw && this.selected && this.selected[0] === si && this.selected[1] === pi;
        c.beginPath();
        c.arc(clampX(a), clampY(b), sel ? 8.5 : 6.5, 0, Math.PI * 2);
        c.fillStyle = sh.color || accent;
        c.fill();
        c.strokeStyle = "#fff";
        c.lineWidth = sel ? 3 : 1.5;
        c.stroke();
        if (sh.numbered) {
          c.shadowBlur = 0;
          c.font = "700 10px system-ui, sans-serif";
          c.fillStyle = "#fff";
          c.textAlign = "center";
          c.textBaseline = "middle";
          c.fillText(String(pi + 1), clampX(a), clampY(b) + 0.5);
          c.textBaseline = "alphabetic";
          c.shadowBlur = 3;
        }
      });
      c.restore();
    });
    // what to click next, at the top of the picture
    const sh = this.kind ? this.#wanting() : null;
    if (sh) {
      const n = this.#nextIndex(this.shapes.indexOf(sh)), name = sh.label || sh.key;
      const text = sh.prompts?.[n]
        ? `Click ${sh.prompts[n]}${sh.max < Infinity ? ` (point ${n + 1} of ${sh.max})` : ""}`
        : n < (sh.closed ? 3 : 2)
          ? `Click on the picture to place ${sh.closed ? "corner" : "point"} ${n + 1} of ${name}`
          : `Click to add a corner to ${name}, or drag a corner to move it`;
      c.save();
      c.font = "600 13px system-ui, sans-serif";
      const w = c.measureText(text).width + 20, bx = Math.max(4, (r.width - w) / 2), by = y + 10;
      c.fillStyle = "rgba(0,0,0,0.72)";
      c.beginPath();
      c.roundRect?.(bx, by, w, 26, 6) ?? c.rect(bx, by, w, 26);
      c.fill();
      c.fillStyle = "#fff";
      c.textAlign = "center";
      c.textBaseline = "middle";
      c.fillText(text, bx + w / 2, by + 13.5);
      c.restore();
    }
  }

  // the point under the pointer: of shape `only` when given, else of any shape other than shape `skip`
  #nearest(e, only = -1, skip = -1) {
    const { r, s, x, y } = this.#box();
    const mx = e.clientX - r.left, my = e.clientY - r.top;
    let best = null, bd = 20;
    this.shapes.forEach((sh, si) => ((only >= 0 && si !== only) || si === skip ? [] : sh.points).forEach(([px, py], pi) => {
      const a = Math.min(Math.max(x + px * s, 7), r.width - 7), b = Math.min(Math.max(y + py * s, 7), r.height - 7);
      const d = Math.hypot(a - mx, b - my);
      if (d < bd) [best, bd] = [[si, pi], d];
    }));
    return best;
  }

  // the point a click takes: one of the shape being edited, else, while that shape takes more points, none (the click adds
  // one), else one of any shape
  #hit(e, remove = false) {
    const ai = this.draw ? this.shapes.findIndex((s) => s.key === this.active) : -1;
    if (ai < 0) return this.#nearest(e);
    return this.#nearest(e, ai) || (!remove && this.kind && this.#wanting() ? null : this.#nearest(e));
  }

  // the pointer in frame pixels, kept inside the frame; null outside the picture
  #toFrame(e, clamp = true) {
    const { r, s, x, y } = this.#box();
    const fx = (e.clientX - r.left - x) / s, fy = (e.clientY - r.top - y) / s;
    if (!clamp && (fx < -0.5 || fy < -0.5 || fx > this.width - 0.5 || fy > this.height - 0.5)) return null;
    return [Math.round(Math.min(Math.max(fx, 0), this.width - 1)), Math.round(Math.min(Math.max(fy, 0), this.height - 1))];
  }

  #bindEditor() {
    const o = this.overlay;
    o.addEventListener("contextmenu", (e) => this.draw && e.preventDefault());
    o.addEventListener("pointerdown", (e) => {
      if (this.draw && e.button === 2) {
        const hit = this.#hit(e, true);
        if (hit) this.#remove(hit);
        e.preventDefault();
        return;
      }
      const hit = this.#hit(e);
      if (e.button > 0) return;
      this.dragMoved = false;
      if (hit) {
        this.drag = this.selected = hit;
        const key = this.shapes[hit[0]].key;
        if (this.draw && key !== this.active) {
          this.active = key;
          this.onActive?.(key);
        }
        this.drawOverlay();
      } else {
        const sh = this.kind ? this.#wanting() : null, near = sh && this.#nearest(e);
        // on a corner of another shape: the same corner, so that neighbouring regions meet exactly
        const pt = sh && (near ? [...this.shapes[near[0]].points[near[1]]] : this.#toFrame(e, false));
        if (!pt) {
          if (this.selected) (this.selected = null), this.drawOverlay();
          return;
        }
        const si = this.shapes.indexOf(sh);
        this.drag = this.selected = [si, this.#insert(si, pt)];
        this.#changed(sh);
      }
      try {
        o.setPointerCapture(e.pointerId);
      } catch {}
      o.classList.add("dragging");
      e.preventDefault();
    });
    o.addEventListener("pointermove", (e) => {
      if (!this.drag) {
        const near = !!this.#hit(e);
        o.classList.toggle("grab", near);
        o.classList.toggle("adding", !near && !!this.kind && !!this.#wanting() && !!this.#toFrame(e, false));
        return;
      }
      const [si, pi] = this.drag;
      this.dragMoved = true;
      // dropped on a corner of another shape: that corner, as when it is placed
      const near = this.draw && this.#nearest(e, -1, si);
      this.shapes[si].points[pi] = near ? [...this.shapes[near[0]].points[near[1]]] : this.#toFrame(e);
      this.drawOverlay();
      this.onShapes?.(this.shapes[si]);
      this.refresh();
    });
    const end = () => {
      const moved = this.drag && this.dragMoved;
      this.drag = null;
      o.classList.remove("dragging");
      if (moved && this.draw && this.kind === "image" && !this.waiting) this.#rerun();
    };
    o.addEventListener("pointerup", end);
    o.addEventListener("pointercancel", end);
    document.addEventListener("keydown", (e) => {
      if (!this.draw || !this.selected || !(e.key === "Delete" || e.key === "Backspace")) return;
      if (e.target.closest?.("input, textarea, select, [contenteditable]")) return;
      e.preventDefault();
      this.#remove(this.selected);
    });
  }

  // ---- transport controls --------------------------------------------------------------------------------------------
  #bindUi() {
    const { file, play, seek, restart, flip } = this.ui;
    flip?.addEventListener("click", () => this.switchCamera());
    file?.addEventListener("change", (e) => {
      const f = e.target.files?.[0];
      e.target.value = "";
      this.openFile(f);
    });
    play?.addEventListener("click", () => (this.playing ? this.pause() : this.play()));
    restart?.addEventListener("click", async () => {
      if (this.kind !== "video") return;
      this.pause();
      await this.current; // the frame in the model finishes first
      this.restart();
      this.play();
    });
    seek?.addEventListener("input", async () => {
      if (this.kind !== "video") return;
      // the position asked for, read now: the frame still in the model moves the slider when it finishes
      const v = this.video, id = (this.seekId = (this.seekId || 0) + 1), target = Number(seek.value) / 1000;
      const wasPlaying = this.playing || this.resumeAfterSeek;
      this.resumeAfterSeek = wasPlaying;
      this.pause();
      await this.current; // the frame in the model finishes first
      const k = Math.max(0, Math.floor((target * v.duration - this.t0) / this.step));
      await this.#seekTo(v, Math.min(this.#frameTime(k) + this.step / 2, v.duration));
      if (id !== this.seekId || v !== this.video || this.playing) return; // a later move of the slider takes over
      this.next = k;
      this.lastMedia = null;
      this.onReset?.({ width: this.width, height: this.height, kind: "video", label: this.label, seek: true });
      this.current = this.#process(this.#frameTime(k));
      await this.current;
      if (id !== this.seekId || v !== this.video) return;
      this.next = k + 1;
      this.resumeAfterSeek = false;
      if (wasPlaying) this.play();
    });
    const p = this.pane;
    p.addEventListener("dragover", (e) => {
      e.preventDefault();
      p.classList.add("dropping");
    });
    p.addEventListener("dragleave", () => p.classList.remove("dropping"));
    p.addEventListener("drop", (e) => {
      e.preventDefault();
      p.classList.remove("dropping");
      this.openFile(e.dataTransfer.files?.[0]);
    });
  }

  #syncUi() {
    const { play, seek, restart } = this.ui;
    const isVideo = this.kind === "video";
    if (play) {
      play.disabled = !isVideo;
      play.innerHTML = this.playing ? "&#10074;&#10074; Pause" : "&#9654; Play";
    }
    if (restart) restart.disabled = !isVideo;
    if (seek) seek.disabled = !isVideo;
    // the camera buttons; while the stage changes to the other camera, the camera counts as on
    const { camera, flip } = this.ui;
    const live = (this.kind === "camera" && this.playing) || this.switching;
    if (camera) {
      camera.textContent = live ? "Stop the camera" : "Use my camera";
      camera.disabled = this.switching;
    }
    if (flip) {
      flip.hidden = !live || this.cameraIds.length < 2;
      flip.disabled = this.switching;
      flip.textContent = this.facing === "user" ? "Use the back camera" : this.facing === "environment" ? "Use the front camera" : "Use another camera";
    }
    this.#syncTime();
  }

  #syncTime() {
    const { seek, time } = this.ui;
    const v = this.video;
    if (this.kind === "video" && v) {
      if (seek && document.activeElement !== seek) seek.value = String(Math.round((v.currentTime / (v.duration || 1)) * 1000));
      if (time) time.textContent = `${fmt(v.currentTime)} / ${fmt(v.duration)}`;
    } else if (time) time.textContent = this.kind === "camera" ? "live" : "";
  }
}
