#!/usr/bin/env python3
"""facetrack.py - tracked, editor-style reframing for vertical talking-head video.

    python facetrack.py SRC OUT --shots shots.csv [--debug]
    python facetrack.py SRC OUT --shots "0-3.2:wide,3.2-6:close,6-9.5:medium,9.5-11:punch"

Shot list: start,end,level[,push]  (source seconds; level = wide|medium|close|punch or a number
like 1.3; push = slow push-in over the shot, e.g. 0.04 = +4%). Shots may be non-contiguous
(jump cuts); output is the shots concatenated, video only, same size as SRC's 9:16 cover crop.

Pipeline (all CPU, opencv + numpy + ffmpeg):
 1. Analyse: ffmpeg decodes a 216x384 proxy -> YuNet face detector every frame (+ eye landmarks)
    and a cheap frame-difference "gesture" box (where the hands are moving, face masked out).
 2. Plan per shot: fixed zoom from the level (pulled back if that would crop an active gesture),
    target = face centred, eye line at EYE_FRAC of the frame, headroom guard.
    Path = median filter -> dead-zone (camera only moves when the face leaves a comfort box)
    -> zero-phase Gaussian smoothing -> clamp to source. Constant within the dead zone, so no drift.
    Optional slow push-in eased with smoothstep.
 3. Render: ffmpeg decode (bgr24 pipe) -> cv2.warpAffine sub-pixel crop+scale -> ffmpeg x264 pipe.
"""
import argparse, json, os, subprocess, sys, time
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "models", "face_detection_yunet_2023mar.onnx")

# --- framing spec ---------------------------------------------------------------------------
LEVELS = {            # (target zoom, minimum zoom if hands need room)
    "wide":   (1.00, 1.00),
    "medium": (1.18, 1.08),
    "close":  (1.38, 1.22),
    "punch":  (1.62, 1.42),
}
DEFAULT_PUSH = {"wide": 0.0, "medium": 0.035, "close": 0.04, "punch": 0.02}
EYE_FRAC = 0.35        # eye line at 36% from the top (just under the upper third; room for captions)
HEADROOM_MIN = 0.035   # top of head (hijab) never closer than 3.5% of crop height to the top
DEADZONE = (0.05, 0.035)  # comfort box half-size as fraction of crop (w, h)
SMOOTH_S = 0.45        # Gaussian sigma (seconds) on the dead-zoned path
MIN_STEP = 0.15       # min zoom change across a cut
MAX_SPEED = 0.18       # max pan speed, fraction of crop width per second
PROXY = (216, 384)


def ffprobe(src):
    o = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=width,height,r_frame_rate", "-of", "json", src],
                       capture_output=True, text=True, check=True).stdout
    s = json.loads(o)["streams"][0]
    n, d = s["r_frame_rate"].split("/")
    return s["width"], s["height"], float(n) / float(d)


def parse_shots(spec):
    rows = []
    if os.path.exists(spec):
        lines = [l.strip() for l in open(spec) if l.strip() and not l.startswith("#")]
    else:   # inline: "0-3.2:wide,3.2-6:close:0.05"
        lines = [x.replace("-", ",", 1).replace(":", ",") for x in spec.split(",") if x.strip()]
    for l in lines:
        p = [x.strip() for x in l.split(",")]
        lvl = p[2] if len(p) > 2 else "wide"
        push = float(p[3]) if len(p) > 3 else DEFAULT_PUSH.get(lvl, 0.03)
        rows.append({"s": float(p[0]), "e": float(p[1]), "level": lvl, "push": push})
    return rows


# --- 1. analysis ------------------------------------------------------------------------------
def analyse(src, t0, t1, fps):
    pw, ph = PROXY
    det = cv2.FaceDetectorYN.create(MODEL, "", (pw, ph), 0.6, 0.3, 50)
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{t0:.3f}", "-t", f"{t1 - t0:.3f}", "-i", src, "-an",
           "-vf", f"fps={fps},scale={pw}:{ph}:force_original_aspect_ratio=increase,crop={pw}:{ph}",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=10 ** 7)
    fsz = pw * ph * 3
    faces, gest = [], []
    prev_g, last = None, None
    while True:
        buf = p.stdout.read(fsz)
        if len(buf) < fsz:
            break
        img = np.frombuffer(buf, np.uint8).reshape(ph, pw, 3)
        _, f = det.detect(img)
        face = None
        if f is not None and len(f):
            # prefer continuity with the previous face, else biggest*confidence
            def cost(r):
                a = r[2] * r[3] * r[14]
                if last is None: return -a
                c = np.hypot(r[0] + r[2] / 2 - last[0], r[1] + r[3] / 2 - last[1])
                return c - 0.002 * a
            r = min(f, key=cost)
            ex, ey = (r[4] + r[6]) / 2, (r[5] + r[7]) / 2          # mid-eyes
            face = [r[0] + r[2] / 2, ey, r[2], r[3], r[1], ex]       # cx, eye_y, w, h, top, eye_x
            last = face
        faces.append(face)
        # gesture box: frame difference, face masked out
        g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        box = None
        if prev_g is not None:
            m = (cv2.absdiff(g, prev_g) > 18).astype(np.uint8)
            if face is not None:
                x0, y0 = int(face[0] - face[2] * 0.75), int(face[4] - face[3] * 0.4)
                m[max(0, y0):int(face[4] + face[3] * 1.15), max(0, x0):int(face[0] + face[2] * 0.75)] = 0
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            frac = m.mean()
            if 0.004 < frac < 0.25:              # some motion, but not a whole-frame camera move
                ys, xs = np.nonzero(m)
                box = [np.percentile(xs, 3), np.percentile(ys, 3), np.percentile(xs, 97), np.percentile(ys, 97)]
        gest.append(box)
        prev_g = g
    p.wait()
    return faces, gest


# --- 2. planning ------------------------------------------------------------------------------
def gauss_smooth(x, sigma):
    if sigma <= 0 or len(x) < 3: return x
    r = int(3 * sigma)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2); k /= k.sum()
    xp = np.pad(x, r, mode="edge")
    return np.convolve(xp, k, mode="valid")


def dead_zone(x, dz):
    out = np.empty_like(x); p = float(np.median(x[: max(1, min(len(x), 12))]))
    for i, v in enumerate(x):
        if v > p + dz: p = v - dz
        elif v < p - dz: p = v + dz
        out[i] = p
    return out


def speed_limit(x, vmax):
    # symmetric (forward then backward) rate limit keeps the path zero-phase
    y = x.copy()
    for i in range(1, len(y)): y[i] = np.clip(y[i], y[i - 1] - vmax, y[i - 1] + vmax)
    for i in range(len(y) - 2, -1, -1): y[i] = np.clip(y[i], y[i + 1] - vmax, y[i + 1] + vmax)
    return y


def fill_track(faces, n, default):
    arr = np.full((n, 6), np.nan)
    for i, f in enumerate(faces[:n]):
        if f is not None: arr[i] = f
    ok = ~np.isnan(arr[:, 0])
    if not ok.any():
        arr[:] = default; return arr
    idx = np.arange(n)
    for c in range(6):
        arr[:, c] = np.interp(idx, idx[ok], arr[ok, c])
    for c in range(6):               # kill single-frame detector glitches
        arr[:, c] = cv2.medianBlur(arr[:, c].astype(np.float32).reshape(-1, 1), 5).ravel() if n >= 5 else arr[:, c]
    return arr


def plan(shots, faces, gest, t0, fps, SW, SH):
    # base 9:16 crop in source pixels
    bw, bh = (SW, SW * 16 / 9) if SW / SH < 9 / 16 else (SH * 9 / 16, SH)
    sc = SW / PROXY[0] if SW / SH <= 9 / 16 else SH / PROXY[1]   # proxy -> source scale
    ox, oy = (PROXY[0] * sc - SW) / 2, (PROXY[1] * sc - SH) / 2   # cover-crop offset of proxy
    pre = []
    for sh in shots:
        i0, i1 = int(round((sh["s"] - t0) * fps)), int(round((sh["e"] - t0) * fps))
        n = max(1, i1 - i0)
        tr = fill_track(faces[i0:i1] + [None] * max(0, n - len(faces[i0:i1])), n,
                        [PROXY[0] / 2, PROXY[1] * 0.33, PROXY[0] * 0.4, PROXY[1] * 0.25, PROXY[1] * 0.2, PROXY[0] / 2])
        tr = tr * sc; tr[:, [0, 5]] -= ox; tr[:, [1, 4]] -= oy
        cx, eye_y, fh, top = tr[:, 0], tr[:, 1], tr[:, 3], tr[:, 4]
        head_top = top - 0.30 * fh                     # hijab / hair above the detector box
        lvl = sh["level"]
        zt, zmin = LEVELS[lvl] if lvl in LEVELS else (float(lvl), max(1.0, float(lvl) - 0.15))
        # hands: pull back (down to zmin) so ~80% of gesture frames fit the crop
        g = [gest[i] for i in range(i0, min(i1, len(gest))) if gest[i] is not None]
        z = zt
        if g and zt > 1.0:
            G = np.array(g) * sc; G[:, [0, 2]] -= ox; G[:, [1, 3]] -= oy
            mcx, mey = np.median(cx), np.median(eye_y)
            for zz in np.arange(zt, zmin - 1e-6, -0.02):
                w, h = bw / zz, bh / zz
                x0 = np.clip(mcx - w / 2, 0, SW - w); y0 = np.clip(mey - EYE_FRAC * h, 0, SH - h)
                # need left/right/top of the gesture inside; hands dropping out the bottom is fine
                inside = (G[:, 0] >= x0 + 0.02 * w) & (G[:, 2] <= x0 + 0.98 * w) & (G[:, 1] >= y0)
                z = zz
                if inside.mean() >= 0.8: break
        pre.append((sh, i0, i1, n, tr, cx, eye_y, top, fh, head_top, z))
    # editor rule: a cut must change framing by >= MIN_STEP or it reads as a glitchy jump cut.
    # The tighter shot of a too-similar pair gets pushed in (accepting a little hand crop).
    zs = [p[-1] for p in pre]
    for k in range(1, len(zs)):
        if abs(pre[k][0]["s"] - pre[k - 1][0]["e"]) > 0.05: continue      # not adjacent in time
        lo, hi = sorted((k - 1, k), key=lambda j: zs[j])
        if zs[hi] - zs[lo] < MIN_STEP:
            zs[hi] = zs[lo] + MIN_STEP
    paths = []
    for (sh, i0, i1, n, tr, cx, eye_y, top, fh, head_top, _), z in zip(pre, zs):
        # per-frame zoom with eased slow push-in
        u = np.linspace(0, 1, n); ease = u * u * (3 - 2 * u)
        zz = z * (1 + (sh["push"] if z > 1.0 else 0) * ease)
        w, h = bw / zz, bh / zz
        # targets: face centred horizontally, eye line at EYE_FRAC, headroom guard
        tx = cx
        ty = eye_y - (EYE_FRAC - 0.5) * h                       # crop centre y
        ty = np.minimum(ty, head_top - HEADROOM_MIN * h + h / 2)
        z_mid = float(np.mean(zz))
        px = dead_zone(tx, DEADZONE[0] * bw / z_mid)
        py = dead_zone(ty, DEADZONE[1] * bh / z_mid)
        sig = SMOOTH_S * fps
        px, py = gauss_smooth(px, sig), gauss_smooth(py, sig)
        vmax = MAX_SPEED * (bw / z_mid) / fps
        px, py = speed_limit(px, vmax), speed_limit(py, vmax)
        px = np.clip(px, w / 2, SW - w / 2); py = np.clip(py, h / 2, SH - h / 2)
        paths.append({"shot": sh, "z": z, "cx": px, "cy": py, "w": w, "h": h, "i0": i0, "n": n,
                      "raw": tr})
    return paths, (bw, bh)


# --- 3. render --------------------------------------------------------------------------------
def render(src, out, paths, fps, SW, SH, OW, OH, debug=False, crf=19, preset="veryfast"):
    """Works on raw yuv420p planes (no RGB conversion; half the pipe bandwidth of bgr24):
    Y warped at full res, U/V at half res with the same sub-pixel affine."""
    enc = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "yuv420p",
                            "-s", f"{OW}x{OH}", "-r", f"{fps}", "-i", "-", "-c:v", "libx264",
                            "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p",
                            "-movflags", "+faststart", out], stdin=subprocess.PIPE)
    ysz, csz = SW * SH, (SW // 2) * (SH // 2)
    fsz = ysz + 2 * csz
    frames = 0
    for P in paths:
        sh = P["shot"]
        dec = subprocess.Popen(["ffmpeg", "-v", "error", "-ss", f"{sh['s']:.3f}", "-i", src,
                                "-frames:v", str(P["n"]), "-an", "-vf", f"fps={fps}",
                                "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"],
                               stdout=subprocess.PIPE, bufsize=10 ** 8)
        last = None
        for k in range(P["n"]):
            buf = dec.stdout.read(fsz)
            if len(buf) == fsz:
                a = np.frombuffer(buf, np.uint8)
                last = (a[:ysz].reshape(SH, SW), a[ysz:ysz + csz].reshape(SH // 2, SW // 2),
                        a[ysz + csz:].reshape(SH // 2, SW // 2))
            if last is None: break
            w, h = P["w"][k], P["h"][k]
            x0, y0 = P["cx"][k] - w / 2, P["cy"][k] - h / 2
            s = OW / w
            if abs(s - 1) < 1e-6 and abs(x0) < 1e-6 and abs(y0) < 1e-6 and (SW, SH) == (OW, OH):
                Y, U, V = last                                   # wide shot: pass-through
            else:
                M = np.float32([[s, 0, -x0 * s], [0, s, -y0 * s]])
                Mc = np.float32([[s, 0, -x0 * s / 2 + (s - 1) / 4], [0, s, -y0 * s / 2 + (s - 1) / 4]])
                Y = cv2.warpAffine(last[0], M, (OW, OH), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                U = cv2.warpAffine(last[1], Mc, (OW // 2, OH // 2), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                V = cv2.warpAffine(last[2], Mc, (OW // 2, OH // 2), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            if debug:
                Y = Y.copy(); r = P["raw"][k]
                cv2.circle(Y, (int((r[5] - x0) * s), int((r[1] - y0) * s)), 10, 255, -1)
                cv2.line(Y, (0, int(EYE_FRAC * OH)), (OW, int(EYE_FRAC * OH)), 255, 2)
                cv2.putText(Y, f"{sh['level']} z={P['z']:.2f}", (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 2, 255, 4)
            enc.stdin.write(Y.tobytes()); enc.stdin.write(U.tobytes()); enc.stdin.write(V.tobytes())
            frames += 1
        dec.stdout.close(); dec.wait()
    enc.stdin.close(); enc.wait()
    return frames


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src"); ap.add_argument("out")
    ap.add_argument("--shots", required=True, help="CSV file or inline '0-3:wide,3-6:close'")
    ap.add_argument("--debug", action="store_true", help="draw eye point / eye line / level")
    ap.add_argument("--path-json", help="also write the per-frame crop path here")
    ap.add_argument("--preset", default="superfast", help="x264 preset (veryfast for final masters)")
    a = ap.parse_args()
    cv2.setNumThreads(max(1, (os.cpu_count() or 2) - 1))
    SW, SH, fps = ffprobe(a.src)
    shots = parse_shots(a.shots)
    t0, t1 = min(s["s"] for s in shots), max(s["e"] for s in shots)
    OW, OH = (1080, 1920)
    T = time.time()
    faces, gest = analyse(a.src, t0, t1, fps)
    ta = time.time() - T
    det = sum(f is not None for f in faces)
    paths, _ = plan(shots, faces, gest, t0, fps, SW, SH)
    tp = time.time() - T - ta
    if a.path_json:
        json.dump([{"s": P["shot"]["s"], "e": P["shot"]["e"], "level": P["shot"]["level"], "zoom": round(P["z"], 3),
                    "x": (P["cx"] - P["w"] / 2).round(1).tolist(), "y": (P["cy"] - P["h"] / 2).round(1).tolist(),
                    "w": P["w"].round(1).tolist()} for P in paths], open(a.path_json, "w"))
    n = render(a.src, a.out, paths, fps, SW, SH, OW, OH, a.debug, preset=a.preset)
    tr = time.time() - T - ta - tp
    dur = sum(s["e"] - s["s"] for s in shots)
    print(f"faces {det}/{len(faces)} frames | analyse {ta:.1f}s  plan {tp:.2f}s  render {tr:.1f}s "
          f"({n} frames) | total {time.time() - T:.1f}s for {dur:.1f}s of video "
          f"= {dur / (time.time() - T):.2f}x realtime")
    for P in paths:
        print(f"  {P['shot']['s']:6.2f}-{P['shot']['e']:6.2f} {P['shot']['level']:>6}  zoom {P['z']:.2f}"
              f"  pan range x {np.ptp(P['cx']):.0f}px y {np.ptp(P['cy']):.0f}px")


if __name__ == "__main__":
    main()
