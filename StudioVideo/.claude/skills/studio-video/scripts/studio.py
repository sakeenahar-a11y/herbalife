#!/usr/bin/env python3
"""Studio Video: local video helper for coaches (runs on your own laptop, free).

Commands
  setup                     check ffmpeg + install faster-whisper and yt-dlp
  transcribe VIDEO          word-level transcript -> <name>.words.json + .txt + .srt
  edit VIDEO [options]      cut pauses, punch-in zoom, B-roll, hook title, captions -> siap/
  broll "word=search,..."  download free B-roll from Mixkit (no account, no key) -> broll/<word>.mp4
  study URL_OR_FILE         download a reference reel, transcribe, count cuts, contact sheet -> rujukan/

Heavy work (cutting, transcribing) runs here on the laptop, so it uses no Claude usage.
"""
import argparse, json, os, re, shutil, subprocess, sys, glob, math, urllib.request, urllib.parse

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
W, H = 1080, 1920
FONTS = os.path.join(ROOT, "fonts")
YELLOW = "&H001FD2FF"
# Screen layout ("everything has a space on screen"), 1080x1920:
#   eye line ~35% down (facetrack EYE_FRAC) · captions centred at 62%, just under the chin even in close-ups (CAP_Y) · titles in the top zone above
#   the head (TITLE_Y) · picture cards in the chest zone (CARD_Y) · keep right 150 px and bottom 22% clear
#   (like/comment buttons and the description).
CAP_Y, TITLE_Y, CARD_Y = 1190, 300, 1290
FILLERS = {"em", "emm", "erm", "uh", "uhh", "um", "umm", "aa", "aaa", "ah", "eh", "hmm", "mm"}
STYLES = {
    # "creator" = looks hand-edited: clean lowercase phrase, soft shadow, one yellow keyword (default)
    "creator": (66, "&H00FFFFFF", "&H001FD2FF", 0, False),
    # name: (font size, primary, highlight, outline, box)
    "tebal":   (92, "&H00FFFFFF", "&H0000D7FF", 7, False),   # white bold + yellow keyword
    "kotak":   (80, "&H00000000", "&H000613E3", 0, True),    # black text in white box, red keyword
    "minimal": (70, "&H00FFFFFF", "&H00FFFFFF", 4, False),   # clean white
}

def run(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.returncode != 0:
        sys.stderr.write(r.stderr[-3000:])
        raise SystemExit(f"Command failed: {' '.join(cmd[:4])} ...")
    return r

def need_ffmpeg():
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise SystemExit("ffmpeg not found. Windows: winget install Gyan.FFmpeg   Mac: brew install ffmpeg   then reopen the app.")

_ffv = None
def ffmpeg_major():
    """Major version of the installed ffmpeg (git/nightly builds count as newest)."""
    global _ffv
    if _ffv is None:
        try:
            out = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True).stdout
            m = re.match(r"ffmpeg version n?(\d+)\.", out)
            _ffv = int(m.group(1)) if m else 99
        except Exception:
            _ffv = 99
    return _ffv

def graph_file(path):
    """ffmpeg 7+ reads a filter graph from a file with -/filter_complex; the old
    -filter_complex_script was removed in newer ffmpeg (8/9)."""
    return ["-/filter_complex", path] if ffmpeg_major() >= 7 else ["-filter_complex_script", path]

def load_audio(path, sr=16000):
    """Decode audio with ffmpeg (not PyAV), so new PyAV releases can't break transcribing."""
    import numpy as np
    r = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", path, "-vn", "-ac", "1", "-ar", str(sr),
                        "-f", "f32le", "-"], capture_output=True)
    if r.returncode != 0:
        sys.stderr.write(r.stderr.decode("utf-8", "ignore")[-2000:])
        raise SystemExit("Could not read the audio in " + os.path.basename(path))
    return np.frombuffer(r.stdout, np.float32).copy()

def duration(path):
    r = run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path])
    return float(r.stdout.strip())

def has_audio(path):
    r = run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index", "-of", "csv=p=0", path])
    return bool(r.stdout.strip())

# ---------------- setup ----------------
def cmd_setup(a):
    ok = True
    print("Python:", sys.version.split()[0])
    if sys.version_info < (3, 9):
        print("! Need Python 3.9 or newer."); ok = False
    if shutil.which("ffmpeg"):
        print("ffmpeg: OK")
    else:
        print("! ffmpeg missing. Windows: winget install Gyan.FFmpeg | Mac: brew install ffmpeg"); ok = False
    for mod, pkg in (("faster_whisper", "faster-whisper"), ("yt_dlp", "yt-dlp")):
        try:
            __import__(mod); print(pkg + ": OK")
        except ImportError:
            print("Installing " + pkg + " ...")
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--user", pkg])
    try:
        __import__("faster_whisper")
    except Exception as e:
        # a brand-new PyAV can break faster-whisper's import; fall back to an older ready-made wheel
        print("faster-whisper needs an older PyAV (" + str(e)[:80] + "), installing av<19 ...")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--user", "--only-binary=:all:", "av<19"])
    try:
        __import__("cv2"); print("opencv: OK")
    except ImportError:
        print("Installing opencv (face close-ups) ...")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--user", "opencv-python-headless>=4.8", "numpy"])
    for d in ("masuk", "broll", "siap", "rujukan", "muzik"):
        os.makedirs(os.path.join(ROOT, d), exist_ok=True)
    print("READY" if ok else "NOT READY (fix the ! lines above)")

# ---------------- transcribe ----------------
_model = None
def model(size):
    global _model
    if _model is None:
        from faster_whisper import WhisperModel
        _model = WhisperModel(size, device="cpu", compute_type="int8")
    return _model

def transcribe(path, lang=None, size="small"):
    out = os.path.splitext(path)[0] + ".words.json"
    if os.path.exists(out) and os.path.getmtime(out) > os.path.getmtime(path):
        return json.load(open(out, encoding="utf-8"))
    segs, info = model(size).transcribe(load_audio(path), language=lang, word_timestamps=True, vad_filter=True, beam_size=1)
    words = []
    for s in segs:
        for w in (s.words or []):
            t = w.word.strip()
            if t:
                words.append({"w": t, "s": round(w.start, 3), "e": round(w.end, 3)})
    data = {"lang": info.language, "duration": duration(path), "words": words}
    json.dump(data, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    open(os.path.splitext(path)[0] + ".txt", "w", encoding="utf-8").write(sentences_text(words))
    write_srt(chunks(words, 6, 2.5), os.path.splitext(path)[0] + ".srt")
    return data

def sentences_text(words):
    lines, cur, last = [], [], None
    for w in words:
        if last is not None and w["s"] - last > 0.8 and cur:
            lines.append(f"[{fmt_t(cur[0]['s'])}] " + " ".join(x["w"] for x in cur)); cur = []
        cur.append(w); last = w["e"]
    if cur:
        lines.append(f"[{fmt_t(cur[0]['s'])}] " + " ".join(x["w"] for x in cur))
    return "\n".join(lines) + "\n"

def fmt_t(t):
    return f"{int(t//60)}:{t%60:04.1f}"

def cmd_transcribe(a):
    need_ffmpeg()
    d = transcribe(a.video, a.lang, a.model)
    print(f"lang={d['lang']} words={len(d['words'])} -> {os.path.splitext(a.video)[0]}.txt")

# ---------------- captions ----------------
def chunks(words, max_words=3, max_dur=1.3):
    out, cur = [], []
    for w in words:
        if cur and (len(cur) >= max_words or w["e"] - cur[0]["s"] > max_dur or w["s"] - cur[-1]["e"] > 0.4
                    or cur[-1]["w"][-1:] in ".?!,"):
            out.append(cur); cur = []
        cur.append(w)
    if cur: out.append(cur)
    return out

def ass_time(t):
    t = max(0, t); h = int(t // 3600); m = int(t % 3600 // 60); s = t % 60
    return f"{h}:{m:02d}:{s:05.2f}"

def srt_time(t):
    ms = int(round(t * 1000)); return f"{ms//3600000:02d}:{ms//60000%60:02d}:{ms//1000%60:02d},{ms%1000:03d}"

def write_srt(chs, path):
    with open(path, "w", encoding="utf-8") as f:
        for i, c in enumerate(chs, 1):
            f.write(f"{i}\n{srt_time(c[0]['s'])} --> {srt_time(c[-1]['e'])}\n{' '.join(x['w'] for x in c)}\n\n")

def keyword_index(c, keywords):
    clean = [re.sub(r"[^\w%]", "", x["w"].lower()) for x in c]
    for i, t in enumerate(clean):
        if t in keywords or any(ch.isdigit() for ch in t):
            return i
    best = max(range(len(c)), key=lambda i: len(clean[i]))
    return best if len(clean[best]) >= 6 else -1

def write_ass(words, path, style, hook, hook_secs, keywords, upper):
    size, prim, hi, outline, box = STYLES[style]
    border = 3 if box else 1
    back = "&H00FFFFFF" if box else "&H64000000"
    head = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {W}
PlayResY: {H}
WrapStyle: 0

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Cap,Arial Black,{size},{prim},{prim},{"&H00FFFFFF" if box else "&H00000000"},{back},1,0,0,0,100,100,0,0,{border},{outline if not box else 14},0,2,90,90,620,1
Style: Hook,Arial Black,84,&H00000000,&H00000000,&H00FFFFFF,&H00FFFFFF,1,0,0,0,100,100,0,0,3,22,0,8,90,90,260,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = []
    if hook:
        txt = hook.upper() if upper else hook
        lines.append(f"Dialogue: 1,{ass_time(0)},{ass_time(hook_secs)},Hook,,0,0,0,,{{\\fad(0,200)}}{wrap(txt, 16)}")
    chs = chunks(words)
    for n, c in enumerate(chs):
        k = keyword_index(c, keywords)
        parts = []
        for i, x in enumerate(c):
            t = x["w"].upper() if upper else x["w"]
            t = t.rstrip(",.;:")
            parts.append(f"{{\\c{hi}}}{t}{{\\c{prim}}}" if i == k else t)
        start, end = c[0]["s"], c[-1]["e"] + 0.08
        if n + 1 < len(chs):
            end = min(end, chs[n + 1][0]["s"])
        lines.append(f"Dialogue: 0,{ass_time(start)},{ass_time(end)},Cap,,0,0,0,,{{\\fscx92\\fscy92\\t(0,90,\\fscx100\\fscy100)}}{' '.join(parts)}")
    open(path, "w", encoding="utf-8").write(head + "\n".join(lines) + "\n")

def write_ass_creator(words, path, hook, hook_secs, keywords):
    """Hand-edited look: one short phrase at a time, lowercase, soft shadow, keyword in yellow.
    Hook = 'small|BIG|small' -> small line, big italic serif word, small line."""
    head = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {W}
PlayResY: {H}
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Cap,Inter SemiBold,70,&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,2,110,110,560,1
Style: Soft,Inter SemiBold,70,&HFF000000,&HFF000000,&H58000000,&HFF000000,0,0,0,0,100,100,0,0,1,7,0,2,110,110,560,1
Style: Small,Inter SemiBold,54,&H00FFFFFF,&H00FFFFFF,&H70000000,&H00000000,0,0,0,0,100,100,0,0,1,3,0,1,90,90,0,1
Style: Big,Playfair Display,170,{YELLOW},{YELLOW},&H60000000,&H00000000,1,1,0,0,100,100,0,0,1,4,0,1,90,90,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = []
    if hook:
        p = [x.strip() for x in hook.split("|")]
        if len(p) == 1: p = ["", p[0], ""]
        while len(p) < 3: p.append("")
        top, big, sub = p[0], p[1], p[2]
        e = ass_time(hook_secs)
        if top: lines.append(f"Dialogue: 2,0:00:00.00,{e},Small,,0,0,0,,{{\\pos(92,1150)\\an1\\fad(150,250)\\blur1.5}}{top}")
        if big: lines.append(f"Dialogue: 2,0:00:00.15,{e},Big,,0,0,0,,{{\\pos(80,1340)\\an1\\fad(200,250)\\blur0.6\\fscx96\\fscy96\\t(0,300,\\fscx100\\fscy100)}}{big}")
        if sub: lines.append(f"Dialogue: 2,0:00:00.35,{e},Small,,0,0,0,,{{\\pos(96,1440)\\an1\\fad(150,250)\\blur1.5}}{sub}")
    chs = chunks(words, 4, 1.6)
    for n, c in enumerate(chs):
        start, end = c[0]["s"], c[-1]["e"] + 0.12
        if hook and start < hook_secs: continue
        if n + 1 < len(chs): end = min(end, chs[n + 1][0]["s"])
        clean = [re.sub(r"[^\w%-]", "", x["w"].lower()) for x in c]
        k = next((i for i, t in enumerate(clean) if t in keywords), -1)
        txt = " ".join((f"{{\\c{YELLOW}}}{t}{{\\c&H00FFFFFF&}}" if i == k else t) for i, t in enumerate(clean) if t)
        plain = " ".join(t for t in clean if t)
        lines.append(f"Dialogue: 0,{ass_time(start)},{ass_time(end)},Soft,,0,0,0,,{{\\blur9\\fad(60,60)}}{plain}")
        lines.append(f"Dialogue: 1,{ass_time(start)},{ass_time(end)},Cap,,0,0,0,,{{\\fad(60,60)}}{txt}")
    open(path, "w", encoding="utf-8").write(head + "\n".join(lines) + "\n")

def face_center(src, total):
    """Where the face sits in the 1080x1920 frame (for close-up shots). Falls back to upper-middle."""
    try:
        import cv2
    except ImportError:
        return (W // 2, int(H * 0.36))
    casc = cv2.CascadeClassifier(os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml"))
    xs, ys = [], []
    for k in range(8):
        t = total * (k + 0.5) / 8
        r = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t:.2f}", "-i", src, "-frames:v", "1", "-vf",
                            f"scale={W//2}:{H//2}:force_original_aspect_ratio=increase,crop={W//2}:{H//2}",
                            "-f", "image2pipe", "-vcodec", "png", "-"], capture_output=True)
        if not r.stdout: continue
        import numpy as np
        img = cv2.imdecode(np.frombuffer(r.stdout, np.uint8), cv2.IMREAD_GRAYSCALE)
        f = casc.detectMultiScale(img, 1.15, 6, minSize=(60, 60))
        if len(f):
            x, y, w, h = max(f, key=lambda b: b[2] * b[3])
            xs.append((x + w / 2) * 2); ys.append((y + h / 2) * 2)
    if not xs: return (W // 2, int(H * 0.36))
    xs.sort(); ys.sort()
    return (int(xs[len(xs) // 2]), int(ys[len(ys) // 2]))

def split_shots(segs, max_len):
    out = []
    for a, b in segs:
        n = max(1, int(round((b - a) / max_len)))
        step = (b - a) / n
        out += [(a + i * step, a + (i + 1) * step) for i in range(n)]
    return out

def make_whoosh(path):
    if os.path.exists(path): return
    run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "anoisesrc=color=pink:d=0.45:a=0.5",
         "-af", "highpass=f=500,lowpass=f=6000,afade=t=in:d=0.25:curve=exp,afade=t=out:st=0.25:d=0.2,volume=0.55",
         "-ar", "48000", path])

def wrap(t, n):
    out, line = [], ""
    for w in t.split():
        if len(line) + len(w) + 1 > n and line:
            out.append(line); line = w
        else:
            line = (line + " " + w).strip()
    out.append(line); return "\\N".join(out)

# ---------------- edit ----------------
def keep_segments(words, total, gap, pad, drop_fillers):
    ws = [w for w in words if not (drop_fillers and re.sub(r"[^\w]", "", w["w"].lower()) in FILLERS)]
    if not ws:
        return [(0.0, total)]
    segs = []
    s, e = max(0, ws[0]["s"] - pad), ws[0]["e"] + pad
    for w in ws[1:]:
        if w["s"] - e > gap:
            segs.append((s, min(e, total))); s = max(0, w["s"] - pad)
        e = w["e"] + pad
    segs.append((s, min(e, total)))
    return [(a, b) for a, b in segs if b - a > 0.15]

def remap(words, segs):
    out, offset = [], 0.0
    for a, b in segs:
        for w in words:
            if w["s"] >= a - 0.01 and w["e"] <= b + 0.01:
                out.append({"w": w["w"], "s": round(w["s"] - a + offset, 3), "e": round(w["e"] - a + offset, 3)})
        offset += b - a
    return out, offset

def find_broll(folder, words, max_n, secs):
    if not folder or not os.path.isdir(folder):
        return []
    files = [f for f in sorted(glob.glob(os.path.join(folder, "*")))
             if f.lower().endswith((".mp4", ".mov", ".m4v", ".jpg", ".jpeg", ".png", ".webp"))]
    lw = [re.sub(r"[^\w]", "", w["w"].lower()) for w in words]
    hits, used_t = [], []
    for f in files:
        keys = [k for k in re.split(r"[-_ ]+", os.path.splitext(os.path.basename(f))[0].lower())
                if k and not k.isdigit() and k not in ("kad", "card")]
        if not keys: continue
        for i in range(len(lw)):
            if lw[i:i+len(keys)] == keys or (len(keys) == 1 and lw[i].startswith(keys[0]) and len(keys[0]) >= 3):
                t = words[i]["s"]
                if all(abs(t - u) > secs + 0.3 for u in used_t) and t > 2.8:
                    hits.append((t, f)); used_t.append(t)
                    break
    hits.sort()
    return hits[:max_n]

def cmd_edit(a):
    need_ffmpeg()
    src = os.path.abspath(a.video)
    name = os.path.splitext(os.path.basename(src))[0]
    out_dir = os.path.abspath(a.out or os.path.join(ROOT, "siap")); os.makedirs(out_dir, exist_ok=True)
    work = os.path.join(out_dir, "_kerja_" + name); os.makedirs(work, exist_ok=True)
    data = transcribe(src, a.lang, a.model)
    total = data["duration"]
    segs = keep_segments(data["words"], total, a.gap, a.pad, not a.keep_fillers) if not a.no_cut else [(0.0, total)]
    words, new_total = remap(data["words"], segs)
    fixes = dict(x.split("=", 1) for x in (a.fix or "").split(",") if "=" in x)
    for w in words:
        core = re.sub(r"[^\w]", "", w["w"])
        if core in fixes:
            w["w"] = w["w"].replace(core, fixes[core])
    audio = has_audio(src)
    creator = a.style == "creator"
    cover = f"scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H}"
    if creator:
        # shots switch between wide and a close-up on the face, like a person cut it
        shots = split_shots(segs, a.shot_secs)
        fx, fy = face_center(src, total)
        z = a.zoom if a.zoom > 1 else 1.0
        zw, zh = int(W * z) // 2 * 2, int(H * z) // 2 * 2
        cx = min(max(int(fx * z - W / 2), 0), zw - W); cy = min(max(int(fy * z - H * 0.38), 0), zh - H)
        zoom = f"{cover},scale={zw}:{zh},crop={W}:{H}:{cx}:{cy}"
    else:
        shots = segs
        zoom = f"scale={int(W*a.zoom)}:{int(H*a.zoom)}:force_original_aspect_ratio=increase,crop={W}:{H}:(iw-{W})/2:(ih-{H})/3"
    parts, n = [], len(shots)
    for i, (s, e) in enumerate(shots):
        vf = zoom if (a.zoom > 1 and i % 2 == 1) else cover
        parts.append(f"[0:v]trim={s:.3f}:{e:.3f},setpts=PTS-STARTPTS,{vf},setsar=1,fps=30[v{i}]")
        if audio:
            parts.append(f"[0:a]atrim={s:.3f}:{e:.3f},asetpts=PTS-STARTPTS[a{i}]")
    cat_in = "".join(f"[v{i}]" + (f"[a{i}]" if audio else "") for i in range(n))
    parts.append(f"{cat_in}concat=n={n}:v=1:a={1 if audio else 0}[vc]" + ("[ac]" if audio else ""))
    # B-roll: full-screen cutaway at the word, with a soft whoosh
    broll = find_broll(a.broll if a.broll else os.path.join(ROOT, "broll"), words, a.broll_max, a.broll_secs)
    inputs = ["-i", src]
    last = "vc"
    for j, (t, f) in enumerate(broll):
        img = f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
        bt = max(0.0, t - 0.15)
        f = os.path.abspath(f)
        inputs += (["-loop", "1", "-t", str(a.broll_secs), "-i", f] if img else ["-ss", "0.6", "-t", str(a.broll_secs), "-i", f])
        k = j + 1
        parts.append(f"[{k}:v]{cover},setsar=1,fps=30,trim=0:{a.broll_secs},setpts=PTS-STARTPTS+{bt:.3f}/TB[b{j}]")
        parts.append(f"[{last}][b{j}]overlay=enable='between(t,{bt:.3f},{bt + a.broll_secs:.3f})':eof_action=pass[o{j}]")
        last = f"o{j}"
    kw = set(x.lower() for x in (a.keywords or "").split(",") if x)
    ass = os.path.join(work, "cap.ass")
    hook = a.hook if a.hook is not None else ""
    if creator:
        write_ass_creator(words, ass, hook, a.hook_secs, kw)
        fdir = os.path.join(work, "fonts")
        if os.path.isdir(FONTS):
            shutil.rmtree(fdir, ignore_errors=True); shutil.copytree(FONTS, fdir)
    else:
        write_ass(words, ass, a.style, hook, a.hook_secs, kw, not a.no_upper)
    write_srt(chunks(words, 6, 2.5), os.path.join(out_dir, name + "_caption.srt"))
    if not a.no_captions:
        parts.append(f"[{last}]subtitles=cap.ass" + (":fontsdir=fonts" if creator else "") + "[vout]"); last = "vout"
    nin = 1 + len(broll)
    if audio:
        voice = "[ac]loudnorm=I=-14:TP=-1.5:LRA=11"
        mix = []
        if creator and broll:
            wh = os.path.join(work, "whoosh.wav"); make_whoosh(wh)
            inputs += ["-i", wh]; wi = nin; nin += 1
            parts.append(f"[{wi}:a]asplit={len(broll)}" + "".join(f"[w{j}]" for j in range(len(broll))))
            for j, (t, f) in enumerate(broll):
                d = int(max(0.0, t - 0.4) * 1000)
                parts.append(f"[w{j}]adelay={d}|{d}[wd{j}]"); mix.append(f"[wd{j}]")
        if a.music:
            inputs += ["-stream_loop", "-1", "-i", os.path.abspath(a.music)]; mi = nin; nin += 1
            parts.append(f"{voice},asplit=2[vo][sc]")
            parts.append(f"[{mi}:a]volume={a.music_vol},atrim=0:{new_total:.2f},afade=t=out:st={max(0, new_total-1.5):.2f}:d=1.5[mu]")
            parts.append("[mu][sc]sidechaincompress=threshold=0.03:ratio=8:attack=20:release=400[mud]")
            mix = ["[vo]", "[mud]"] + mix
        else:
            parts.append(f"{voice}[vo]"); mix = ["[vo]"] + mix
        if len(mix) > 1:
            parts.append("".join(mix) + f"amix=inputs={len(mix)}:duration=first:normalize=0,loudnorm=I=-14:TP=-1.5:LRA=11[aout]")
        else:
            parts.append("[vo]anull[aout]")
    fc = os.path.join(work, "graph.txt"); open(fc, "w", encoding="utf-8").write(";\n".join(parts))
    out916 = os.path.join(out_dir, name + "_9x16.mp4")
    cmd = ["ffmpeg", "-y", "-v", "error"] + inputs + graph_file("graph.txt") + ["-map", f"[{last}]"]
    if audio: cmd += ["-map", "[aout]", "-c:a", "aac", "-b:a", "160k"]
    cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out916]
    run(cmd, cwd=work)
    outs = [out916]
    if a.also_45:
        out45 = os.path.join(out_dir, name + "_4x5.mp4")
        run(["ffmpeg", "-y", "-v", "error", "-i", out916, "-vf", "crop=1080:1350:0:(ih-1350)/2", "-c:a", "copy",
             "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", out45])
        outs.append(out45)
    report = {"input": src, "before_s": round(total, 1), "after_s": round(new_total, 1), "cuts": len(segs) - 1,
              "broll": [{"at_s": round(t, 1), "file": os.path.basename(f)} for t, f in broll], "outputs": outs}
    json.dump(report, open(os.path.join(out_dir, name + "_laporan.json"), "w"), indent=1)
    print(json.dumps(report, indent=1, ensure_ascii=False))


# ================= creator edit (default) =================
# Rules merged from 5 editor reviews: cuts on meaning (never inside a word), real face tracking,
# readable captions (heavy font + outline, phrase breaks), B-roll for nouns only, quiet SFX, clean loudness.
CONNECTORS = {"yang", "dan", "untuk", "dengan", "di", "ke", "dari", "daripada", "kalau", "sebab", "atau", "the",
              "and", "to", "of", "a", "with", "for", "kita", "you", "nak"}
PARTICLES = {"je", "jer", "lah", "kan", "tau", "ni", "tu", "pun", "kot", "tak"}
TIP_WORDS = {"pertama", "kedua", "ketiga", "keempat", "kelima", "first", "second", "third", "fourth", "fifth",
             "last", "akhir", "terakhir", "number", "nombor", "tip"}

def norm(w):
    return re.sub(r"[^\w%]", "", w.lower())

def apply_fixes(words, fix):
    """--fix "you allah=you all,tempir=tempe": single words or phrases (matched in order)."""
    pairs = [x.split("=", 1) for x in re.split(r"\s*,\s*", fix or "") if "=" in x]
    for old, new in pairs:
        o = [norm(t) for t in old.split()]; n = new.split()
        i = 0
        while i <= len(words) - len(o):
            if [norm(words[i + k]["w"]) for k in range(len(o))] == o:
                s, e = words[i]["s"], words[i + len(o) - 1]["e"]
                step = (e - s) / max(1, len(n))
                rep = [{"w": t, "s": round(s + k * step, 3), "e": round(s + (k + 1) * step, 3)} for k, t in enumerate(n)]
                words[i:i + len(o)] = rep; i += len(rep)
            else:
                i += 1
    return words

def drop_stutters(words):
    out = []
    for w in words:
        if out and norm(w["w"]) and norm(w["w"]) == norm(out[-1]["w"]) and w["s"] - out[-1]["e"] < 0.6:
            continue
        out.append(w)
    return out

def keep_segments2(words, total, gap=0.30, pre=0.08, post=0.12, tail=0.6):
    ws = [w for w in words if norm(w["w"]) not in FILLERS]
    if not ws: return [(0.0, total)]
    segs, s, e = [], max(0, ws[0]["s"] - pre), ws[0]["e"] + post
    for w in ws[1:]:
        if w["s"] - pre - e > gap - pre - post:
            segs.append((s, min(e, total))); s = max(e, w["s"] - pre)
        e = w["e"] + post
    segs.append((s, min(e + tail, total)))
    return [(a, b) for a, b in segs if b - a > 0.2]

def plan_shots(segs, words, fps, hook_secs):
    """Shot changes only at segment joins, sentence/phrase starts and tip words; 1.4-5.5 s each."""
    cands = set()
    for i, w in enumerate(words):
        prev = words[i - 1] if i else None
        if prev and (w["s"] - prev["e"] >= 0.18 or prev["w"][-1:] in ".?!," or norm(w["w"]) in TIP_WORDS
                     or (w["w"][:1].isupper() and not prev["w"][:1].isdigit())):
            cands.add(round(w["s"] - 0.07, 3))
    shots = []
    for a, b in segs:
        t = a
        inner = sorted(c for c in cands if a + 1.4 <= c <= b - 1.4)
        while b - t > 5.5 or (inner and b - t > 4.0):
            choices = [c for c in inner if c - t >= 1.4 and b - c >= 1.4 and c - t <= 5.5]
            if not choices:
                choices = [round(w["s"] - 0.07, 3) for w in words if t + 2.5 <= w["s"] - 0.07 <= min(t + 5.5, b - 1.4)]
                if not choices: break
            c = min(choices, key=lambda c: abs((c - t) - 3.0))
            shots.append((t, c)); t = c
            inner = [x for x in inner if x > c]
            if not inner and b - t > 5.5: inner = []
        shots.append((t, b))
    snap = lambda x: round(round(x * fps) / fps, 4)
    shots = [(snap(s), snap(e)) for s, e in shots if snap(e) - snap(s) >= 2 / fps]
    # levels: tight open for the hook, punch on tip words, otherwise alternate wide / medium / close
    def first_word(s, e):
        for w in words:
            if s - 0.01 <= w["s"] < e: return norm(w["w"]), w
        return "", None
    cycle, k, out = ["wide", "medium", "wide", "close"], 0, []
    for i, (s, e) in enumerate(shots):
        fw, _ = first_word(s, e)
        txt = " ".join(norm(w["w"]) for w in words if s <= w["s"] < min(e, s + 1.2))
        if i == 0: lvl = "close"
        elif any(t in txt.split() for t in TIP_WORDS) or any(ch.isdigit() for ch in txt): lvl = "punch" if e - s <= 3.2 else "close"
        else: lvl = cycle[k % len(cycle)]; k += 1
        if out and out[-1][2] == lvl: lvl = "wide" if lvl != "wide" else "medium"
        out.append((s, e, lvl))
    return out

def map_time(t, segs):
    off = 0.0
    for a, b in segs:
        if t < a: return None
        if t <= b: return off + t - a
        off += b - a
    return None

def caption_chunks(words):
    """Phrase chunks: max 4 words / 22 chars / 1.8 s; break at punctuation and pauses;
    never end on a connector, never start on a particle."""
    out, cur = [], []
    def chars(c): return sum(len(x["w"]) + 1 for x in c)
    for w in words:
        sent = bool(cur) and w["w"][:1].isupper() and w["w"] not in ("I",) and not cur[-1]["w"][:1].isdigit()
        brk = cur and (len(cur) >= 4 or chars(cur) + len(w["w"]) > 22 or w["e"] - cur[0]["s"] > 1.8
                       or w["s"] - cur[-1]["e"] >= 0.25 or cur[-1]["w"][-1:] in ".?!," or sent)
        if brk and not sent and norm(w["w"]) in PARTICLES and len(cur) < 5 and w["s"] - cur[-1]["e"] < 0.25:
            brk = False
        if brk:
            if len(cur) > 1 and not sent and norm(cur[-1]["w"]) in CONNECTORS and w["s"] - cur[-1]["e"] < 0.25:
                carry = cur.pop(); out.append(cur); cur = [carry]
            else:
                out.append(cur); cur = []
        cur.append(w)
    if cur: out.append(cur)
    return out

def tidy(t):
    t = t.strip()
    t = re.sub(r"\s+-\s*", "-", t)
    return t.rstrip(",.;:")

def caption_line(paths):
    """Caption centre just under the chin. Uses the tracked face in every output frame, so landscape
    videos (face sits lower in the 9:16 crop) and big close-ups push the captions down, never onto
    the face. Stays above the bottom 22% that Instagram/TikTok cover."""
    import numpy as np
    chins = []
    for P in paths:
        r = P["raw"]; y0 = P["cy"] - P["h"] / 2
        chins.append((r[:, 4] + r[:, 3] - y0) * (H / P["h"]))
    if not chins:
        return CAP_Y, CARD_Y
    c = float(np.percentile(np.concatenate(chins), 90))
    cap = int(min(max(CAP_Y, c + 120), 1400))
    return cap, cap + (CARD_Y - CAP_Y)

def write_ass_v3(words, path, hook, hook_secs, keywords, cta, total, cap_y=CAP_Y):
    head = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {W}
PlayResY: {H}
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Cap,Montserrat ExtraBold,76,&H00FFFFFF,&H00FFFFFF,&H00000000,&H80000000,0,0,0,0,100,100,0,0,1,6,3,5,150,150,0,1
Style: Box,Montserrat Black,80,&H00111111,&H00111111,&H00FFFFFF,&H00FFFFFF,0,0,0,0,100,100,0,0,3,18,0,8,100,100,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    L = []
    pop = "\\fscx82\\fscy82\\t(0,150,\\fscx104\\fscy104)\\t(150,230,\\fscx100\\fscy100)"
    if hook:
        L.append(f"Dialogue: 2,0:00:00.00,{ass_time(hook_secs)},Box,,0,0,0,,{{\\pos(540,{TITLE_Y})\\fad(0,150){pop}}}{wrap(hook.upper(), 16)}")
    if cta:
        s = max(0, total - 3.0)
        L.append(f"Dialogue: 2,{ass_time(s)},{ass_time(total)},Box,,0,0,0,,{{\\pos(540,{TITLE_Y})\\fad(120,0){pop}}}{wrap(cta.upper(), 16)}")
    chs = caption_chunks(words)
    for n, c in enumerate(chs):
        start, end = c[0]["s"], c[-1]["e"] + 0.15
        if n + 1 < len(chs):
            nxt = chs[n + 1][0]["s"]
            end = nxt if nxt - end < 0.3 else min(end, nxt)
        end = max(end, start + 0.45)
        if n + 1 < len(chs): end = min(end, chs[n + 1][0]["s"])
        toks = [tidy(x["w"]) for x in c]
        cl = [norm(t) for t in toks]
        k = next((i for i, t in enumerate(cl) if any(ch.isdigit() for ch in t)), -1)
        if k < 0: k = next((i for i, t in enumerate(cl) if t in keywords), -1)
        if k < 0: k = next((i for i, t in enumerate(cl) if t in {"jangan", "tak", "bukan", "never", "don't"}), -1)
        parts = [(f"{{\\c{YELLOW}}}{t}{{\\c&H00FFFFFF&}}" if i == k else t) for i, t in enumerate(toks) if t]
        plain = " ".join(t for t in toks if t)
        if len(plain) > 15 and len(parts) > 1:   # two balanced lines
            best = min(range(1, len(parts)), key=lambda j: abs(len(" ".join(toks[:j])) - len(" ".join(toks[j:]))))
            txt = " ".join(parts[:best]) + "\\N" + " ".join(parts[best:])
        else:
            txt = " ".join(parts)
        if txt:
            txt = txt[0].upper() + txt[1:] if txt[0].isalpha() else txt
            L.append(f"Dialogue: 0,{ass_time(start)},{ass_time(end)},Cap,,0,0,0,,{{\\pos(540,{cap_y})\\fad(80,0)\\fscx88\\fscy88\\t(0,120,\\fscx100\\fscy100)}}{txt}")
    open(path, "w", encoding="utf-8").write(head + "\n".join(L) + "\n")

def clip_len(f):
    try: return duration(f)
    except SystemExit: return 0

def cmd_edit_creator(a):
    need_ffmpeg()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import facetrack, cv2
    cv2.setNumThreads(max(1, (os.cpu_count() or 2) - 1))
    src = os.path.abspath(a.video)
    name = os.path.splitext(os.path.basename(src))[0]
    out_dir = os.path.abspath(a.out or os.path.join(ROOT, "siap")); os.makedirs(out_dir, exist_ok=True)
    work = os.path.join(out_dir, "_kerja_" + name); os.makedirs(work, exist_ok=True)
    data = transcribe(src, a.lang, a.model)
    total = data["duration"]
    raw = [dict(w) for w in data["words"]]
    raw = apply_fixes(raw, a.fix)
    SW, SH, fps = facetrack.ffprobe(src)
    segs = keep_segments2(raw, total, a.gap) if not a.no_cut else [(0.0, total)]
    shots = plan_shots(segs, raw, fps, a.hook_secs)
    segs = [(s, e) for s, e, _ in shots]           # frame-snapped; audio follows the same cuts
    new_total = sum(e - s for s, e in segs)
    # words on the new timeline (captions), stutters removed
    words = []
    for w in drop_stutters(raw):
        s = map_time(w["s"], segs); e = map_time(w["e"], segs)
        if s is not None:
            words.append({"w": w["w"], "s": round(s, 3), "e": round(e if e is not None else s + 0.3, 3)})
    # 1) framing: real face tracking, rendered once (video only)
    print(f"Framing {len(shots)} shots ...")
    rows = [{"s": s, "e": e, "level": lvl, "push": facetrack.DEFAULT_PUSH.get(lvl, 0.03)} for s, e, lvl in shots]
    faces, gest = facetrack.analyse(src, rows[0]["s"], rows[-1]["e"], fps)
    paths, _ = facetrack.plan(rows, faces, gest, rows[0]["s"], fps, SW, SH)
    cap_y, card_y = caption_line(paths)
    if cap_y != CAP_Y:
        print(f"Captions moved down to y={cap_y} so they sit under the chin")
    framed = os.path.join(work, "framed.mp4")
    facetrack.render(src, framed, paths, fps, SW, SH, W, H, preset="veryfast", crf=17)
    # 2) B-roll (nouns only, >= 4 s apart; name ending _kad / _card = picture card at the top)
    kw = set(norm(x) for x in (a.keywords or "").split(",") if x)
    broll = find_broll(a.broll if a.broll else os.path.join(ROOT, "broll"), words, a.broll_max, a.broll_secs + 2.0)
    inputs = ["-i", framed]
    parts, last, nin = [], "0:v", 1
    for j, (t, f) in enumerate(broll):
        f = os.path.abspath(f); card = bool(re.search(r"[-_ ](kad|card)$", os.path.splitext(f)[0].lower()))
        img = f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
        d = a.broll_secs + (0.4 if card else 0)
        bt = max(0.0, t - 0.15)
        if img:
            inputs += ["-loop", "1", "-t", f"{d:.2f}", "-i", f]
        else:
            off = min(1.0, max(0.0, clip_len(f) * 0.25))
            inputs += ["-ss", f"{off:.2f}", "-t", f"{d:.2f}", "-i", f]
        push = f"scale=w='{W if not card else 600}*(1+0.06*t/{d:.2f})':h=-2:eval=frame"
        if card:
            parts.append(f"[{nin}:v]scale=440:260:force_original_aspect_ratio=increase,crop=440:260,"
                         f"pad=456:276:8:8:white,setsar=1,fps={fps:.3f},trim=0:{d:.2f},format=yuva420p,"
                         f"fade=t=in:st=0:d=0.15:alpha=1,setpts=PTS-STARTPTS+{bt:.3f}/TB[b{j}]")
            parts.append(f"[{last}][b{j}]overlay=x=(W-w)/2:y={card_y}:enable='between(t,{bt:.3f},{bt + d:.3f})':eof_action=pass[o{j}]")
        else:
            parts.append(f"[{nin}:v]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},{push},crop={W}:{H},"
                         f"eq=saturation=0.93,setsar=1,fps={fps:.3f},trim=0:{d:.2f},setpts=PTS-STARTPTS+{bt:.3f}/TB[b{j}]")
            parts.append(f"[{last}][b{j}]overlay=enable='between(t,{bt:.3f},{bt + d:.3f})':eof_action=pass[o{j}]")
        last = f"o{j}"; nin += 1
    # 3) captions + hook + CTA
    ass = os.path.join(work, "cap.ass")
    write_ass_v3(words, ass, a.hook or "", a.hook_secs, kw, a.cta, new_total, cap_y)
    write_srt(caption_chunks(words), os.path.join(out_dir, name + "_caption.srt"))
    fdir = os.path.join(work, "fonts")
    if os.path.isdir(FONTS):
        shutil.rmtree(fdir, ignore_errors=True); shutil.copytree(FONTS, fdir)
    if not a.no_captions:
        parts.append(f"[{last}]subtitles=cap.ass:fontsdir=fonts[vout]"); last = "vout"
    # 4) audio: same cuts, 10 ms fades (no clicks), voice clean-up, quiet SFX, ducked music, -15 LUFS / -2 dBTP
    audio = has_audio(src)
    if audio:
        inputs += ["-i", src]; ai = nin; nin += 1
        for i, (s, e) in enumerate(segs):
            parts.append(f"[{ai}:a]atrim={s:.4f}:{e:.4f},asetpts=PTS-STARTPTS,aresample=48000,"
                         f"afade=t=in:d=0.01,afade=t=out:st={max(0, e - s - 0.012):.4f}:d=0.012[a{i}]")
        parts.append("".join(f"[a{i}]" for i in range(len(segs))) + f"concat=n={len(segs)}:v=0:a=1,"
                     "highpass=f=80,acompressor=threshold=0.1:ratio=3:attack=10:release=150[voice]")
        mix = []
        full = [(t, f) for t, f in broll if not re.search(r"[-_ ](kad|card)$", os.path.splitext(f)[0].lower())]
        if full:
            wh = os.path.join(work, "whoosh.wav"); make_whoosh(wh)
            inputs += ["-i", wh]; wi = nin; nin += 1
            parts.append(f"[{wi}:a]volume=0.35,asplit={len(full)}" + "".join(f"[w{j}]" for j in range(len(full))))
            for j, (t, f) in enumerate(full):
                dl = int(max(0.0, t - 0.4) * 1000)
                parts.append(f"[w{j}]adelay={dl}|{dl}[wd{j}]"); mix.append(f"[wd{j}]")
        if a.music:
            inputs += ["-stream_loop", "-1", "-i", os.path.abspath(a.music)]; mi = nin; nin += 1
            parts.append("[voice]asplit=2[vo][sc]")
            parts.append(f"[{mi}:a]aresample=48000,volume={a.music_vol},atrim=0:{new_total:.2f},"
                         f"afade=t=out:st={max(0, new_total - 1.5):.2f}:d=1.5[mu]")
            parts.append("[mu][sc]sidechaincompress=threshold=0.02:ratio=6:attack=20:release=350[mud]")
            mix = ["[vo]", "[mud]"] + mix
        else:
            parts.append("[voice]anull[vo]"); mix = ["[vo]"] + mix
        parts.append("".join(mix) + f"amix=inputs={len(mix)}:duration=first:normalize=0,"
                     "loudnorm=I=-15:TP=-2.5:LRA=11,aresample=48000[aout]")
    open(os.path.join(work, "graph.txt"), "w", encoding="utf-8").write(";\n".join(parts))
    out916 = os.path.join(out_dir, name + "_9x16.mp4")
    cmd = ["ffmpeg", "-y", "-v", "error"] + inputs + graph_file("graph.txt") + ["-map", f"[{last}]"]
    if audio: cmd += ["-map", "[aout]", "-c:a", "aac", "-b:a", "192k", "-ar", "48000"]
    cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            "-t", f"{new_total:.3f}", out916]
    run(cmd, cwd=work)
    outs = [out916]
    if a.also_45:
        out45 = os.path.join(out_dir, name + "_4x5.mp4")
        run(["ffmpeg", "-y", "-v", "error", "-i", out916, "-vf", "crop=1080:1350:0:(ih-1350)/2", "-c:a", "copy",
             "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", out45])
        outs.append(out45)
    report = {"input": src, "before_s": round(total, 1), "after_s": round(new_total, 1),
              "jump_cuts": sum(1 for i in range(1, len(segs)) if segs[i][0] - segs[i - 1][1] > 0.02),
              "shots": [{"at_s": round(map_time(s, segs) or 0, 1), "frame": lvl} for s, e, lvl in shots],
              "broll": [{"at_s": round(t, 1), "file": os.path.basename(f)} for t, f in broll], "outputs": outs}
    json.dump(report, open(os.path.join(out_dir, name + "_laporan.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in report.items() if k != "shots"}, indent=1, ensure_ascii=False))

# ---------------- broll (free Mixkit clips, no sign-up, no key) ----------------
MIXKIT_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
             "(KHTML, like Gecko) Chrome/131.0 Safari/537.36")

def http_get(url, binary=False, out=None):
    """GET with a browser user agent. Falls back to curl (built into Windows 10+ and Mac) if Python is refused."""
    try:
        req = urllib.request.Request(url, headers={"User-Agent": MIXKIT_UA, "Accept-Language": "en"})
        data = urllib.request.urlopen(req, timeout=40).read()
    except Exception as e:
        if not shutil.which("curl"):
            raise
        r = subprocess.run(["curl", "-sSL", "--fail", "-A", MIXKIT_UA, url], capture_output=True, timeout=120)
        if r.returncode:
            raise RuntimeError(f"{e}; curl: {r.stderr.decode(errors='replace')[:120]}")
        data = r.stdout
    if out:
        open(out, "wb").write(data)
        return out
    return data if binary else data.decode("utf-8", "replace")

def mixkit_search(query):
    """Free Mixkit clips for an English search, vertical ones first. Returns [{id, title, about, vertical, page}]."""
    import html as htmlmod
    def one(q, vertical):
        slug = re.sub(r"[^a-z0-9]+", "-", q.lower()).strip("-")
        if not slug:
            return []
        url = f"https://mixkit.co/free-stock-video/discover/{slug}/" + ("?orientation=vertical" if vertical else "")
        page = http_get(url)
        found = []
        for part in page.split('data-item-grid--video-player-item-id-value="')[1:]:
            m = re.match(r"(\d+)", part)
            if not m:
                continue
            g = lambda rx: (re.search(rx, part) or [None, ""])[1]
            w, h = int(g(r'width="(\d+)"') or 16), int(g(r'height="(\d+)"') or 9)
            found.append({"id": m.group(1), "title": htmlmod.unescape(g(r'alt="([^"]*)"')).strip(),
                          "about": htmlmod.unescape(g(r'item-grid-card__description">([^<]*)<')).strip(),
                          "vertical": h > w, "page": "https://mixkit.co" + g(r'href="(/free-stock-video/[^"]+)"')})
        return found
    seen, out = set(), []
    tries = [(query, True), (query, False)]
    words = query.split()
    if len(words) > 1:
        tries += [(words[-1], True), (words[-1], False)]
    for q, vert in tries:
        try:
            res = one(q, vert)
        except Exception as e:
            print(f"  (search '{q}' failed: {str(e)[:120]})")
            res = []
        for v in res:
            if v["id"] not in seen:
                seen.add(v["id"]); out.append(v)
        if len(out) >= 8:
            break
    return out[:8]

def cmd_broll(a):
    """broll "ayam=grilled chicken,telur=fried egg" -> broll/ayam.mp4, broll/telur.mp4  (free, no account, no key)
    Left of = : the word you SAY in the video (file name). Right: what to search on Mixkit (English works best).
    --list shows the choices without downloading; --pick N takes choice N."""
    d = os.path.join(ROOT, "broll"); os.makedirs(d, exist_ok=True)
    credits = []
    for pair in [x for x in a.words.split(",") if x.strip()]:
        word, _, query = pair.partition("=")
        word = re.sub(r"[^\w-]", "", word.strip().lower()); query = (query or word).strip()
        vids = mixkit_search(query)
        if not vids:
            print(f"! {word}: nothing found on Mixkit for '{query}'. Try other English words, or film your own 2-3 s clip "
                  f"and save it as broll/{word}.mp4")
            continue
        if a.list:
            print(f"{word} ('{query}'):")
            for i, v in enumerate(vids[:8], 1):
                print(f"  {i}. {'tegak' if v['vertical'] else 'melintang'}  {v['title']}  {v['about'][:90]}")
            continue
        v = vids[min(a.pick - 1, len(vids) - 1)]
        out = os.path.join(d, word + ".mp4")
        try:
            http_get(f"https://assets.mixkit.co/videos/{v['id']}/{v['id']}-720.mp4", binary=True, out=out)
        except Exception as e:
            print(f"! {word}: download failed ({str(e)[:120]})"); continue
        if os.path.getsize(out) < 20000:
            os.remove(out); print(f"! {word}: download was empty, try --pick 2"); continue
        credits.append(f"{word}.mp4  {v['page']}  (Mixkit License, free, no credit needed)")
        print(f"{word}.mp4 <- {v['title']} ({'tegak' if v['vertical'] else 'melintang'})  {v['page']}")
    if credits:
        open(os.path.join(d, "_sumber.txt"), "a", encoding="utf-8").write("\n".join(credits) + "\n")
        print("Check the clip matches the word you say. Not right? --list to see choices, then --pick 2 (or 3), "
              "or drop your own video with the same name.")

# ---------------- study ----------------
def cmd_study(a):
    need_ffmpeg()
    src = a.source
    base = os.path.join(ROOT, "rujukan")
    if os.path.exists(src):
        vid = os.path.splitext(os.path.basename(src))[0]
        d = os.path.join(base, vid); os.makedirs(d, exist_ok=True)
        video = os.path.join(d, "video" + os.path.splitext(src)[1]); shutil.copy(src, video)
    else:
        import yt_dlp
        opts = {"outtmpl": os.path.join(base, "%(extractor)s_%(id)s", "video.%(ext)s"), "format": "mp4/best",
                "quiet": True, "noplaylist": True}
        if a.cookies:
            opts["cookiesfrombrowser"] = (a.cookies,)
        try:
            with yt_dlp.YoutubeDL(opts) as y:
                info = y.extract_info(src, download=True)
                video = y.prepare_filename(info)
        except Exception as e:
            raise SystemExit("Could not download (" + str(e)[:200] + "). Instagram often needs login: try --cookies firefox, "
                             "or screen-record the reel on your phone and run: study <file>")
        d = os.path.dirname(video)
        json.dump({k: info.get(k) for k in ("webpage_url", "uploader", "title", "description", "view_count", "like_count",
                                             "comment_count", "duration", "upload_date")},
                  open(os.path.join(d, "info.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
    dur = duration(video)
    r = subprocess.run(["ffmpeg", "-hide_banner", "-i", video, "-vf", "scale=180:-1,select='gt(scene,0.3)',showinfo",
                        "-an", "-f", "null", "-"], capture_output=True, text=True)
    cuts = [float(m) for m in re.findall(r"pts_time:([\d.]+)", r.stderr)]
    ts = [0.3, 1.0, 2.0, 3.2] + [dur * k / 9 for k in range(2, 10)]
    for i, t in enumerate(ts):
        run(["ffmpeg", "-v", "error", "-y", "-ss", f"{min(t, dur - 0.2):.2f}", "-i", video, "-frames:v", "1",
             "-vf", "scale=240:-1", os.path.join(d, f"f{i:02d}.jpg")])
    run(["ffmpeg", "-v", "error", "-y", "-i", os.path.join(d, "f%02d.jpg"), "-vf", "tile=6x2", os.path.join(d, "frames.jpg")])
    for f in glob.glob(os.path.join(d, "f??.jpg")): os.remove(f)
    data = transcribe(video, a.lang, a.model) if has_audio(video) else {"lang": None, "words": []}
    wpm = round(len(data["words"]) / dur * 60) if dur else 0
    first3 = " ".join(w["w"] for w in data["words"] if w["s"] < 3.0)
    stats = {"duration_s": round(dur, 1), "cuts": len(cuts), "cuts_per_min": round(len(cuts) / dur * 60, 1) if dur else 0,
             "avg_shot_s": round(dur / (len(cuts) + 1), 1), "words_per_min": wpm, "lang": data.get("lang"),
             "first_3s_spoken": first3, "folder": d}
    json.dump(stats, open(os.path.join(d, "stats.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(stats, indent=1, ensure_ascii=False))
    print("Read next:", os.path.join(d, "frames.jpg"), "and", os.path.splitext(video)[0] + ".txt")

def main():
    p = argparse.ArgumentParser(description="Studio Video")
    sp = p.add_subparsers(dest="cmd", required=True)
    sp.add_parser("setup")
    t = sp.add_parser("transcribe"); t.add_argument("video")
    e = sp.add_parser("edit"); e.add_argument("video")
    e.add_argument("--hook", help="title box shown at the start (max ~8 words)")
    e.add_argument("--hook-secs", type=float, default=2.6)
    e.add_argument("--style", choices=list(STYLES), default="creator")
    e.add_argument("--shot-secs", type=float, default=3.5, help="creator style: switch wide/close about this often")
    e.add_argument("--music", help="music file (royalty-free), ducked under your voice")
    e.add_argument("--music-vol", type=float, default=0.15)
    e.add_argument("--cta", help="end card text, e.g. 'Komen SARAPAN'")
    e.add_argument("--keywords", help="comma list of words to colour, e.g. protein,nasi,7kg")
    e.add_argument("--zoom", type=float, default=1.25, help="punch-in on every 2nd cut; 1 = off")
    e.add_argument("--gap", type=float, default=0.30, help="cut pauses longer than this (s)")
    e.add_argument("--pad", type=float, default=0.12)
    e.add_argument("--keep-fillers", action="store_true")
    e.add_argument("--no-cut", action="store_true")
    e.add_argument("--no-captions", action="store_true")
    e.add_argument("--no-upper", action="store_true")
    e.add_argument("--broll", help="folder of B-roll named by keyword (default broll/)")
    e.add_argument("--broll-secs", type=float, default=2.0)
    e.add_argument("--broll-max", type=int, default=8)
    e.add_argument("--also-45", action="store_true", help="also export 4:5 for IG feed")
    e.add_argument("--fix", help="fix misheard words in captions: Kosh=Coach,Mariam=Maryam")
    e.add_argument("--out")
    b = sp.add_parser("broll"); b.add_argument("words", help='"chicken=grilled chicken,telur=cracking egg"')
    b.add_argument("--pick", type=int, default=1, help="1 = best match, 2 = second ...")
    b.add_argument("--list", action="store_true", help="show the choices, download nothing")
    s = sp.add_parser("study"); s.add_argument("source"); s.add_argument("--cookies", help="chrome / firefox / edge")
    for x in (t, e, s):
        x.add_argument("--lang", help="ms / en / id (blank = auto)"); x.add_argument("--model", default="small")
    a = p.parse_args()
    {"setup": cmd_setup, "transcribe": cmd_transcribe, "edit": (cmd_edit_creator if getattr(a, "style", "") == "creator" else cmd_edit), "study": cmd_study, "broll": cmd_broll}[a.cmd](a)

if __name__ == "__main__":
    main()
