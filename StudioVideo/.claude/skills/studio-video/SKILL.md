---
name: studio-video
description: "Studio Video for coaches: edits a talking-head video on this laptop so it looks hand-edited by a content creator (cuts pauses on meaning, real face-tracked wide/medium/close shots, bold outlined phrase captions with one yellow keyword, hook and CTA title boxes, real B-roll cutaways, music ducked under the voice, 9:16 + 4:5), downloads free B-roll from Mixkit (no account or key), and studies reference reels from TikTok / Instagram / YouTube links (transcript, cut pace, frames) to make a NEW script in the user's own story. Use for 'edit video saya', 'edit video ni', 'potong video', 'letak caption', 'tengok video ni', 'study reel ni', 'buat macam video ni', 'setup studio'."
---
# Studio Video

Everything heavy runs on this laptop with `scripts/studio.py` (ffmpeg + faster-whisper). It is free and does not use Claude usage. Claude's job is to choose settings, read the transcript TEXT, fix words, and write the plan and script. Reply in the user's language (BM or English).

Folders (inside the StudioVideo folder the user opened):
- `masuk/` raw videos in · `broll/` B-roll clips and photos · `siap/` finished videos out · `rujukan/` reference reels · `muzik/` royalty-free music · `fonts/` caption fonts (keep)

Run the script with: `python .claude/skills/studio-video/scripts/studio.py <command>` (use `python3` on Mac).

## Save usage (important on Claude Pro)
- Never open or "watch" video files yourself. Read the `.txt` transcript and look at ONE `frames.jpg` at most per reference.
- Don't paste the full words.json into the chat. Read the .txt.
- One video per request. Don't re-render to try small changes: ask the user for all changes first, then render once.
- Keep answers short. Use the user's settings from last time (save them in `studio-setting.md` in the StudioVideo folder).

## 1. "setup" (first time only)
First check Python: run `python --version` (Mac: `python3 --version`). If Python is missing (Windows often opens the Microsoft Store page or says "Python was not found"), tell the user to install it from python.org/downloads and TICK "Add python.exe to PATH", or with their OK run `winget install -e --id Python.Python.3.12`; then close and reopen the Claude app. Then run `studio.py setup` (installs faster-whisper, yt-dlp, opencv). Audio is decoded with ffmpeg, so new PyAV versions don't matter; works with ffmpeg 6 to 9+. If ffmpeg is missing: Windows `winget install Gyan.FFmpeg`, Mac `brew install ffmpeg` (if no brew, give the user the link https://brew.sh). Close and reopen the app after installing ffmpeg. The first transcript downloads the Whisper model (~500 MB, once).

## 0. Before any edit: script, storyboard, CTA
Editing cannot save a weak video. Before editing, check (or help the user fix, with `cerita-dumbify`):
- Hook: does the first sentence make the viewer stay? (one of the 18 hook principles)
- Story / storyboard: one idea, in order, with a real personal detail or number.
- CTA: one clear ask at the end (komen KATA, DM, link in bio).
If the raw video has no hook or no CTA, say so kindly and suggest re-recording just that line. Say it once, then edit if they still want.

## 2. "edit video saya"
1. Find the newest video in `masuk/` (or the one the user names).
2. Run `studio.py transcribe masuk/<file> --lang ms` (or `en`). Read the `.txt`.
3. Show the user, short:
   - the transcript with misheard words fixed (names, brand words, "kosh" → "coach"),
   - 3 hook title options, max 6 words with a number or a question, e.g. `3 sarapan untuk turun berat` (based on what they actually said, never invent a result),
   - one CTA line for the end card, e.g. `Komen SARAPAN untuk menu penuh`,
   - a list of misheard words/phrases to fix (multi-word is fine: `you allah=you all,tempir tau hu=tempe tauhu`),
   - which keywords to colour yellow (the foods / things / numbers),
   - the B-roll plan: which spoken words get a cutaway (nouns: food, shake, scale, gym, steps).
4. B-roll. Ask: "Ada video sendiri? (paling bagus: dapur, shake, timbang anda sendiri)". If not, get free clips from Mixkit (no account, no key, nothing for the user to sign up):
   First look at the choices: `studio.py broll "ayam=grilled chicken,telur=fried egg,tempe=fried tempeh" --list` (left = the exact word as it appears in the transcript, right = English search). Read the titles and pick, for each word, the clip that MATCHES what the user says (never one that contradicts it: no yolk when they say "putih telur", nothing fried when they say "rebus", no Easter eggs for "telur"). Prefer "tegak" (vertical) when it fits equally well.
   Then download each word with its choice: `studio.py broll "ayam=grilled chicken" --pick 1`. Files land in `broll/<word>.mp4`; sources in `broll/_sumber.txt`. If nothing fits, say so plainly and suggest filming a 2-3 s clip of their own named after the word, or skip B-roll for that word.
5. Music (optional): a royalty-free track in `muzik/` (e.g. from mixkit.co/free-stock-music or the YouTube Audio Library). Never songs from the radio/Spotify. Or skip and add music inside TikTok/IG.
6. Render once (creator style is the default):
   `studio.py edit masuk/<file> --hook "3 sarapan untuk turun berat" --cta "Komen SARAPAN untuk menu penuh" --keywords ayam,telur,tempe --fix "you allah=you all,tempir=tempe" --music muzik/<file>.mp3 --also-45 --lang ms`
   What it does: cuts pauses over 0.3 s (never inside a word), changes framing only at sentence starts and tip words ("yang pertama/kedua"), follows the face every frame (eyes at about 1/3 from the top, backs off when hands move), bold Montserrat captions in short phrases, one yellow keyword, full-screen B-roll at the word (at least 4 s apart, slow push-in, soft whoosh), music ducked, -15 LUFS.
   Options: `--gap 0.5` cuts less; `--no-cut` keeps pauses (emotional stories); `--music-vol 0.1` quieter music; `--style tebal` = old simple style without face tracking.
   Good B-roll habits: max one clip every 10-15 s, only for things she names (food, shake, scale), clips that match what is said (egg whites, not yolks), own footage first.
7. Tell the user where the files are (`siap/<name>_9x16.mp4`, `_4x5.mp4`, `_caption.srt`) and the before/after length from `_laporan.json`. Ask them to watch it fully once on the phone before posting.
8. Never post. The user watches it and posts themselves.

## 3. "tengok video ni <link>" / study a reference
1. Run `studio.py study "<link>" --lang ms`. For Instagram add `--cookies firefox` or `--cookies chrome` (needs the user logged in on that browser; Chrome on Windows often fails, so if it fails tell the user: screen-record the reel on the phone, put the file in `rujukan/`, and run `study rujukan/<file>`). TikTok and YouTube usually work without cookies.
2. Read `stats.json`, the `.txt` transcript and the single `frames.jpg`.
3. Write a short breakdown using `references/edit-gaya.md`:
   - Hook: what happens in the first 3 seconds (spoken + on screen) and which of the 18 hook principles it uses.
   - Structure: the beats in order (e.g. myth → reason → truth → CTA).
   - Editing: length, cuts per minute, caption style, B-roll moments, zooms, text cards, music vs voice.
   - Why it works for its viewer.
4. Then make OUR version: never copy their words, numbers, story or footage. Use the `cerita-dumbify` skill if installed (or its Step 0 questions): ask the user for their own story, number and phrase first, then write the script + shot list + the `studio.py edit` settings that copy the EDITING STYLE (not the content).
5. Remind: "AI bantu struktur. Cerita, muka dan suara mesti anda punya."

## Screen layout (Studio Video follows it; use it when advising)
Title box above the head (~15% down) · eyes about 1/3 down · captions just under the chin (~62%) · picture cards below the captions · keep the right 150 px and the bottom 22% empty (buttons, description). `safe-zone-guide.png` in the folder is an overlay to check by eye. B-roll named `<word>_kad.mp4` shows as a small picture card instead of full screen.

## Guardrails
- Don't download or reuse other people's videos for posting. References are for study only; delete them after if the user wants.
- No made-up results, no "turun X kg dalam Y hari", no medical claims in hooks or captions. "Hasil setiap orang berbeza" on results.
- Client before/after only with the client's permission.
