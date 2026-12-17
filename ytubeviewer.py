"""YtubeCatcher - YouTube player + clip extractor (engine: ytubecatcher.py).

No web browser: videos are streamed by yt-dlp and played in an embedded mpv (libmpv).
Search YouTube, watch, mark IN/OUT clips on the seek bar, then Extract them as voice only
(BGM filtered out), audio or video - the cutting/filtering is done by ytubecatcher.py.

Needs:  pip install mpv   +   libmpv-2.dll next to this file (run.bat does both).
Keys:   Space/K play/pause   Left/Right -5/+5 s (paused: one frame)   Shift+Left/Right -1/+1 s   J -10 s   , . frame step
        E frame-by-frame mode   S screenshot   Ctrl+O open a file   I mark IN   O mark OUT   L loop clip   Del delete clip   M mute   F fullscreen
"""
from __future__ import annotations

import json
import math
import os
import queue
import shutil
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
APP_NAME = "YtubeCatcher"
VIEWER_SETTINGS = os.path.join(HERE, "viewer_settings.json")
APP_USER_MODEL_ID = "folgerwang.YtubeCatcher"
# installed by the Windows installer: a private Python in <app>\runtime (see installer\build_installer.ps1)
RUNTIME_PY = os.path.join(HERE, "runtime", "python.exe")
INSTALLED = os.path.isfile(RUNTIME_PY)
QUALITIES = ["360", "480", "720", "1080", "1440", "2160", "audio only"]
SPEEDS = ["0.1", "0.25", "0.5", "0.75", "1.0", "1.25", "1.5", "2.0", "3.0", "4.0", "5.0"]
SPEED_MIN, SPEED_MAX = 0.1, 5.0
CACHE_DIR = os.path.join(os.environ.get("TEMP") or os.environ.get("TMP") or HERE, "YtubeCatcher-cache")
# mpv cache profiles. "ahead": keep downloading the whole video while it plays (packets spill to a temp file,
# so a long 1080p video does not sit in RAM) and keep what was already watched, so seeking back is instant.
# "normal": a short read-ahead window - enough for smooth playback without pulling the whole video.
CACHE_PROFILES = {
    True: {"cache": "yes", "cache_secs": 36000, "demuxer_readahead_secs": 36000, "demuxer_max_bytes": "4GiB",
           "demuxer_max_back_bytes": "1GiB", "demuxer_seekable_cache": "yes", "cache_pause_wait": 2},
    False: {"cache": "yes", "cache_secs": 30, "demuxer_readahead_secs": 30, "demuxer_max_bytes": "150MiB",
            "demuxer_max_back_bytes": "50MiB", "demuxer_seekable_cache": "auto", "cache_pause_wait": 1},
}

# libmpv-2.dll and the venv's yt-dlp.exe must be findable by mpv
os.environ["PATH"] = os.pathsep.join([HERE, os.path.dirname(sys.executable), os.environ.get("PATH", "")])
if hasattr(os, "add_dll_directory"):
    try:
        os.add_dll_directory(HERE)
    except OSError:
        pass


# --------------------------------------------------------------------------- small helpers
def load_json(path: str, default):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def save_json(path: str, data) -> None:
    try:
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=1)
        os.replace(tmp, path)
    except Exception:
        pass


def volume_at(level, t):
    """Linear gain between points, held constant beyond the first and last."""
    if not isinstance(level, list):
        return level
    if t <= level[0][0]:
        return level[0][1]
    for (a, left), (b, right) in zip(level, level[1:]):
        if t <= b:
            return left + (right - left) * (t - a) / (b - a)
    return level[-1][1]


def trim_volume(level, a, b):
    if not isinstance(level, list):
        return level
    return [[a, volume_at(level, a)], *[point for point in level if a < point[0] < b],
            [b, volume_at(level, b)]]


def fmt_precise(secs) -> str:
    """seconds -> 'm:ss.mmm' (trailing zeros dropped): frame-accurate clip times."""
    secs = max(0.0, round(float(secs), 3))
    h, rem = divmod(secs, 3600)
    m, s = divmod(rem, 60)
    s_txt = f"{s:06.3f}".rstrip("0").rstrip(".")
    if len(s_txt) < 2 or s_txt[1] == ".":
        s_txt = "0" + s_txt
    return f"{int(h)}:{int(m):02d}:{s_txt}" if h else f"{int(m)}:{s_txt}"


def fmt_time(secs) -> str:
    """seconds -> 'm:ss.s' / 'h:mm:ss.s' (tenths only when not whole)."""
    if secs is None:
        return "--:--"
    secs = max(0.0, round(float(secs), 1))
    h, rem = divmod(secs, 3600)
    m, s = divmod(rem, 60)
    s_txt = f"{s:04.1f}" if abs(s - round(s)) > 1e-6 else f"{int(round(s)):02d}"
    return f"{int(h)}:{int(m):02d}:{s_txt}" if h else f"{int(m)}:{s_txt}"


def _no_window() -> dict:
    return {"creationflags": 0x08000000} if os.name == "nt" else {}


# --------------------------------------------------------------------------- libmpv install
def _find_7z() -> str | None:
    for c in (shutil.which("7z"), shutil.which("7za"), shutil.which("7zr"),
              os.path.join(os.environ.get("PROGRAMFILES", r"C:\Program Files"), "7-Zip", "7z.exe"),
              os.path.join(os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)"), "7-Zip", "7z.exe")):
        if c and os.path.isfile(c):
            return c
    return None


def _extract_dll(arc: str, out_dir: str, log=print) -> str:
    """Pull libmpv-2.dll out of the .7z. The shinchiro builds use the BCJ2 filter, which py7zr
    cannot decode, so real 7-Zip is used: an installed 7z.exe, else Windows' own tar.exe
    (libarchive), else the official standalone 7zr.exe (~600 KB) downloaded next to this file."""
    import urllib.request

    def found():
        for dp, _, fs in os.walk(out_dir):
            for f in fs:
                if f.lower() == "libmpv-2.dll":
                    return os.path.join(dp, f)
        return None

    errors = []
    tools = []
    sz = _find_7z()
    if sz:
        tools.append(("7-Zip", [sz, "e", arc, f"-o{out_dir}", "libmpv-2.dll", "-r", "-y"]))
    tar = os.path.join(os.environ.get("SYSTEMROOT", r"C:\Windows"), "System32", "tar.exe")
    if os.path.isfile(tar):
        tools.append(("Windows tar", [tar, "-xf", arc, "-C", out_dir, "libmpv-2.dll"]))
    for name, cmd in tools:
        log(f"extracting with {name}...")
        r = subprocess.run(cmd, capture_output=True, text=True, **_no_window())
        if found():
            return found()
        errors.append(f"{name}: {(r.stderr or r.stdout).strip()[-200:]}")
    zr = os.path.join(HERE, "7zr.exe")
    if not os.path.isfile(zr):
        log("downloading 7zr.exe (official standalone 7-Zip, ~600 KB)...")
        req = urllib.request.Request("https://www.7-zip.org/a/7zr.exe", headers={"User-Agent": APP_NAME})
        with urllib.request.urlopen(req, timeout=60) as resp, open(zr + ".part", "wb") as f:
            shutil.copyfileobj(resp, f)
        os.replace(zr + ".part", zr)
    log("extracting with 7zr...")
    r = subprocess.run([zr, "e", arc, f"-o{out_dir}", "libmpv-2.dll", "-r", "-y"],
                       capture_output=True, text=True, **_no_window())
    if found():
        return found()
    errors.append(f"7zr: {(r.stderr or r.stdout).strip()[-200:]}")
    raise RuntimeError("could not extract libmpv-2.dll - " + " | ".join(errors))


def install_libmpv(log=print) -> str:
    """Download the latest libmpv (shinchiro Windows build, x86_64) and put libmpv-2.dll next to this file."""
    import re
    import tempfile
    import urllib.request
    api = "https://api.github.com/repos/shinchiro/mpv-winbuild-cmake/releases/latest"
    with urllib.request.urlopen(urllib.request.Request(api, headers={"User-Agent": APP_NAME}), timeout=30) as r:
        rel = json.loads(r.read().decode("utf-8"))
    asset = next((a for a in rel.get("assets", [])
                  if re.match(r"^mpv-dev-x86_64-\d{8}-git-[0-9a-f]+\.7z$", a["name"])), None)
    if not asset:
        raise RuntimeError("could not find the mpv-dev-x86_64 package in the latest mpv-winbuild release")
    td = tempfile.mkdtemp(prefix="ytubeviewer_")
    try:
        arc = os.path.join(td, asset["name"])
        log(f"downloading {asset['name']} ({asset['size'] / 1e6:.0f} MB)...")
        req = urllib.request.Request(asset["browser_download_url"], headers={"User-Agent": APP_NAME})
        with urllib.request.urlopen(req, timeout=120) as resp, open(arc, "wb") as f:
            shutil.copyfileobj(resp, f)
        out = os.path.join(td, "out")
        os.makedirs(out, exist_ok=True)
        dll = _extract_dll(arc, out, log)
        shutil.copy2(dll, os.path.join(HERE, "libmpv-2.dll"))
    finally:
        shutil.rmtree(td, ignore_errors=True)
    return "libmpv-2.dll installed"


def update_ytdlp(log) -> None:
    """Installed app only (run.bat does this for the .venv): keep yt-dlp current - YouTube changes often.
    At most once a day, in the background; the new version is used from the next start."""
    if not INSTALLED:
        return
    stamp = os.path.join(HERE, ".ytdlp_checked")
    try:
        if time.time() - os.path.getmtime(stamp) < 20 * 3600:
            return
    except OSError:
        pass

    def ver():
        r = subprocess.run([RUNTIME_PY, "-c", "import yt_dlp; print(yt_dlp.version.__version__)"],
                           capture_output=True, text=True, timeout=60, **_no_window())
        return r.stdout.strip()

    def work():
        try:
            old = ver()
            r = subprocess.run([RUNTIME_PY, "-m", "pip", "install", "-q", "--disable-pip-version-check",
                                "--no-warn-script-location", "--upgrade", "yt-dlp[default]"],
                               capture_output=True, text=True, timeout=600, **_no_window())
            if r.returncode != 0:
                return                                  # offline etc. - try again next start
            with open(stamp, "w") as f:
                f.write(time.strftime("%Y-%m-%d %H:%M"))
            new = ver()
            if new and new != old:
                log(f"yt-dlp updated to {new} - restart YtubeCatcher to use it")
        except Exception:
            pass
    threading.Thread(target=work, daemon=True).start()


def import_mpv():
    """-> (mpv module or None, error text)."""
    try:
        import mpv  # python-mpv
        return mpv, ""
    except ImportError as ex:
        if "mpv" in str(ex) and "dll" not in str(ex).lower() and "library" not in str(ex).lower():
            return None, "python-mpv is not installed (pip install mpv)"
        return None, f"libmpv could not be loaded: {ex}"
    except OSError as ex:
        return None, f"libmpv could not be loaded: {ex}"


# --------------------------------------------------------------------------- YtubeCatcher bits
def catcher():
    """The ytubecatcher module (search + cookie settings), or None."""
    try:
        sys.path.insert(0, HERE)
        import ytubecatcher
        return ytubecatcher
    except Exception:
        return None


_CZ: list = []


def clearzoom():
    """The clearzoom module (key-frame maths + the Real-ESRGAN renderer), or None. Cached: the preview
    calls this on every frame."""
    if not _CZ:
        try:
            if HERE not in sys.path:
                sys.path.insert(0, HERE)
            import clearzoom as cz
            _CZ.append(cz)
        except Exception:
            _CZ.append(None)
    return _CZ[0]


_VM: list = []


def videomotion_mod():
    """The videomotion module (NAFNet AI motion deblur + RIFE v4.26 slow-mo), or None."""
    if not _VM:
        try:
            if HERE not in sys.path:
                sys.path.insert(0, HERE)
            import videomotion as vm
            _VM.append(vm)
        except Exception:
            _VM.append(None)
    return _VM[0]


_BM: list = []


def bgmmusic_mod():
    """The bgmmusic module (Meta MusicGen Stereo AI BGM generator + mixer), or None."""
    if not _BM:
        try:
            if HERE not in sys.path:
                sys.path.insert(0, HERE)
            import bgmmusic as bm
            _BM.append(bm)
        except Exception:
            _BM.append(None)
    return _BM[0]


_CS: list = []


def channelsplit_mod():
    """The channelsplit module (multi-channel source & speaker separation), or None."""
    if not _CS:
        try:
            if HERE not in sys.path:
                sys.path.insert(0, HERE)
            import channelsplit as cs
            _CS.append(cs)
        except Exception:
            _CS.append(None)
    return _CS[0]


def cookie_settings() -> dict:
    """Sign-in to use -> {cookies_browser, cookies_file}. The viewer's own choice (account menu)
    wins; otherwise YtubeCatcher's YouTube-tab setting is used."""
    acct = load_json(VIEWER_SETTINGS, {}).get("account")
    s = acct if isinstance(acct, dict) else load_json(os.path.join(HERE, "settings.json"), {})
    mode = s.get("cookies_mode", "none")
    if mode == "browser" and s.get("cookies_browser"):
        return {"cookies_browser": s["cookies_browser"], "cookies_file": None}
    if mode == "file" and s.get("cookies_file") and os.path.isfile(s["cookies_file"]):
        return {"cookies_browser": None, "cookies_file": s["cookies_file"]}
    return {"cookies_browser": None, "cookies_file": None}


def video_key(url: str) -> str:
    """Same YouTube video -> same key, whatever form the link has (watch?v=, youtu.be/, shorts/, &t=...)."""
    import re
    m = re.search(r"(?:[?&]v=|youtu\.be/|/shorts/|/embed/|/live/)([A-Za-z0-9_-]{11})", url or "")
    return "yt:" + m.group(1) if m else os.path.normcase(os.path.abspath(url)) if os.path.exists(url or "") else (url or "")


# --------------------------------------------------------------------------- stream sources
# The tool that turns a link into stream URLs. yt-dlp is the default and covers the most sites;
# the others are separate implementations to try when yt-dlp fails on a video. All play signed out
# except yt-dlp. name -> (pip package, module, menu description); lux is a Go program, not a package.
SOURCES = {
    "yt-dlp": ("yt-dlp[default]", "yt_dlp", "YouTube and 1000s of other sites (default)"),
    "streamlink": ("streamlink", "streamlink", "Live streams: YouTube Live, Twitch, Kick, TV sites..."),
    "pytubefix": ("pytubefix", "pytubefix", "YouTube only, its own YouTube client (experimental)"),
    "you-get": ("you-get", "you_get", "YouTube, Bilibili, Youku and other sites (experimental)"),
    "lux": (None, None, "Bilibili, Douyin, iQiyi, Youku and other sites (experimental)"),
}
DEFAULT_SOURCE = "yt-dlp"
LUX_URL = "https://github.com/iawia002/lux/releases/download/v0.24.1/lux_0.24.1_Windows_x86_64.zip"
LUX_EXE = os.path.join(HERE, "lux.exe")
# for tools that do not report the headers their links need (CDNs often refuse urllib's own User-Agent)
BROWSER_UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36"


def _app_python() -> str:
    return RUNTIME_PY if INSTALLED else sys.executable


def ensure_source(source: str, log) -> None:
    """Make the source usable: pip-install its library into this app's Python (or download lux.exe)
    the first time it is chosen."""
    import importlib.util
    if source == "lux":
        if os.path.isfile(LUX_EXE) or shutil.which("lux"):
            return
        import io
        import urllib.request
        import zipfile
        log("Downloading lux (first use)...")
        with urllib.request.urlopen(LUX_URL, timeout=120) as r:
            data = r.read()
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            name = next(n for n in z.namelist() if n.lower().endswith("lux.exe"))
            with z.open(name) as src, open(LUX_EXE, "wb") as dst:
                shutil.copyfileobj(src, dst)
        return
    pkg, mod, _ = SOURCES[source]
    if importlib.util.find_spec(mod):              # found, not imported: streamlink patches urllib3 on import
        return
    log(f"Installing {source} (first use)...")
    r = subprocess.run([_app_python(), "-m", "pip", "install", "-q", "--disable-pip-version-check",
                        "--no-warn-script-location", pkg], capture_output=True, text=True, timeout=900,
                       **_no_window())
    if r.returncode != 0:
        raise RuntimeError(f"could not install {source}:\n" + (r.stderr or r.stdout)[-400:])
    importlib.invalidate_caches()


def resolve_stream(url: str, quality: str, ck: dict, source: str = DEFAULT_SOURCE, log=lambda m: None) -> dict:
    """Link -> {video, audio, headers, title, duration, desc} from the chosen source."""
    source = source if source in SOURCES else DEFAULT_SOURCE
    ensure_source(source, log)
    r = {"streamlink": resolve_streamlink_isolated, "pytubefix": resolve_pytubefix, "you-get": resolve_youget,
         "lux": resolve_lux}.get(source, resolve_ytdlp)(url, quality, ck)
    if source != DEFAULT_SOURCE:
        r["desc"] = (r.get("desc") or "") + f"   |   via {source}"
    return r


def _height(name) -> int | None:
    """'1080p', '720p60', '1920x1080', 'hd720', '高清 1080P' -> 1080 / 720; anything else -> None."""
    import re
    for pat in (r"(\d{3,4})[pP]", r"\d{3,4}x(\d{3,4})", r"hd(\d{3,4})"):
        m = re.search(pat, str(name or ""))
        if m:
            return int(m.group(1))
    return None


def _pick(cands: list, quality: str, size=lambda c: 0):
    """cands: [(label, payload)] -> the one closest to the wanted quality (highest at or below it)."""
    if not cands:
        return None
    if quality == "audio only":
        audio = [c for c in cands if "audio" in str(c[0]).lower()]
        return audio[0] if audio else min(cands, key=lambda c: (_height(c[0]) or 99999, size(c)))
    h = int(quality)
    fit = [c for c in cands if (_height(c[0]) or 0) <= h]
    if fit:
        return max(fit, key=lambda c: (_height(c[0]) or 0, size(c)))
    return min(cands, key=lambda c: (_height(c[0]) or 0, size(c)))


def _join_parts(urls: list[str]) -> str:
    """Several segment URLs -> one mpv EDL link that plays them back to back."""
    urls = [u for u in urls if u]
    return urls[0] if len(urls) == 1 else "edl://" + ";".join(f"%{len(u)}%{u}" for u in urls)


def _run_json(cmd: list[str], what: str):
    import re
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180,
                       **_no_window())
    out = r.stdout.strip()
    try:
        i = min(i for i in (out.find("{"), out.find("[")) if i >= 0)
        return json.loads(out[i:])
    except Exception:  # noqa: BLE001
        err = re.sub(r"\x1b\[[0-9;]*m", "", (r.stderr or "") + "\n" + out)
        # the first meaningful lines - without Go stack frames or you-get's generic "please try" advice
        keep = [ln.strip() for ln in err.splitlines() if ln.strip() and not ln.startswith(("\t", " "))
                and not re.search(r"RuntimeWarning|\.go:\d|^github\.com/|^main\.main|^runtime\.|"
                                  r"you-get: +(\(\d\)|https?:|and report|don't panic|please try)", ln)]
        raise RuntimeError(f"{what} failed:\n" + ("\n".join(keep[:4])[:400] or f"exit code {r.returncode}")) from None


def resolve_streamlink(url: str, quality: str, ck: dict) -> dict:
    """Streamlink: made for live streams (YouTube Live, Twitch, Kick, many TV sites). Signed out only."""
    import streamlink
    sess = streamlink.Streamlink()
    try:
        _, plugin_cls, resolved = sess.resolve_url(url)
    except streamlink.NoPluginError:
        raise RuntimeError("Streamlink does not support this site - try yt-dlp") from None
    plugin = plugin_cls(sess, resolved)
    streams = plugin.streams()
    if not streams:
        raise RuntimeError("Streamlink found no streams (it is mainly for live streams - try yt-dlp)")
    if quality == "audio only":
        name = next((n for n in ("audio_only", "audio_mp4a", "audio_opus", "worst") if n in streams), "worst")
    else:
        h = int(quality)
        fit = [n for n in streams if _height(n) and _height(n) <= h]
        name = max(fit, key=lambda n: (_height(n), n)) if fit else "best" if "best" in streams else next(iter(streams))
    st = streams[name]
    subs = getattr(st, "substreams", None)                          # muxed: separate video + audio
    if subs:
        video, audio = subs[0].to_url(), subs[1].to_url() if len(subs) > 1 else None
    else:
        video, audio = st.to_url(), None
    headers = {k: v for k, v in sess.http.headers.items() if k.lower() in ("user-agent", "referer", "origin")}
    return {"video": video, "audio": audio, "headers": headers, "title": plugin.get_title() or url,
            "duration": None, "desc": name}


def resolve_streamlink_isolated(url: str, quality: str, ck: dict) -> dict:
    """resolve_streamlink in a child Python: importing streamlink patches urllib3, which then trips up
    yt-dlp's requests handler in the same process."""
    code = ("import json, sys; sys.path.insert(0, sys.argv[1]); import ytubeviewer as v\n"
            "try: print(json.dumps(v.resolve_streamlink(sys.argv[2], sys.argv[3], {})))\n"
            "except Exception as ex: print(json.dumps({'error': str(ex) or type(ex).__name__}))")
    d = _run_json([_app_python(), "-c", code, HERE, url, quality], "Streamlink")
    if d.get("error"):
        raise RuntimeError(d["error"])
    return d


def resolve_pytubefix(url: str, quality: str, ck: dict) -> dict:
    """YouTube through pytubefix - its own YouTube client, independent of yt-dlp."""
    from pytubefix import YouTube
    if not video_key(url).startswith("yt:"):
        raise RuntimeError("pytubefix plays YouTube links only")
    yt = YouTube(url, client="ANDROID_VR")
    streams, title = yt.streams, yt.title
    hls = (yt.vid_info.get("streamingData") or {}).get("hlsManifestUrl")
    audio = streams.get_audio_only()
    base = {"headers": {}, "title": title, "duration": yt.length}
    if quality == "audio only":
        if not audio:
            raise RuntimeError("pytubefix found no audio stream")
        return {**base, "video": audio.url, "audio": None, "desc": f"audio {audio.abr or ''}"}
    vids = [(s.resolution, s) for s in streams.filter(adaptive=True, only_video=True) if _height(s.resolution)]
    if not vids:
        if hls:                                                    # live: mpv picks from the HLS master
            return {**base, "video": hls, "audio": None, "duration": None, "desc": "live (HLS)"}
        raise RuntimeError("pytubefix found no video stream")
    v = _pick(vids, quality, size=lambda c: (c[1].fps or 0, c[1].subtype == "mp4"))[1]
    return {**base, "video": v.url, "audio": audio.url if audio else None,
            "desc": f"{v.resolution} {v.video_codec or ''}" + (f" + {audio.abr}" if audio else "")}


def resolve_youget(url: str, quality: str, ck: dict) -> dict:
    """you-get --json: {title, streams: {id: {quality, container, size, src}}, extra: {referer, ua}}.
    src is a list of segment URLs, or [[video segments], [audio segments]] for DASH streams."""
    d = _run_json([_app_python(), "-m", "you_get", "--json", url], "you-get")
    cands = [(f"{st.get('quality') or ''} {sid}", st) for sid, st in (d.get("streams") or {}).items()
             if st.get("src")]
    c = _pick(cands, quality, size=lambda c: c[1].get("size") or 0)
    if not c:
        raise RuntimeError("you-get found no streams")
    src = c[1]["src"]
    if isinstance(src[0], list):
        video, audio = _join_parts(src[0]), _join_parts(src[1]) if len(src) > 1 and src[1] else None
    else:
        video, audio = _join_parts(src), None
    ex = d.get("extra") or {}
    headers = {k: v for k, v in (("Referer", ex.get("referer")), ("User-Agent", ex.get("ua"))) if v}
    return {"video": video, "audio": audio, "headers": headers, "title": d.get("title") or url,
            "duration": None, "desc": c[0].strip()}


def resolve_lux(url: str, quality: str, ck: dict) -> dict:
    """lux -j: [{title, err, streams: {id: {quality, size, parts: [{url}], NeedMux}}}].
    NeedMux streams have the video as the first part and the audio as the second."""
    exe = LUX_EXE if os.path.isfile(LUX_EXE) else shutil.which("lux") or LUX_EXE
    d = _run_json([exe, "-j", url], "lux")
    d = d[0] if isinstance(d, list) and d else d
    if not isinstance(d, dict) or d.get("err"):
        raise RuntimeError(f"lux failed: {d.get('err') if isinstance(d, dict) else d}")
    cands = [(f"{st.get('quality') or ''} {sid}", st) for sid, st in (d.get("streams") or {}).items()
             if st.get("parts")]
    c = _pick(cands, quality, size=lambda c: c[1].get("size") or 0)
    if not c:
        raise RuntimeError("lux found no streams")
    parts = [p.get("url") for p in c[1]["parts"]]
    if c[1].get("NeedMux") and len(parts) >= 2:
        video, audio = parts[0], parts[1]
    else:
        video, audio = _join_parts(parts), None
    return {"video": video, "audio": audio, "headers": {"Referer": url, "User-Agent": BROWSER_UA}, "title": d.get("title") or url,
            "duration": None, "desc": c[0].strip()}


def resolve_ytdlp(url: str, quality: str, ck: dict) -> dict:
    """Ask yt-dlp (same library + sign-in as YtubeCatcher's downloads) for direct stream URLs."""
    import yt_dlp
    yc = catcher()
    if quality == "audio only":
        fmt = "ba[protocol^=http]/ba/b"
    else:
        h = quality
        fmt = (f"bv*[height<=?{h}][protocol^=http]+ba[protocol^=http]/"
               f"bv*[height<=?{h}]+ba/b[height<=?{h}]/b")
    base = {"quiet": True, "no_warnings": True, "noprogress": True, "noplaylist": True, "format": fmt}
    signed = yc.cookie_opts(**ck) if yc else {}
    note = ""
    try:
        with yt_dlp.YoutubeDL({**base, **signed}) as ydl:
            info = ydl.extract_info(url, download=False)
    except Exception as ex:  # noqa: BLE001
        # signed-in requests use YouTube's web player, whose streams need a JS runtime (Deno);
        # the signed-out player does not - so fall back to that before giving up
        if not (signed and yc and yc.is_no_formats_error(str(ex))):
            raise
        with yt_dlp.YoutubeDL(base) as ydl:
            info = ydl.extract_info(url, download=False)
        note = "played signed out (signed-in streams need Deno - it is being set up)"
    if info.get("_type") == "playlist":
        info = next(e for e in info.get("entries") or [] if e)
    rf = info.get("requested_formats") or []
    if rf:
        video = rf[0]["url"]
        audio = rf[1]["url"] if len(rf) > 1 else None
        headers = rf[0].get("http_headers") or info.get("http_headers") or {}
        desc = " + ".join(f.get("format_note") or f.get("format_id") or "?" for f in rf)
    else:
        video, audio = info["url"], None
        headers = info.get("http_headers") or {}
        desc = info.get("format_note") or info.get("format_id") or ""
    return {"video": video, "audio": audio, "headers": headers, "title": info.get("title") or url,
            "duration": info.get("duration"), "desc": desc + (f"   |   {note}" if note else "")}


# --------------------------------------------------------------------------- suggestions (home feed, up next)
def _walk_key(o, key):
    if isinstance(o, dict):
        for k, v in o.items():
            if k == key:
                yield v
            yield from _walk_key(v, key)
    elif isinstance(o, list):
        for x in o:
            yield from _walk_key(x, key)


def _text(t) -> str:
    """YouTube text object ({content} / {simpleText} / {runs:[...]}) -> str."""
    if isinstance(t, str):
        return t
    if not isinstance(t, dict):
        return ""
    if "content" in t:
        return str(t["content"])
    if "simpleText" in t:
        return str(t["simpleText"])
    return "".join(str(r.get("text", "")) for r in t.get("runs") or [] if isinstance(r, dict))


def parse_video_cards(data) -> list[dict]:
    """ytInitialData of a YouTube page -> [{url, id, title, channel, duration, info}] (videos only:
    no Shorts, playlists, mixes or ads)."""
    out, seen = [], set()

    def add(vid, title, channel, duration, info):
        if vid and title and vid not in seen and len(vid) == 11:
            seen.add(vid)
            out.append({"url": "https://www.youtube.com/watch?v=" + vid, "id": vid, "title": title,
                        "channel": channel, "duration": duration if duration and duration[0].isdigit() else
                        ("LIVE" if duration and "live" in duration.lower() else ""), "info": info})
    for lk in _walk_key(data, "lockupViewModel"):
        if not isinstance(lk, dict) or lk.get("contentType") != "LOCKUP_CONTENT_TYPE_VIDEO":
            continue
        md = (lk.get("metadata") or {}).get("lockupMetadataViewModel") or {}
        parts = []                  # home: one row "channel · 5.2K · 1d ago"; watch page: channel row + stats row
        for r in next(_walk_key(md, "metadataRows"), None) or []:
            for p in (r.get("metadataParts") or []) if isinstance(r, dict) else []:
                t = _text(p.get("text")).strip() if isinstance(p, dict) else ""
                if t:
                    if "view" in str(p.get("accessibilityLabel") or "") and "view" not in t:
                        t += " views"
                    parts.append(t)
        badge = next((str(b["text"]) for b in _walk_key(lk.get("contentImage"), "thumbnailBadgeViewModel")
                      if isinstance(b, dict) and b.get("text")), "")
        add(lk.get("contentId"), _text(md.get("title")), parts[0] if parts else "", badge, " • ".join(parts[1:]))
    for key in ("videoRenderer", "compactVideoRenderer", "gridVideoRenderer"):          # older page layouts
        for vr in _walk_key(data, key):
            if not isinstance(vr, dict):
                continue
            info = " • ".join(x for x in (_text(vr.get("shortViewCountText") or vr.get("viewCountText")),
                                          _text(vr.get("publishedTimeText"))) if x)
            add(vr.get("videoId"), _text(vr.get("title")),
                _text(vr.get("longBylineText") or vr.get("ownerText") or vr.get("shortBylineText")),
                _text(vr.get("lengthText")), info)
    return out


def youtube_feed(kind: str, ck: dict, video_id: str | None = None) -> list[dict]:
    """kind 'home': the youtube.com home page (your recommendations when signed in - empty when not);
    kind 'related': the 'Up next' column of a video's watch page."""
    import yt_dlp
    from yt_dlp.networking import Request
    yc = catcher()
    url = "https://www.youtube.com/" if kind == "home" else f"https://www.youtube.com/watch?v={video_id}"
    opts = {"quiet": True, "no_warnings": True, **(yc.cookie_opts(**ck) if yc else {})}
    with yt_dlp.YoutubeDL(opts) as ydl:
        html = ydl.urlopen(Request(url, headers={"Accept-Language": "en-US,en;q=0.9"})).read().decode("utf-8", "replace")
    i = html.find("ytInitialData = ")
    if i < 0:
        i = html.find('ytInitialData"] = ')
    if i < 0:
        raise RuntimeError("YouTube page had no video data")
    data, _ = json.JSONDecoder().raw_decode(html, html.index("{", i))
    items = parse_video_cards(data)
    return [it for it in items if it["id"] != video_id]


# --------------------------------------------------------------------------- fast-fetch stream proxy
class StreamProxy:
    """Local HTTP server between mpv and YouTube's CDN. One long request to googlevideo is paced at about
    playback speed (~1x), so mpv could never get far ahead; short ranged requests are served at full line
    speed. The proxy answers mpv's (range) requests by fetching the stream in CHUNK-sized pieces, so the
    cache-ahead fills at download speed. mpv's own reading provides the back-pressure."""
    CHUNK = 8 * 1024 * 1024

    def __init__(self):
        import http.server
        self.streams: dict[str, tuple[str, dict]] = {}
        self.sizes: dict[str, int] = {}
        proxy = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def do_HEAD(self):
                proxy.serve(self, body=False)

            def do_GET(self):
                proxy.serve(self, body=True)

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def wrap(self, url: str, headers: dict) -> str:
        """Remote http(s) media URL -> local proxied URL (HLS/DASH manifests pass through untouched)."""
        if not url.lower().startswith(("http://", "https://")) or any(
                m in url.lower() for m in (".m3u8", "/manifest/", "hls_playlist")):
            return url
        import hashlib
        key = hashlib.sha1(url.encode()).hexdigest()[:16]
        if len(self.streams) > 40:                             # old links expire anyway
            self.streams.clear()
            self.sizes.clear()
        self.streams[key] = (url, dict(headers or {}))
        return f"http://127.0.0.1:{self.port}/s/{key}"

    def _fetch(self, url, headers, a, b):
        import urllib.request
        req = urllib.request.Request(url, headers={**headers, "Range": f"bytes={a}-{b}"})
        return urllib.request.urlopen(req, timeout=20)

    def _size(self, key, url, headers) -> int | None:
        if key not in self.sizes:
            with self._fetch(url, headers, 0, 0) as r:
                cr = r.headers.get("Content-Range") or ""
                total = cr.rsplit("/", 1)[-1] if "/" in cr else r.headers.get("Content-Length")
                self.sizes[key] = int(total) if total and total.isdigit() else None
        return self.sizes[key]

    def serve(self, h, body: bool):
        import re
        key = h.path.rsplit("/", 1)[-1]
        if key not in self.streams:
            h.send_error(404)
            return
        url, headers = self.streams[key]
        try:
            size = self._size(key, url, headers)
        except Exception as ex:  # noqa: BLE001
            h.send_error(502, str(ex)[:200])
            return
        if not size:
            h.send_error(502, "unknown stream size")
            return
        m = re.match(r"bytes=(\d*)-(\d*)", h.headers.get("Range") or "")
        a, b = 0, size - 1
        if m and (m.group(1) or m.group(2)):
            if m.group(1):
                a = int(m.group(1))
                b = min(int(m.group(2)), size - 1) if m.group(2) else size - 1
            else:                                              # suffix range: last N bytes
                a = max(0, size - int(m.group(2)))
        if a >= size:
            h.send_response(416)
            h.send_header("Content-Range", f"bytes */{size}")
            h.send_header("Content-Length", "0")
            h.end_headers()
            return
        h.send_response(206 if m else 200)
        h.send_header("Content-Type", "application/octet-stream")
        h.send_header("Accept-Ranges", "bytes")
        h.send_header("Content-Length", str(b - a + 1))
        if m:
            h.send_header("Content-Range", f"bytes {a}-{b}/{size}")
        h.end_headers()
        if not body:
            return
        pos = a
        try:
            while pos <= b:
                end = min(b, pos + self.CHUNK - 1)
                for attempt in range(3):
                    try:
                        with self._fetch(url, headers, pos, end) as r:
                            while True:
                                data = r.read(256 * 1024)
                                if not data:
                                    break
                                h.wfile.write(data)
                                pos += len(data)
                        break
                    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                        raise
                    except Exception:  # noqa: BLE001  (upstream hiccup: resume where it stopped)
                        if attempt == 2:
                            raise
                if pos <= end:                                 # upstream ended early
                    return
        except Exception:  # noqa: BLE001  (mpv seeked away / closed the file)
            h.close_connection = True


# --------------------------------------------------------------------------- GUI
# --------------------------------------------------------------------------- GUI theme, fonts, DPI
BG = "#0f0f0f"          # page
SURF = "#212121"        # cards
SURF2 = "#272727"       # chips / hover
LINE = "#303030"
TXT = "#f1f1f1"
SUB = "#aaaaaa"
RED = "#ff0033"
CLIP = "#2ecc71"
AMBER = "#ffb300"
ZOOMC = "#3ea6ff"       # ClearZoom rectangle / key-frame marks
UI = {"font": "Segoe UI" if os.name == "nt" else "DejaVu Sans",      # filled in by init_ui()
      "semi": None, "cjk": None, "scale": 1.0}
_FONT_CACHE: dict = {}


def enable_dpi_awareness() -> None:
    """Without this, Windows bitmap-stretches the whole window on scaled displays -> blurry text."""
    if os.name != "nt":
        return
    import ctypes
    for fn in (lambda: ctypes.windll.shcore.SetProcessDpiAwareness(2),     # per-monitor (8.1+)
               lambda: ctypes.windll.user32.SetProcessDPIAware()):          # system (Vista+)
        try:
            fn()
            return
        except Exception:
            pass


def init_ui(root) -> None:
    """Pick clean fonts that exist on this machine and the pixel scale for this display."""
    import tkinter.font as tkfont
    fams = set(tkfont.families(root))

    def first(*names):
        return next((n for n in names if n in fams), None)
    UI["font"] = first("Segoe UI Variable Text", "Segoe UI", "Inter", "Roboto", "Noto Sans", "DejaVu Sans") or "TkDefaultFont"
    UI["semi"] = first("Segoe UI Variable Text Semibold", "Segoe UI Semibold", "Inter SemiBold", "Roboto Medium",
                       "Noto Sans Medium")
    UI["cjk"] = first("Microsoft YaHei UI", "Microsoft YaHei", "Noto Sans CJK SC", "Noto Sans SC",
                      "Source Han Sans SC", "PingFang SC")
    UI["scale"] = max(1.0, root.winfo_fpixels("1i") / 96.0)
    for name in ("TkDefaultFont", "TkTextFont", "TkMenuFont", "TkTooltipFont"):
        try:
            tkfont.nametofont(name, root).configure(family=UI["font"], size=10)
        except Exception:
            pass


def px(v: float) -> int:
    """Design pixels (at 96 dpi) -> device pixels."""
    return int(round(v * UI["scale"]))


def _has_cjk(text: str) -> bool:
    return any("\u2e80" <= ch <= "\u9fff" or "\uac00" <= ch <= "\ud7af" or "\uff00" <= ch <= "\uffef"
               for ch in (text or ""))


def F(size: int, bold: bool = False, text: str | None = None):
    """UI font: Segoe UI (semibold instead of heavy bold); YaHei UI when the text has CJK."""
    import tkinter.font as tkfont
    fam, weight = UI["font"], "normal"
    if text is not None and UI["cjk"] and _has_cjk(text):
        fam, weight = UI["cjk"], ("bold" if bold else "normal")
    elif bold:
        fam, weight = (UI["semi"], "normal") if UI["semi"] else (UI["font"], "bold")
    key = (fam, size, weight)
    if key not in _FONT_CACHE:
        _FONT_CACHE[key] = tkfont.Font(family=fam, size=size, weight=weight)
    return _FONT_CACHE[key]


# --------------------------------------------------------------------------- anti-aliased drawing
# Tk's canvas draws without anti-aliasing (jagged circles / diagonal edges on Windows). When Pillow
# is available every icon, round button, pill and knob is rendered 4x and downsampled instead.
_AA = 4
_IMG_CACHE: dict = {}


def _pil():
    try:
        from PIL import Image, ImageDraw
        return Image, ImageDraw
    except Exception:
        return None


class _AACanvas:
    """Accepts the tk.Canvas calls draw_icon() makes and paints them with Pillow at 4x."""

    def __init__(self, draw):
        self.d = draw

    @staticmethod
    def _xy(pts):
        flat = []
        for p in pts:
            flat.extend(p if isinstance(p, (list, tuple)) else [p])
        return [v * _AA for v in flat]

    def create_polygon(self, *pts, fill="", outline="", width=1, **kw):
        xy = self._xy(pts)
        pairs = list(zip(xy[0::2], xy[1::2]))
        if fill:
            self.d.polygon(pairs, fill=fill)
        if outline and width:
            self.d.line(pairs + pairs[:1], fill=outline, width=max(1, round(width * _AA)), joint="curve")

    def create_rectangle(self, *c, fill=None, outline=None, width=0, **kw):
        x0, y0, x1, y1 = self._xy(c)
        self.d.rectangle((x0, y0, x1, y1), fill=fill or None,
                         outline=outline or None, width=max(0, round(width * _AA)))

    def create_oval(self, *c, fill=None, outline=None, width=1, **kw):
        x0, y0, x1, y1 = self._xy(c)
        self.d.ellipse((x0, y0, x1, y1), fill=fill or None, outline=outline or None,
                       width=max(1, round(width * _AA)))

    def create_arc(self, *c, start=0, extent=90, outline="black", width=1, **kw):
        x0, y0, x1, y1 = self._xy(c)
        self.d.arc((x0, y0, x1, y1), start=-(start + extent), end=-start, fill=outline,
                   width=max(1, round(width * _AA)))

    def create_line(self, *pts, fill="black", width=1, capstyle=None, arrow=None, arrowshape=None, **kw):
        import math
        xy = self._xy(pts)
        pairs = list(zip(xy[0::2], xy[1::2]))
        wpx = max(1, round(width * _AA))
        if arrow == "last" and len(pairs) >= 2:
            d1, d2, d3 = [v * _AA for v in (arrowshape or (8, 10, 3))]
            (xa, ya), (xb, yb) = pairs[-2], pairs[-1]
            L = math.hypot(xb - xa, yb - ya) or 1
            ux, uy = (xb - xa) / L, (yb - ya) / L
            pairs[-1] = (xb - ux * d1 * 0.6, yb - uy * d1 * 0.6)      # stop the shaft inside the head
            self.d.line(pairs, fill=fill, width=wpx, joint="curve")
            bx, by = xb - ux * d2, yb - uy * d2
            self.d.polygon([(xb, yb), (bx - uy * (d3 + wpx / 2), by + ux * (d3 + wpx / 2)),
                            (xb - ux * d1, yb - uy * d1), (bx + uy * (d3 + wpx / 2), by - ux * (d3 + wpx / 2))],
                           fill=fill)
        else:
            self.d.line(pairs, fill=fill, width=wpx, joint="curve")
        if capstyle in ("round", "projecting"):
            r = wpx / 2
            for x, y in (pairs[0], pairs[-1]):
                self.d.ellipse((x - r, y - r, x + r, y + r), fill=fill)

    def rounded(self, x0, y0, x1, y1, r, fill):
        self.d.rounded_rectangle([v * _AA for v in (x0, y0, x1, y1)], radius=r * _AA, fill=fill)


def aa_image(key, w: int, h: int, paint):
    """Cached anti-aliased RGBA PhotoImage (transparent background); paint(canvas_like) draws in w x h."""
    import base64
    import io
    import tkinter as tk
    if key in _IMG_CACHE:
        return _IMG_CACHE[key]
    mods = _pil()
    if not mods:
        return None
    Image, ImageDraw = mods
    im = Image.new("RGBA", (max(1, w) * _AA, max(1, h) * _AA), (0, 0, 0, 0))
    paint(_AACanvas(ImageDraw.Draw(im)))
    im = im.resize((max(1, w), max(1, h)), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "PNG")
    img = tk.PhotoImage(data=base64.b64encode(buf.getvalue()).decode("ascii"))
    _IMG_CACHE[key] = img
    return img


def _rrect(cv, x0, y0, x1, y1, r, **kw):
    """Rounded rectangle (anti-aliased when drawn through aa_image)."""
    if isinstance(cv, _AACanvas):
        return cv.rounded(x0, y0, x1, y1, r, kw.get("fill"))
    r = max(0, min(r, (x1 - x0) / 2, (y1 - y0) / 2))
    pts = [x0 + r, y0, x1 - r, y0, x1, y0, x1, y0 + r, x1, y1 - r, x1, y1, x1 - r, y1,
           x0 + r, y1, x0, y1, x0, y1 - r, x0, y0 + r, x0, y0]
    return cv.create_polygon(pts, smooth=True, **kw)


def icon_img(name: str, size: int, color: str, circle: str | None = None, icon_frac: float = 0.55):
    """An icon (optionally on a filled circle) as an anti-aliased image, or None without Pillow."""
    def paint(c):
        if circle:
            c.create_oval(1, 1, size - 1, size - 1, fill=circle, outline="", width=0)
        draw_icon(c, name, size / 2, size / 2, size * icon_frac, color)
    return aa_image(("icon", name, size, color, circle, icon_frac), size, size, paint)


def dot_img(d: int, color: str):
    return aa_image(("dot", d, color), d, d, lambda c: c.create_oval(0.5, 0.5, d - 0.5, d - 0.5, fill=color,
                                                                    outline="", width=0))


def icon_label(parent, name: str, size: int, color: str, bg: str):
    """Static icon (anti-aliased when Pillow is present)."""
    import tkinter as tk
    img = icon_img(name, size, color, icon_frac=0.9)
    if img:
        lb = tk.Label(parent, image=img, bg=bg, bd=0)
        lb.image = img
        return lb
    cv = tk.Canvas(parent, width=size, height=size, bg=bg, highlightthickness=0)
    draw_icon(cv, name, size / 2, size / 2, size * 0.9, color)
    return cv


def draw_icon(cv, name: str, cx: float, cy: float, size: float, color: str):
    """Vector icons in a 24x24 design box centred on (cx, cy)."""
    k = size / 24.0

    def P(*xy):
        return [cx + (v - 12) * k if i % 2 == 0 else cy + (v - 12) * k for i, v in enumerate(xy)]
    w = max(1.5, 2 * k)
    if name == "play":
        cv.create_polygon(P(7, 4, 20, 12, 7, 20), fill=color, outline=color, joinstyle="round")
    elif name == "pause":
        cv.create_rectangle(P(6, 4, 10, 20), fill=color, width=0)
        cv.create_rectangle(P(14, 4, 18, 20), fill=color, width=0)
    elif name in ("back", "fwd"):
        pts = [(12, 5, 3, 12, 12, 19), (21, 5, 12, 12, 21, 19)] if name == "back" else \
              [(3, 5, 12, 12, 3, 19), (12, 5, 21, 12, 12, 19)]
        for t in pts:
            cv.create_polygon(P(*t), fill=color, outline=color)
    elif name in ("frame_back", "frame_fwd"):
        if name == "frame_back":
            cv.create_rectangle(P(5, 6, 7.5, 18), fill=color, width=0)
            cv.create_polygon(P(19, 6, 9, 12, 19, 18), fill=color, outline=color)
        else:
            cv.create_rectangle(P(16.5, 6, 19, 18), fill=color, width=0)
            cv.create_polygon(P(5, 6, 15, 12, 5, 18), fill=color, outline=color)
    elif name in ("volume", "mute"):
        cv.create_polygon(P(3, 9, 7, 9, 12, 4.5, 12, 19.5, 7, 15, 3, 15), fill=color, outline=color)
        if name == "volume":
            cv.create_arc(P(8, 8, 16, 16), start=-50, extent=100, style="arc", outline=color, width=w)
            cv.create_arc(P(6, 4.5, 20, 19.5), start=-50, extent=100, style="arc", outline=color, width=w)
        else:
            cv.create_line(P(15, 9, 21, 15), fill=color, width=w)
            cv.create_line(P(21, 9, 15, 15), fill=color, width=w)
    elif name in ("fullscreen", "unfullscreen"):
        segs = [(3, 9, 3, 3, 9, 3), (15, 3, 21, 3, 21, 9), (21, 15, 21, 21, 15, 21), (9, 21, 3, 21, 3, 15)]
        if name == "unfullscreen":
            segs = [(3, 9, 9, 9, 9, 3), (15, 3, 15, 9, 21, 9), (21, 15, 15, 15, 15, 21), (9, 21, 9, 15, 3, 15)]
        for sg in segs:
            cv.create_line(P(*sg), fill=color, width=w, capstyle="projecting", joinstyle="miter")
    elif name == "search":
        cv.create_oval(P(3.5, 3.5, 15.5, 15.5), outline=color, width=w)
        cv.create_line(P(14, 14, 20.5, 20.5), fill=color, width=w * 1.3, capstyle="round")
    elif name == "loop":
        cv.create_line(P(5, 13, 5, 7, 18, 7), fill=color, width=w, arrow="last",
                       arrowshape=(6 * k, 7 * k, 3 * k))
        cv.create_line(P(19, 11, 19, 17, 6, 17), fill=color, width=w, arrow="last",
                       arrowshape=(6 * k, 7 * k, 3 * k))
    elif name == "trash":
        cv.create_line(P(4, 6.5, 20, 6.5), fill=color, width=w)
        cv.create_line(P(9.5, 6.5, 9.5, 3.5, 14.5, 3.5, 14.5, 6.5), fill=color, width=w)
        cv.create_polygon(P(6, 8.5, 18, 8.5, 17, 20.5, 7, 20.5), fill="", outline=color, width=w)
    elif name == "send":
        cv.create_polygon(P(3, 3.5, 21.5, 12, 3, 20.5, 5.5, 12), fill=color, outline=color, joinstyle="round")
    elif name == "close":
        cv.create_line(P(5, 5, 19, 19), fill=color, width=w)
        cv.create_line(P(19, 5, 5, 19), fill=color, width=w)
    elif name == "mark_in":
        cv.create_line(P(9, 4, 5, 4, 5, 20, 9, 20), fill=color, width=w * 1.2)
        cv.create_polygon(P(10, 7, 19, 12, 10, 17), fill=color, outline=color)
    elif name == "mark_out":
        cv.create_line(P(15, 4, 19, 4, 19, 20, 15, 20), fill=color, width=w * 1.2)
        cv.create_rectangle(P(6, 7.5, 13, 16.5), fill=color, width=0)
    elif name == "logo":
        _rrect(cv, *P(1, 4.5, 23, 19.5), 5 * k, fill=RED, outline="")
        cv.create_polygon(P(9.5, 8, 16.5, 12, 9.5, 16), fill="white", outline="white")
    elif name == "camera":
        cv.create_polygon(P(8, 6, 9.5, 3.5, 14.5, 3.5, 16, 6), fill=color, outline=color, joinstyle="round")
        cv.create_polygon(P(2.5, 6, 21.5, 6, 21.5, 19.5, 2.5, 19.5), fill="", outline=color, width=w,
                          joinstyle="round")
        cv.create_oval(P(8, 8.5, 16, 16.5), outline=color, width=w)
        cv.create_oval(P(17.6, 7.8, 19.4, 9.6), fill=color, outline="")
    elif name == "open":
        cv.create_polygon(P(2.5, 5, 9, 5, 11, 7.5, 21.5, 7.5, 21.5, 19.5, 2.5, 19.5), fill="", outline=color,
                          width=w, joinstyle="round")
        cv.create_line(P(12, 10.5, 12, 17), fill=color, width=w)
        cv.create_line(P(8.7, 13.75, 15.3, 13.75), fill=color, width=w)
    elif name == "film":
        cv.create_rectangle(P(3, 5, 21, 19), fill="", outline=color, width=w)
        for y_ in (6.8, 15.2):
            for x_ in (5.2, 9.4, 13.6, 17.8):
                cv.create_rectangle(P(x_ - 0.9, y_ - 0.9, x_ + 0.9, y_ + 0.9), fill=color, width=0)
        cv.create_line(P(3, 9.5, 21, 9.5), fill=color, width=w * 0.7)
        cv.create_line(P(3, 14.5, 21, 14.5), fill=color, width=w * 0.7)
    elif name == "download":
        cv.create_line(P(12, 3, 12, 15), fill=color, width=w * 1.2)
        cv.create_polygon(P(6.5, 10, 12, 16, 17.5, 10), fill=color, outline=color)
        cv.create_line(P(4, 17, 4, 20.5, 20, 20.5, 20, 17), fill=color, width=w * 1.2)
    elif name == "folder":
        cv.create_polygon(P(3, 6, 9, 6, 11, 8.5, 21, 8.5, 21, 19, 3, 19), fill="", outline=color, width=w,
                          joinstyle="round")
    elif name == "user":
        cv.create_oval(P(8, 3.5, 16, 11.5), outline=color, width=w)
        cv.create_arc(P(4, 13, 20, 29), start=0, extent=180, style="arc", outline=color, width=w)
    elif name == "check":
        cv.create_line(P(4.5, 12.5, 9.5, 17.5, 19.5, 6.5), fill=color, width=w * 1.3, capstyle="round",
                       joinstyle="round")
    elif name == "home":
        cv.create_line(P(3, 11.5, 12, 3.5, 21, 11.5), fill=color, width=w, capstyle="round", joinstyle="round")
        cv.create_line(P(5.5, 9.5, 5.5, 20.5, 10, 20.5, 10, 14.5, 14, 14.5, 14, 20.5, 18.5, 20.5, 18.5, 9.5),
                       fill=color, width=w, joinstyle="round")
    elif name == "refresh":
        cv.create_arc(P(4, 4, 20, 20), start=70, extent=290, style="arc", outline=color, width=w)
        cv.create_polygon(P(11.5, 1.5, 17.5, 4.5, 12, 8.5), fill=color, outline=color, joinstyle="round")
    elif name == "zoom":
        cv.create_oval(P(3, 3, 16, 16), outline=color, width=w)
        cv.create_line(P(14.5, 14.5, 21, 21), fill=color, width=w * 1.3, capstyle="round")
        cv.create_line(P(9.5, 6.5, 9.5, 12.5), fill=color, width=w)
        cv.create_line(P(6.5, 9.5, 12.5, 9.5), fill=color, width=w)
    elif name == "edit":
        cv.create_line(P(5, 19, 6, 15, 16, 5, 19, 8, 9, 18, 5, 19), fill=color, width=w)
        cv.create_line(P(14, 7, 17, 10), fill=color, width=w)
    elif name == "scissors":
        cv.create_oval(P(3, 14, 9, 20), outline=color, width=w)
        cv.create_oval(P(15, 14, 21, 20), outline=color, width=w)
        cv.create_line(P(8, 15, 19, 3), fill=color, width=w)
        cv.create_line(P(16, 15, 5, 3), fill=color, width=w)
    elif name == "sliders":
        for y_, kx in ((6, 9), (12, 16), (18, 10)):
            cv.create_line(P(3.5, y_, 20.5, y_), fill=color, width=w, capstyle="round")
            cv.create_oval(P(kx - 2.3, y_ - 2.3, kx + 2.3, y_ + 2.3), fill=color, outline=color)
    elif name == "music":
        cv.create_oval(P(3.5, 14.5, 9.5, 19.5), fill=color, outline=color)
        cv.create_oval(P(14.5, 12.5, 20.5, 17.5), fill=color, outline=color)
        cv.create_line(P(9, 16.5, 9, 5.5, 20, 3.5, 20, 14.5), fill=color, width=w, capstyle="round", joinstyle="round")
    elif name == "chev_r":
        cv.create_polygon(P(8.5, 5.5, 17, 12, 8.5, 18.5), fill=color, outline=color, joinstyle="round")
    elif name == "chev_d":
        cv.create_polygon(P(5.5, 8.5, 18.5, 8.5, 12, 17), fill=color, outline=color, joinstyle="round")


class Tooltip:
    def __init__(self, widget, text: str):
        self.w, self.text, self.tip, self.job = widget, text, None, None
        widget.bind("<Enter>", self._arm, add="+")
        widget.bind("<Leave>", self._hide, add="+")
        widget.bind("<ButtonPress>", self._hide, add="+")

    def _arm(self, _e=None):
        self.job = self.w.after(450, self._show)

    def _show(self):
        import tkinter as tk
        if self.tip or not self.text:
            return
        x = self.w.winfo_rootx() + self.w.winfo_width() // 2
        y = self.w.winfo_rooty() - px(32)
        self.tip = tk.Toplevel(self.w)
        self.tip.wm_overrideredirect(True)
        self.tip.attributes("-topmost", True)
        lb = tk.Label(self.tip, text=self.text, bg="#3a3a3a", fg=TXT, font=F(9), padx=px(8), pady=px(4))
        lb.pack()
        self.tip.update_idletasks()
        self.tip.geometry(f"+{x - lb.winfo_reqwidth() // 2}+{max(0, y)}")

    def _hide(self, _e=None):
        if self.job:
            self.w.after_cancel(self.job)
            self.job = None
        if self.tip:
            self.tip.destroy()
            self.tip = None


def popup_above(menu, widget) -> None:
    """Open a menu just above the widget that opened it (measured, so it never covers the widget)."""
    menu.update_idletasks()
    y = widget.winfo_rooty() - menu.winfo_reqheight() - px(6)
    if y < 0:                                   # no room above: open below instead
        y = widget.winfo_rooty() + widget.winfo_height() + px(6)
    menu.tk_popup(widget.winfo_rootx(), y)


def icon_button(parent, icon: str, command, size: int = 40, bg: str = BG, fg: str = TXT,
                tip: str = "", hover: str = "#3a3a3a", icon_size: float | None = None):
    """Round, hover-highlighted icon button (like YouTube's player controls). size is in design px."""
    import tkinter as tk
    s = px(size)
    frac = (icon_size / size) if icon_size else 0.55
    cv = tk.Canvas(parent, width=s, height=s, bg=bg, highlightthickness=0, bd=0, cursor="hand2")
    cv.icon, cv.fg, cv.ring = icon, fg, None

    def draw(hot=False):
        cv.delete("all")
        circle = hover if hot else cv.ring
        img = icon_img(cv.icon, s, cv.fg, circle=circle, icon_frac=frac)
        if img:
            cv.create_image(s / 2, s / 2, image=img)
            return
        if circle:
            cv.create_oval(2, 2, s - 2, s - 2, fill=circle, outline="")
        draw_icon(cv, cv.icon, s / 2, s / 2, s * frac, cv.fg)
    cv.set_icon = lambda name: (setattr(cv, "icon", name), draw())
    cv.set_active = lambda on, col=RED, ring="#3a1016": (setattr(cv, "fg", col if on else fg),
                                                          setattr(cv, "ring", ring if on else None), draw())
    cv.bind("<Enter>", lambda e: draw(True))
    cv.bind("<Leave>", lambda e: draw(False))
    cv.bind("<ButtonRelease-1>", lambda e: command() if 0 <= e.x < s and 0 <= e.y < s else None)
    draw()
    cv.tooltip = Tooltip(cv, tip) if tip else None
    return cv


def pill_button(parent, text: str, command, icon: str | None = None, bg: str = SURF2, fg: str = TXT,
                hover: str = "#3f3f3f", parent_bg: str = BG, height: int = 36, tip: str = "",
                font_size: int = 10, bold: bool = True):
    """Rounded 'chip' button with an optional icon (YouTube's Subscribe/Share style). height in design px."""
    import tkinter as tk
    f = F(font_size, bold)
    h = px(height)
    iw = round(h * 0.5) if icon else 0
    gap = px(8)

    def calc_w():
        return int(f.measure(cv.text) + iw + (h * 0.95 if icon else h * 0.8) + (gap if icon and cv.text else 0))
    cv = tk.Canvas(parent, width=10, height=h, bg=parent_bg, highlightthickness=0, bd=0, cursor="hand2")
    cv.text, cv.colors = text, (bg, hover, fg)

    def draw(hot=False):
        b, hv, c = cv.colors
        width = calc_w()
        if int(cv.cget("width")) != width:
            cv.configure(width=width)
        cv.delete("all")
        fill = hv if hot else b
        bgimg = aa_image(("pill", width, h, fill), width, h,
                         lambda k: _rrect(k, 0, 0, width, h, h / 2, fill=fill)) if fill != parent_bg else None
        if bgimg:
            cv.create_image(0, 0, image=bgimg, anchor="nw")
        elif fill != parent_bg:
            _rrect(cv, 0, 0, width - 1, h - 1, h / 2, fill=fill, outline="")
        x = h * 0.45
        if icon:
            img = icon_img(icon, iw, c, icon_frac=1.0)
            if img:
                cv.create_image(x + iw / 2, h / 2, image=img)
            else:
                draw_icon(cv, icon, x + iw / 2, h / 2, iw, c)
            x += iw + gap
        cv.create_text(x if icon else width / 2, h / 2, text=cv.text, fill=c, font=f,
                       anchor="w" if icon else "center")
    cv.redraw = draw
    cv.bind("<Enter>", lambda e: draw(True))
    cv.bind("<Leave>", lambda e: draw(False))
    cv.bind("<ButtonRelease-1>", lambda e: command(e) if 0 <= e.x < calc_w() and 0 <= e.y < h else None)
    draw()
    cv.tooltip = Tooltip(cv, tip) if tip else None
    return cv


def segmented_bar(parent, items, parent_bg: str = SURF, bg: str = "#151515", border: str = "#2e2e2e",
                  height: int = 32, font_size: int = 9):
    """Pill-inside-pill segmented control on a single anti-aliased Canvas."""
    import tkinter as tk
    f = F(font_size, False)
    f_on = F(font_size, True)
    h = px(height)
    pad = px(3)
    ih = max(px(16), h - 2 * pad)
    gap = px(2)
    cv = tk.Canvas(parent, width=10, height=h, bg=parent_bg, highlightthickness=0, bd=0, cursor="hand2")
    segs = [{"key": k, "text": lb, "cmd": cmd, "tip": tip, "on": False, "muted": False, "x0": 0, "x1": 0}
            for k, lb, cmd, tip in items]
    hot = [-1]
    tip_obj = Tooltip(cv, "")

    def layout():
        x = pad
        for s in segs:
            fw = max(f.measure(s["text"]), f_on.measure(s["text"]))
            sw = int(fw + ih * 0.92)
            s["x0"], s["x1"] = x, x + sw
            x += sw + gap
        return max(h, x - gap + pad)

    def draw():
        w = layout()
        if int(cv.cget("width")) != w:
            cv.configure(width=w)
        cv.delete("all")
        bgimg = aa_image(("segtrack", w, h, bg, border), w, h,
                         lambda k: (_rrect(k, 0, 0, w, h, h / 2, fill=border),
                                    _rrect(k, 1, 1, w - 1, h - 1, (h - 2) / 2, fill=bg)))
        if bgimg:
            cv.create_image(0, 0, image=bgimg, anchor="nw")
        else:
            _rrect(cv, 0, 0, w - 1, h - 1, h / 2, fill=bg, outline=border)
        for i, s in enumerate(segs):
            sw = s["x1"] - s["x0"]
            is_hot = (i == hot[0])
            if s["on"]:
                fill, fg, fn = ("#e2e2e2" if is_hot else "#f1f1f1"), "#0f0f0f", f_on
            elif s["muted"]:
                fill, fg, fn = ("#202020" if is_hot else None), "#666666", f
            else:
                fill, fg, fn = ("#282828" if is_hot else None), (TXT if is_hot else SUB), f
            if fill:
                pimg = aa_image(("pill", sw, ih, fill), sw, ih,
                                lambda k, sw=sw, fill=fill: _rrect(k, 0, 0, sw, ih, ih / 2, fill=fill))
                if pimg:
                    cv.create_image(s["x0"], pad, image=pimg, anchor="nw")
                else:
                    _rrect(cv, s["x0"], pad, s["x1"] - 1, pad + ih - 1, ih / 2, fill=fill, outline="")
            cv.create_text((s["x0"] + s["x1"]) / 2, h / 2, text=s["text"], fill=fg, font=fn, anchor="center")

    def hit(x):
        for i, s in enumerate(segs):
            if s["x0"] <= x < s["x1"]:
                return i
        return -1

    def on_move(e):
        i = hit(e.x)
        if i != hot[0]:
            hot[0] = i
            tip_obj._hide()
            tip_obj.text = segs[i]["tip"] if i >= 0 else ""
            if tip_obj.text:
                tip_obj._arm()
            draw()

    def on_leave(_e):
        if hot[0] != -1:
            hot[0] = -1
            draw()

    def on_up(e):
        if 0 <= e.y < h:
            i = hit(e.x)
            if i >= 0:
                segs[i]["cmd"](e)

    cv.bind("<Motion>", on_move)
    cv.bind("<Leave>", on_leave)
    cv.bind("<ButtonRelease-1>", on_up)
    by_key = {s["key"]: s for s in segs}

    def set_item(key, on=None, text=None, muted=None, tip=None):
        s = by_key[key]
        if on is not None:
            s["on"] = on
        if text is not None:
            s["text"] = text
        if muted is not None:
            s["muted"] = muted
        if tip is not None:
            s["tip"] = tip

    cv.set_item = set_item
    cv.redraw = draw
    draw()
    return cv


def fetch_thumb_png(video_id: str, w: int, h: int) -> bytes | None:
    """YouTube thumbnail -> PNG bytes at w x h (Pillow if present, else the bundled ffmpeg)."""
    import urllib.request
    jpg = None
    for name in (("hq720.jpg", "mqdefault.jpg") if w > 320 else ("mqdefault.jpg",)):   # hq720: 1280x720, not on all
        try:
            req = urllib.request.Request(f"https://i.ytimg.com/vi/{video_id}/{name}",
                                         headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=15) as r:
                jpg = r.read()
            break
        except Exception:
            continue
    if not jpg:
        return None
    try:
        import io
        from PIL import Image
        from PIL import ImageDraw
        im = Image.open(io.BytesIO(jpg)).convert("RGBA").resize((w, h), Image.LANCZOS)
        mask = Image.new("L", (w * 4, h * 4), 0)
        ImageDraw.Draw(mask).rounded_rectangle((0, 0, w * 4 - 1, h * 4 - 1), radius=max(4, w // 21) * 4, fill=255)
        im.putalpha(mask.resize((w, h), Image.LANCZOS))
        out = io.BytesIO()
        im.save(out, "PNG")
        return out.getvalue()
    except Exception:
        pass
    yc = catcher()
    ff = yc.find_ffmpeg() if yc else shutil.which("ffmpeg")
    if not ff:
        return None
    try:
        r = subprocess.run([ff, "-loglevel", "error", "-i", "pipe:0", "-vf", f"scale={w}:{h}",
                            "-f", "image2pipe", "-vcodec", "png", "pipe:1"], input=jpg,
                           capture_output=True, timeout=20, **_no_window())
        return r.stdout or None
    except Exception:
        return None


def fmt_ago(t) -> str:
    try:
        d = max(0, time.time() - float(t))
    except (TypeError, ValueError):
        return ""
    for sec, unit in ((86400 * 365, "year"), (86400 * 30, "month"), (86400 * 7, "week"), (86400, "day"),
                      (3600, "hour"), (60, "minute")):
        if d >= sec:
            n = int(d // sec)
            return f"{n} {unit}{'s' if n != 1 else ''} ago"
    return "just now"


def qual_label(v: str) -> str:
    return "Audio" if v == "audio only" else f"{v}p"


def local_thumb_png(path: str, w: int, h: int) -> bytes | None:
    """A frame from a local video (or a waveform-ish placeholder for audio) as a rounded PNG."""
    yc = catcher()
    ff = yc.find_ffmpeg() if yc else shutil.which("ffmpeg")
    if not ff or not os.path.isfile(path):
        return None
    for ss in ("5", "0"):
        try:
            r = subprocess.run([ff, "-loglevel", "error", "-ss", ss, "-i", path, "-frames:v", "1",
                                "-vf", f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h}",
                                "-f", "image2pipe", "-vcodec", "png", "pipe:1"],
                               capture_output=True, stdin=subprocess.DEVNULL, timeout=20, **_no_window())
        except Exception:
            return None
        if r.stdout:
            try:
                import io
                from PIL import Image, ImageDraw
                im = Image.open(io.BytesIO(r.stdout)).convert("RGBA")
                mask = Image.new("L", (w * 4, h * 4), 0)
                ImageDraw.Draw(mask).rounded_rectangle((0, 0, w * 4 - 1, h * 4 - 1),
                                                       radius=max(4, w // 21) * 4, fill=255)
                im.putalpha(mask.resize((w, h), Image.LANCZOS))
                out = io.BytesIO()
                im.save(out, "PNG")
                return out.getvalue()
            except Exception:
                return r.stdout
    return None


def safe_name(text: str, limit: int = 80) -> str:
    bad = '<>:"/\\|?*\n\r\t'
    t = "".join("_" if c in bad else c for c in (text or "")).strip(" .")
    return (t[:limit].rstrip(" .") or "frame")


def fmt_views(n) -> str:
    try:
        n = int(n)
    except (TypeError, ValueError):
        return ""
    for div, suf in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if n >= div:
            v = n / div
            return f"{v:.1f}".rstrip("0").rstrip(".") + suf + " views"
    return f"{n} views" if n else ""


def clamp_lines(text: str, font, width: int, n: int = 2) -> str:
    """Wrap text to width pixels (word-wise; CJK per character) and keep at most n lines, ending in '…'."""
    import re
    lines, cur = [], ""
    for tok in re.findall(r"[　-鿿가-힯＀-￯]|[^\s　-鿿가-힯＀-￯]+\s*|\s+",
                          text or ""):
        if font.measure(cur + tok) <= width:
            cur += tok
            continue
        if cur.strip():
            lines.append(cur.rstrip())
        cur = ""
        while font.measure(tok.rstrip()) > width and len(tok) > 1:       # a token wider than the line
            k = len(tok)
            while k > 1 and font.measure(tok[:k]) > width:
                k -= 1
            lines.append(tok[:k])
            tok = tok[k:]
        cur = tok.lstrip()
        if len(lines) > n:
            break
    if cur.strip():
        lines.append(cur.rstrip())
    if len(lines) > n:
        last = lines[n - 1]
        while last and font.measure(last + "…") > width:
            last = last[:-1]
        lines = lines[:n - 1] + [last.rstrip() + "…"]
    return "\n".join(lines)


# --------------------------------------------------------------------------- GUI
def run_gui(initial_url: str | None = None):
    import base64
    import tkinter as tk
    from tkinter import messagebox

    st = load_json(VIEWER_SETTINGS, {})
    enable_dpi_awareness()
    if os.name == "nt":                     # own taskbar button + icon (not python's); matches the installer shortcut
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_USER_MODEL_ID)
        except Exception:
            pass
    root = tk.Tk()
    init_ui(root)
    root.title(APP_NAME)
    for ico in (os.path.join(HERE, "ytubecatcher.ico"), os.path.join(HERE, "installer", "ytubecatcher.ico")):
        if os.path.isfile(ico):
            try:
                root.iconbitmap(default=ico)
            except Exception:
                pass
            break
    def initial_geometry() -> str:
        """Saved size, converted to this display's scale and clamped to the screen."""
        import re
        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        m = re.match(r"(\d+)x(\d+)(?:([+-]-?\d+)([+-]-?\d+))?", st.get("geometry") or "")
        f = UI["scale"] / float(st.get("geometry_scale") or 1.0)
        w, h = (int(int(m.group(1)) * f), int(int(m.group(2)) * f)) if m else (px(1480), px(960))
        w, h = min(w, sw - px(20)), min(h, sh - px(60))
        if m and m.group(3):
            # Tk writes "+-68" for a window partly off the left/top edge
            x, y = int(m.group(3).lstrip("+")), int(m.group(4).lstrip("+"))
            if 0 <= x < sw - px(100) and 0 <= y < sh - px(100):
                return f"{w}x{h}{x:+d}{y:+d}"
        return f"{w}x{h}+{max(0, (sw - w) // 2)}+{max(0, (sh - h) // 3)}"
    root.geometry(initial_geometry())
    root.minsize(px(1000), px(640))
    root.configure(bg=BG)
    q: queue.Queue = queue.Queue()
    yc = catcher()
    menu_kw = dict(tearoff=0, bg="#282828", fg=TXT, activebackground="#3d3d3d", activeforeground=TXT,
                   bd=0, font=F(10), activeborderwidth=px(4))

    # =========================================================== top bar
    top = tk.Frame(root, bg=BG, height=px(60))
    top.pack(fill="x")
    top.pack_propagate(False)
    home_btn = icon_button(top, "home", lambda: show_home(), size=40, bg=BG, hover=SURF2,
                           tip="Home: recommended videos")
    home_btn.pack(side="left", padx=(px(12), 0))
    logo = icon_label(top, "logo", px(38), RED, BG)
    logo.pack(side="left", padx=(px(6), px(4)))
    app_lbl = tk.Label(top, text=APP_NAME, bg=BG, fg=TXT, font=F(15, True))
    app_lbl.pack(side="left")
    for w_ in (logo, app_lbl):                                  # like youtube.com: the logo goes home
        w_.configure(cursor="hand2")
        w_.bind("<Button-1>", lambda e: show_home())

    right_top = tk.Frame(top, bg=BG)
    right_top.pack(side="right", padx=px(16))
    acct_chip = pill_button(right_top, "not signed in", lambda e: account_menu(e), icon="user", bg=BG,
                            hover=SURF2, fg="#3ea6ff", parent_bg=BG, height=36, tip="YouTube account",
                            font_size=9)
    acct_chip.pack(side="right")

    sbox = tk.Frame(top, bg=BG)
    sbox.pack(side="left", fill="x", expand=True, padx=(px(60), px(60)))
    sb_in = tk.Frame(sbox, bg=LINE)                      # 1px border
    sb_in.pack(side="left", fill="x", expand=True, pady=px(12))
    query_var = tk.StringVar(value=st.get("query", ""))
    q_entry = tk.Entry(sb_in, textvariable=query_var, bg="#121212", fg=TXT, insertbackground=TXT,
                       relief="flat", font=F(12), highlightthickness=0, bd=0)
    q_entry.pack(side="left", fill="both", expand=True, padx=(px(1), 0), pady=1, ipady=px(6), ipadx=px(12))
    s_btn = icon_button(sb_in, "search", lambda: go_search(), size=34, bg=SURF2, hover="#3a3a3a",
                        tip="Search, or paste a video URL (Enter)")
    s_btn.pack(side="left", padx=(px(1), px(1)), pady=1, ipadx=px(10))
    open_btn = icon_button(sbox, "open", lambda: open_file(), size=40, bg=BG, hover=SURF2,
                           tip="Play a video or audio file from your computer (Ctrl+O)")
    open_btn.pack(side="left", padx=(px(10), 0))

    # =========================================================== body: player | results
    body = tk.Frame(root, bg=BG)
    body.pack(fill="both", expand=True, padx=(px(24), px(12)), pady=(px(4), px(12)))
    body.columnconfigure(0, weight=1)
    body.columnconfigure(1, weight=0, minsize=px(410))
    body.rowconfigure(0, weight=1)

    col = tk.Frame(body, bg=BG)
    col.grid(row=0, column=0, sticky="nsew")
    side = tk.Frame(body, bg=BG, width=px(410))
    side.grid(row=0, column=1, sticky="nsew", padx=(px(24), 0))
    side.grid_propagate(False)

    # ---------------- player box (video + control bar, black like YouTube's player)
    pbox = tk.Frame(col, bg="black")
    pbox.pack(fill="both", expand=True)
    video = tk.Frame(pbox, bg="black", width=px(640), height=px(300))
    video.pack(fill="both", expand=True)
    msg_lbl = tk.Label(video, bg="black", fg="#c8c8c8", font=F(12), justify="center", wraplength=px(420))
    msg_lbl.place(relx=0.5, rely=0.5, anchor="center")

    zc = tk.Canvas(pbox, bg="black", highlightthickness=0, cursor="crosshair")    # ClearZoom editor (placed on top)
    zs_lbl = tk.Label(pbox, bg="black", bd=0)     # ClearZoom: the paused frame, upscaled sharp (placed on top)
    seek = tk.Canvas(pbox, height=px(20), bg="black", highlightthickness=0, cursor="hand2")
    seek.pack(fill="x", padx=px(12))
    bar = tk.Frame(pbox, bg="black")
    bar.pack(fill="x", padx=px(8), pady=(0, px(6)))
    # left (volume + time) | centre (transport) | right (chips); equal side columns keep the centre centred
    bar.columnconfigure(0, weight=1, uniform="side")
    bar.columnconfigure(2, weight=1, uniform="side")
    bar_l = tk.Frame(bar, bg="black")
    bar_l.grid(row=0, column=0, sticky="w")
    bar_c = tk.Frame(bar, bg="black")
    bar_c.grid(row=0, column=1)
    bar_r = tk.Frame(bar, bg="black")
    bar_r.grid(row=0, column=2, sticky="e")
    CB = dict(bg="black", size=44, hover="#2b2b2b")
    icon_button(bar_c, "frame_back", lambda: cmd("frame_back_step"), tip="Previous frame (,)", **CB).pack(side="left")
    icon_button(bar_c, "back", lambda: rel_seek(-10), tip="Back 10 s   (Left: 5 s, or 1 frame when paused)", **CB).pack(side="left")
    play_btn = icon_button(bar_c, "play", lambda: toggle(), tip="Play / Pause (Space)", **CB)
    play_btn.pack(side="left")
    icon_button(bar_c, "fwd", lambda: rel_seek(10), tip="Forward 10 s   (Right: 5 s, or 1 frame when paused)", **CB).pack(side="left")
    icon_button(bar_c, "frame_fwd", lambda: cmd("frame_step"), tip="Next frame (.)", **CB).pack(side="left")
    frames_btn = icon_button(bar_c, "film", lambda: toggle_frames(), tip="Frame-by-frame mode (E)", **CB)
    frames_btn.pack(side="left")
    shot_btn = icon_button(bar_c, "camera", lambda: take_screenshot(), tip="Screenshot of the current frame (S)", **CB)
    shot_btn.pack(side="left")
    zoom_btn = icon_button(bar_c, "zoom", lambda: zoom_edit(), tip="ClearZoom: set the zoom rectangle on this frame (Z)",
                           **CB)
    zoom_btn.pack(side="left")
    mix_btn = icon_button(bar_c, "sliders", lambda: toggle_mixer(),
                          tip="Channel Mixer: split sound sources / speakers into channels (C)", **CB)
    mix_btn.pack(side="left")
    vol_btn = icon_button(bar_l, "volume", lambda: toggle_mute(), tip="Mute (M)", **CB)
    vol_btn.pack(side="left")
    vol = tk.Canvas(bar_l, width=px(90), height=px(44), bg="black", highlightthickness=0, cursor="hand2")
    vol.pack(side="left")
    time_var = tk.StringVar(value="0:00 / 0:00")
    tk.Label(bar_l, textvariable=time_var, bg="black", fg=TXT, font=F(10)).pack(side="left", padx=px(12))
    fs_btn = icon_button(bar_r, "fullscreen", lambda: toggle_fullscreen(), tip="Full screen (F)", **CB)
    fs_btn.pack(side="right")
    qual_var = tk.StringVar(value=st.get("quality", "1080"))
    speed_var = tk.StringVar(value="1.0")
    qual_chip = pill_button(bar_r, qual_label(qual_var.get()), lambda e: pop_menu(e, "quality"), bg="#1f1f1f",
                            hover="#333333", parent_bg="black", height=30, tip="Quality", font_size=9)
    qual_chip.pack(side="right", padx=px(4))
    src_var = tk.StringVar(value=st.get("source") if st.get("source") in SOURCES else DEFAULT_SOURCE)
    src_chip = pill_button(bar_r, src_var.get(), lambda e: pop_menu(e, "source"), bg="#1f1f1f", hover="#333333",
                           parent_bg="black", height=30, font_size=9,
                           tip="Stream source: the tool that fetches the video (yt-dlp by default)")
    src_chip.pack(side="right", padx=px(4))
    speed_chip =pill_button(bar_r, "1x", lambda e: pop_menu(e, "speed"), bg="#1f1f1f", hover="#333333",
                             parent_bg="black", height=30, tip="Playback speed", font_size=9)
    speed_chip.pack(side="right", padx=px(4))
    cache_chip = pill_button(bar_r, "Cache", lambda e: toggle_cache(), bg="#1f1f1f", hover="#333333",
                             parent_bg="black", height=30, font_size=9,
                             tip="Cache ahead: keep streaming the video ahead of playback (click to toggle)")
    cache_chip.pack(side="right", padx=px(4))
    rtx_chip = pill_button(bar_r, "RTX", lambda e: toggle_rtx(), bg="#1f1f1f", hover="#333333",
                           parent_bg="black", height=30, font_size=9,
                           tip="RTX upscale: NVIDIA RTX Video Super Resolution while playing (click to toggle)")
    rtx_chip.pack(side="right", padx=px(4))
    loop_btn = icon_button(bar_r, "loop", lambda: loop_toggle(), tip="Loop selected clip (L)", **CB)
    loop_btn.pack(side="right")

    # ---------------- title + channel
    meta = tk.Frame(col, bg=BG)
    meta.pack(fill="x", pady=(px(12), 0))
    title_var = tk.StringVar(value="")
    title_lbl = tk.Label(meta, textvariable=title_var, bg=BG, fg=TXT, font=F(15, True), anchor="w",
                         justify="left", wraplength=px(900))
    title_var.trace_add("write", lambda *_: title_lbl.configure(font=F(15, True, title_var.get())))
    title_lbl.pack(fill="x")
    sub_var = tk.StringVar(value="")
    sub_lbl = tk.Label(meta, textvariable=sub_var, bg=BG, fg=SUB, font=F(10), anchor="w")
    sub_lbl.pack(fill="x", pady=(px(2), 0))
    sub_var.trace_add("write", lambda *_: sub_lbl.configure(font=F(10, False, sub_var.get())))
    meta.bind("<Configure>", lambda e: title_lbl.configure(wraplength=max(300, e.width - 10)))

    # ---------------- clips card
    card = tk.Frame(col, bg=SURF)
    card.pack(fill="x", pady=(px(12), 0))
    ch = tk.Frame(card, bg=SURF)
    ch.pack(fill="x", padx=px(14), pady=(px(10), px(6)))
    icon_label(ch, "scissors", px(20), TXT, SURF).pack(side="left")
    tk.Label(ch, text="Clips", bg=SURF, fg=TXT, font=F(11, True)).pack(side="left", padx=(px(6), px(16)))
    PB = dict(parent_bg=SURF, height=32, font_size=9)
    pill_button(ch, "Clear all", lambda e: clear_clips(), bg=SURF, hover=SURF2, fg=SUB, bold=False,
                **PB).pack(side="right", padx=px(6))
    pill_button(ch, "Mark IN", lambda e: mark_in(), icon="mark_in", tip="Mark clip start (I)", **PB).pack(side="left", padx=px(3))
    pill_button(ch, "Mark OUT", lambda e: mark_out(), icon="mark_out", tip="Mark clip end (O)", **PB).pack(side="left", padx=px(3))
    in_var = tk.StringVar(value="")
    tk.Label(ch, textvariable=in_var, bg=SURF, fg=AMBER, font=F(10, True)).pack(side="left", padx=px(10))
    clip_rows = tk.Frame(card, bg=SURF)
    clip_rows.pack(fill="x", padx=px(14), pady=(0, px(6)))

    # ---------------- channel mixer (collapsible multi-source & multi-speaker live mixer)
    ysaved = yc.load_settings() if yc else {}
    ex_st = st.get("extract") or {}
    ex = {"mode": ex_st.get("mode") or ("voice" if ysaved.get("voice_only") else ysaved.get("mode", "audio")),
          "fmt": ex_st.get("fmt") or ysaved.get("format", "mp3"),
          "bitrate": ex_st.get("bitrate") or ysaved.get("bitrate", "192"),
          "res": ex_st.get("res") or str(ysaved.get("resolution", "best")),
          "quality": ex_st.get("quality") or ysaved.get("quality") or "best",
          "denoise": bool(ex_st.get("denoise", ysaved.get("denoise", False))),
          "pad": str(ex_st.get("pad", ysaved.get("pad", "0.3"))),
          "out_dir": ex_st.get("out_dir") or ysaved.get("out_dir") or (yc.DEFAULT_OUT if yc else HERE)}
    filt = {"ok": bool(yc and yc.bgm_filter_available()), "proc": None}
    ch_ok = [bool(yc and yc.channels_available())]
    ex["whole"] = False                               # True = save the whole video even when clips exist
    ex["merge"] = bool(ex_st.get("merge", True))      # several clips: True = one joined file, False = one file each
    ex["zoom"] = bool(ex_st.get("zoom", True))        # ClearZoom on: preview + export follow the key frames
    ex["enhance"] = bool(ex_st.get("enhance", False))  # AI-restore every frame of a Video export (slow)
    ex["zoom_model"] = ex_st.get("zoom_model") or "video"
    ex["slow_speed"] = float(ex_st.get("slow_speed", 0.25))  # Slow-Mo export speed (0.5, 0.25, 0.2, 0.1)
    ex["deblur"] = bool(ex_st.get("deblur", True))           # AI motion deblur (NAFNet) in Slow-Mo mode
    ex["vid_deblur"] = bool(ex_st.get("vid_deblur", False))  # Optional AI motion deblur in 1x Video mode
    ex["deblur_model"] = ex_st.get("deblur_model") or "reds"
    ex["rife"] = bool(ex_st.get("rife", True))               # AI smooth slow-mo interpolation (RIFE v4.26)
    ex["slow_mute"] = bool(ex_st.get("slow_mute", False))    # Mute slow-motion audio track
    ex["bgm_on"] = bool(ex_st.get("bgm_on", False))          # Mix AI-generated BGM into Video / Slow-Mo exports
    ex["bgm_preset"] = ex_st.get("bgm_preset") or "stadium"  # Default: Soccer: Stadium Anthem
    ex["bgm_model"] = ex_st.get("bgm_model") or "small"      # small | medium
    ex["bgm_prompt"] = str(ex_st.get("bgm_prompt") or "")
    ex["bgm_vol"] = int(ex_st.get("bgm_vol", 55))            # 0..150 % AI BGM music level
    ex["bgm_orig_vol"] = int(ex_st.get("bgm_orig_vol", 80))  # 0..150 % original clip audio level
    ex["ch_preset"] = ex_st.get("ch_preset") or "persons"
    if ex_st.get("ch_rev", 0) < 3 and ex["ch_preset"] in ("sources", "vocals2"):
        ex["ch_preset"] = "persons"                   # default to AI per-person + sounds separation
    ex["ch_rev"] = 3
    ex["ch_speakers"] = ex_st.get("ch_speakers", None)  # None = Auto, else int 2..6
    ex["ch_trimmed"] = bool(ex_st.get("ch_trimmed", False))
    ex["ch_multitrack"] = bool(ex_st.get("ch_multitrack", False))
    if ex_st.get("zoom_rev", 0) < 3 and ex["zoom_model"] in ("fast", "clear"):
        ex["zoom_model"] = "video"                    # earlier defaults: move to the sharper video model
    ex["zoom_rev"] = 3
    if ex["mode"] == "voice" and not filt["ok"]:
        ex["mode"] = "audio"
    if ex["mode"] == "channels" and not ch_ok[0]:
        ex["mode"] = "audio"

    CH = dict(parent_bg=SURF, height=30, font_size=9, bold=False)
    mix_panel = tk.Frame(card, bg=SURF)
    tk.Frame(mix_panel, bg=LINE, height=1).pack(fill="x", padx=px(14))
    mxh = tk.Frame(mix_panel, bg=SURF)
    mxh.pack(fill="x", padx=px(14), pady=(px(10), px(4)))
    icon_label(mxh, "sliders", px(18), "#38bdf8", SURF).pack(side="left")
    tk.Label(mxh, text="Channel Mixer", bg=SURF, fg=TXT, font=F(11, True)).pack(side="left", padx=(px(6), px(12)))
    mix_preset_chip = pill_button(mxh, "", lambda e: mix_preset_menu(e),
                                  tip="Choose how voices or sound sources are separated into channels", **CH)
    mix_preset_chip.pack(side="left", padx=px(2))
    mix_spk_chip = pill_button(mxh, "", lambda e: mix_speakers_menu(e),
                               tip="Number of people to split into (Auto detects automatically)", **CH)
    mix_scope_chip = pill_button(mxh, "Whole video", lambda e: toggle_mix_scope(),
                                 tip="Switch between splitting the selected clip or the whole video", **CH)
    mix_scope_chip.pack(side="left", padx=px(4))
    mix_split_chip = pill_button(mxh, "Split", lambda e: start_or_cancel_mix_split(), bg=RED, hover="#cc0029",
                                 fg="white", parent_bg=SURF, height=30, font_size=9,
                                 tip="Separate voices / sound sources into live mixable channels")
    mix_split_chip.pack(side="left", padx=(px(8), px(4)))
    mix_lock_chip = pill_button(mxh, "Lock voice", lambda e: start_mix_voice_lock(),
                                tip="Mark 2–5 s of one person speaking with I / O, then click to extract ONLY that person across the whole video",
                                **CH)
    mix_lock_chip.pack(side="left", padx=px(2))
    mix_bypass_chip = pill_button(mxh, "Original", lambda e: toggle_mix_bypass(),
                                  tip="A/B compare the original audio with your separated channel mix", **CH)
    mix_reset_chip = pill_button(mxh, "Reset", lambda e: reset_mix_levels(),
                                 tip="Reset all channel volumes to 100% and clear Solo / Mute", **CH)
    icon_button(mxh, "close", lambda: toggle_mixer(False), bg=SURF, size=28, hover=SURF2,
                fg=SUB, tip="Hide Channel Mixer (C)").pack(side="right")

    mxp = tk.Frame(mix_panel, bg=SURF)
    mxp.pack(fill="x", padx=px(14), pady=(0, px(4)))
    mix_prog = tk.Canvas(mxp, height=px(5), bg=SURF, highlightthickness=0)
    mix_prog.pack(side="left", fill="x", expand=True, padx=(0, px(10)))
    mix_status_var = tk.StringVar(value="Click Split for AI per-person + sound separation, or mark 2–5 s with I / O and click Lock voice.")
    tk.Label(mxp, textvariable=mix_status_var, bg=SURF, fg=SUB, font=F(9), anchor="e").pack(side="right")

    mix_rows = tk.Frame(mix_panel, bg=SURF)
    mix_rows.pack(fill="x", padx=px(14), pady=(px(2), px(4)))

    mix_exp_bar = tk.Frame(mix_panel, bg=SURF)
    mix_save_each_chip = pill_button(mix_exp_bar, "Save each channel", lambda e: mixer_export("separate"),
                                     icon="download", tip="Save every active channel (full synced timeline) as its own file", **CH)
    mix_save_each_chip.pack(side="left", padx=(0, px(4)))
    mix_save_trim_chip = pill_button(mix_exp_bar, "Save speech only", lambda e: mixer_export("trimmed"),
                                     icon="scissors", tip="Save ONLY what each person spoke (silences trimmed out)", **CH)
    mix_save_mix_chip = pill_button(mix_exp_bar, "Save custom mix", lambda e: mixer_export("mix"),
                                    tip="Export one audio file with your current Solo / Mute / Volume balance", **CH)
    mix_save_mix_chip.pack(side="left", padx=px(4))
    mix_save_vid_chip = pill_button(mix_exp_bar, "Export Video + Mix", lambda e: mixer_export("video"),
                                    tip="Export MP4 video with your current mixed Person / Background Sound audio", **CH)
    mix_save_vid_chip.pack(side="left", padx=px(4))
    mix_save_mka_chip = pill_button(mix_exp_bar, "Save multi-track", lambda e: mixer_export("multitrack"),
                                    tip="Pack all channels as selectable named tracks in one .mka file", **CH)
    mix_save_mka_chip.pack(side="left", padx=px(4))

    # ---------------- AI BGM Studio (collapsible MusicGen Stereo soccer / highlight BGM panel)
    bgm_panel = tk.Frame(card, bg=SURF)
    tk.Frame(bgm_panel, bg=LINE, height=1).pack(fill="x", padx=px(14))
    bm_top = tk.Frame(bgm_panel, bg=SURF)
    bm_top.pack(fill="x", padx=px(14), pady=(px(10), px(4)))
    icon_label(bm_top, "music", px(18), "#38bdf8", SURF).pack(side="left")
    tk.Label(bm_top, text="AI BGM", bg=SURF, fg=TXT, font=F(11, True)).pack(side="left", padx=(px(6), px(12)))
    bgm_preset_chip = pill_button(bm_top, "", lambda e: bgm_preset_menu(e),
                                  tip="Choose a soccer / sports highlight style preset or Custom prompt", **CH)
    bgm_preset_chip.pack(side="left", padx=(0, px(4)))
    bgm_model_chip = pill_button(bm_top, "", lambda e: bgm_model_menu(e),
                                 tip="Choose MusicGen Stereo Small (fast) or Medium (richer)", **CH)
    bgm_model_chip.pack(side="left", padx=px(4))
    bgm_gen_chip = pill_button(bm_top, "Generate", lambda e: start_or_cancel_bgm_gen(), bg=RED, hover="#cc0029",
                               fg="white", parent_bg=SURF, height=30, font_size=9,
                               tip="Generate a fresh stereo AI soccer BGM track matching your clip duration")
    bgm_gen_chip.pack(side="left", padx=(px(6), px(4)))
    bgm_play_chip = pill_button(bm_top, "Listen", lambda e: toggle_bgm_listen(), icon="play",
                                tip="Preview the generated AI BGM track", **CH)
    bgm_save_chip = pill_button(bm_top, "Save WAV", lambda e: save_bgm_wav(), icon="download",
                                tip="Save the generated AI BGM music track to your output folder", **CH)
    icon_button(bm_top, "close", lambda: toggle_bgm_panel(False), bg=SURF, size=28, hover=SURF2,
                fg=SUB, tip="Hide AI BGM Studio").pack(side="right")
    bgm_use_chip = pill_button(bm_top, "Include in export", lambda e: flip("bgm_on"),
                               tip="Toggle mixing this AI BGM into your Video / Slow-Mo export", **CH)
    bgm_use_chip.pack(side="right", padx=(0, px(8)))

    bm_mid = tk.Frame(bgm_panel, bg=SURF)
    bm_mid.pack(fill="x", padx=px(14), pady=(px(2), px(4)))
    tk.Label(bm_mid, text="Prompt", bg=SURF, fg=SUB, font=F(9)).pack(side="left", padx=(px(2), px(8)))
    bm_pbox = tk.Frame(bm_mid, bg="#2d2d2d", padx=1, pady=1)
    bm_pbox.pack(side="left", fill="x", expand=True, padx=(0, px(12)))
    bm_default_p = ""
    if bgmmusic_mod():
        bm_default_p = bgmmusic_mod().PRESETS.get(ex["bgm_preset"], ("", ""))[1]
    bgm_prompt_var = tk.StringVar(value=ex["bgm_prompt"] or bm_default_p)
    bgm_prompt_entry = tk.Entry(bm_pbox, textvariable=bgm_prompt_var, bg="#141414", fg=TXT, insertbackground=TXT,
                                relief="flat", font=F(9), highlightthickness=0, bd=0)
    bgm_prompt_entry.pack(fill="x", ipady=px(4), ipadx=px(8))

    def _make_bgm_slider(parent, label, key_name, fill_col, tip_text):
        tk.Label(parent, text=label, bg=SURF, fg=SUB, font=F(9)).pack(side="left", padx=(px(6), px(4)))
        sw, sh = px(92), px(22)
        cv = tk.Canvas(parent, width=sw, height=sh, bg=SURF, highlightthickness=0, bd=0, cursor="hand2")
        cv.pack(side="left")
        vl = tk.Label(parent, text=f"{ex[key_name]}%", bg=SURF, fg=TXT, font=F(9), width=4, anchor="w")
        vl.pack(side="left", padx=(px(4), px(2)))

        def draw_s():
            cv.delete("all")
            cy = sh / 2
            pad_x = px(6)
            frac = max(0.0, min(1.0, ex[key_name] / 150.0))
            kx = pad_x + frac * (sw - 2 * pad_x)
            cv.create_line(pad_x, cy, sw - pad_x, cy, fill="#3c3c3c", width=px(3), capstyle="round")
            if frac > 0.005:
                cv.create_line(pad_x, cy, kx, cy, fill=fill_col, width=px(3), capstyle="round")
            r_ = px(5)
            cv.create_oval(kx - r_, cy - r_, kx + r_, cy + r_, fill="#f1f1f1", outline="")
            vl.configure(text=f"{ex[key_name]}%")

        def scrub(e):
            pad_x = px(6)
            frac = max(0.0, min(1.0, (e.x - pad_x) / max(1, sw - 2 * pad_x)))
            ex[key_name] = int(round(frac * 150 / 5) * 5)
            draw_s()

        cv.bind("<Button-1>", scrub)
        cv.bind("<B1-Motion>", scrub)
        cv.bind("<ButtonRelease-1>", lambda _e: persist())
        Tooltip(cv, tip_text)
        draw_s()
        return draw_s

    _make_bgm_slider(bm_mid, "Music", "bgm_vol", "#38bdf8", "AI BGM volume (0–150%)")
    _make_bgm_slider(bm_mid, "Original", "bgm_orig_vol", CLIP, "Original clip audio volume (0% = BGM only)")

    bm_bot = tk.Frame(bgm_panel, bg=SURF)
    bm_bot.pack(fill="x", padx=px(14), pady=(0, px(6)))
    bgm_prog = tk.Canvas(bm_bot, height=px(5), bg=SURF, highlightthickness=0)
    bgm_prog.pack(side="left", fill="x", expand=True, padx=(0, px(10)))
    bgm_status_var = tk.StringVar(value="Pick a soccer style and click Generate (or hit Extract to auto-generate).")
    tk.Label(bm_bot, textvariable=bgm_status_var, bg=SURF, fg=SUB, font=F(9), anchor="e").pack(side="right")

    # ---------------- extract (the YtubeCatcher engine, built in)
    OPT_CH = dict(parent_bg=SURF, height=30, font_size=9, bold=False)

    def _vdiv(parent):
        return tk.Frame(parent, bg=LINE, width=1, height=px(18))

    ex_sep = tk.Frame(card, bg=LINE, height=1)
    ex_sep.pack(fill="x", padx=px(14))
    xr = tk.Frame(card, bg=SURF)
    xr.pack(fill="x", padx=px(14), pady=(px(10), px(5)))
    tk.Label(xr, text="Format", bg=SURF, fg=SUB, font=F(9), width=7, anchor="w").pack(side="left", padx=(px(2), px(6)))
    go_chip = pill_button(xr, "Extract", lambda e: extract(), icon="download", bg=RED, hover="#cc0029",
                          fg="white", parent_bg=SURF, height=32, font_size=10,
                          tip="Cut the clips (or the whole video) and save them")
    go_chip.pack(side="right")
    mode_bar = segmented_bar(
        xr,
        (("video", "Video", lambda e: set_mode("video"), "MP4 video"),
         ("slowmo", "Slow-Mo", lambda e: set_mode("slowmo"),
          "Slow-motion MP4 with AI motion deblur (NAFNet) & smooth frame interpolation (RIFE)"),
         ("audio", "Audio", lambda e: set_mode("audio"), "The sound track as-is"),
         ("voice", "Voice only", lambda e: set_mode("voice"),
          "Voice with the background music removed (BGM filter)"
          + ("" if filt["ok"] else " - click to install it, one time")),
         ("channels", "Channels", lambda e: set_mode("channels"),
          "Split voice by person or separate sound sources"
          + ("" if ch_ok[0] else " - needs PyTorch (click to install)"))),
        parent_bg=SURF, height=32, font_size=9,
    )
    mode_bar.pack(side="left")
    _vdiv(xr).pack(side="left", padx=px(10))
    xr_opts = tk.Frame(xr, bg=SURF)
    xr_opts.pack(side="left")
    slow_speed_chip = pill_button(xr_opts, "", lambda e: slow_speed_menu(e),
                                  tip="Slow-motion export speed (0.5x = 2x slower, 0.25x = 4x slower)", **OPT_CH)
    deblur_chip = pill_button(xr_opts, "Deblur", lambda e: flip("deblur"),
                              tip="AI Motion Deblur (NAFNet): removes shutter & action motion blur from each frame before slow motion",
                              **OPT_CH)
    rife_chip = pill_button(xr_opts, "Smooth AI", lambda e: flip("rife"),
                            tip="AI Frame Interpolation (RIFE v4.26): generates smooth intermediate frames for fluid slow motion",
                            **OPT_CH)
    res_chip = pill_button(xr_opts, "", lambda e: res_menu(e), tip="Max video resolution", **OPT_CH)
    zoom_chip = pill_button(xr_opts, "ClearZoom", lambda e: flip_zoom(),
                            tip="ClearZoom: zoom into the key-framed rectangle and upscale it with Real-ESRGAN "
                                "(set rectangles with Z)", **OPT_CH)
    bgm_chip = pill_button(xr_opts, "AI BGM", lambda e: toggle_bgm_panel(), icon="music",
                           tip="Generate & mix AI soccer / highlight BGM music (MusicGen Stereo)", **OPT_CH)
    ch_preset_chip = pill_button(xr_opts, "", lambda e: mix_preset_menu(e),
                                 tip="Choose how voices or sound sources are separated", **OPT_CH)
    ch_spk_chip = pill_button(xr_opts, "", lambda e: mix_speakers_menu(e),
                              tip="Number of people to split into (Auto detects automatically)", **OPT_CH)
    opt_chip = pill_button(xr_opts, "", lambda e: extract_menu(e), tip="Format & export options", **OPT_CH)
    ch_mixer_chip = pill_button(xr_opts, "Mixer", lambda e: toggle_mixer(), icon="sliders",
                                tip="Open the live Channel Mixer to Solo / Mute / jump / rename people (C)", **OPT_CH)
    mix_badge_chip = pill_button(xr_opts, "Mixed audio", lambda e: on_mix_badge(), icon="sliders",
                                 tip="Export will include your custom Person / Background Sound mix", **OPT_CH)
    xr2 = tk.Frame(card, bg=SURF)
    xr2.pack(fill="x", padx=px(14), pady=(px(3), px(8)))
    tk.Label(xr2, text="Export", bg=SURF, fg=SUB, font=F(9), width=7, anchor="w").pack(side="left", padx=(px(2), px(6)))
    scope_bar = segmented_bar(
        xr2,
        (("whole", "Whole video", lambda e: set_scope(True), "Save the entire video"),
         ("clips", "Clips", lambda e: set_scope(False), "Save only the marked clips (mark with I / O)")),
        parent_bg=SURF, height=32, font_size=9,
    )
    scope_bar.pack(side="left")
    merge_bar = segmented_bar(
        xr2,
        (("merge", "Merge", lambda e: set_merge(True), "Join all clips, in order, into one file"),
         ("split", "Separate", lambda e: set_merge(False), "Save every clip as its own file")),
        parent_bg=SURF, height=32, font_size=9,
    )
    xr2_div = _vdiv(xr2)
    xr2_div.pack(side="left", padx=px(10))
    folder_chip = pill_button(xr2, "", lambda e: pick_folder(), icon="folder", tip="Save folder (click to change)",
                              **OPT_CH)
    folder_chip.pack(side="left")
    prog = tk.Canvas(xr2, height=px(6), bg=SURF, highlightthickness=0)
    prog.pack(side="left", fill="x", expand=True, padx=px(12))
    prog_var = tk.StringVar(value="")
    prog_lbl = tk.Label(xr2, textvariable=prog_var, bg=SURF, fg=SUB, font=F(9), width=34, anchor="e")
    prog_lbl.pack(side="right")
    outs = tk.Frame(card, bg=SURF)
    outs.pack(fill="x", padx=px(14), pady=(0, px(10)))

    status_var = tk.StringVar(value="")
    status_lbl = tk.Label(col, textvariable=status_var, bg=BG, fg=SUB, font=F(9), anchor="w", justify="left",
                          wraplength=px(900))
    status_lbl.pack(fill="x", pady=(px(8), 0))

    # ---------------- home: a youtube.com-style grid of recommended videos (in place of the player)
    home = tk.Frame(col, bg=BG)
    hh = tk.Frame(home, bg=BG)
    hh.pack(fill="x", pady=(px(2), px(12)))
    tk.Label(hh, text="Home", bg=BG, fg=TXT, font=F(16, True)).pack(side="left")
    home_sub = tk.StringVar(value="")
    home_sub_lbl = tk.Label(hh, textvariable=home_sub, bg=BG, fg=SUB, font=F(9), anchor="w")
    home_sub_lbl.pack(side="left", fill="x", expand=True, padx=(px(16), px(8)))
    home_sub.trace_add("write", lambda *_: home_sub_lbl.configure(font=F(9, False, home_sub.get())))
    back_chip = pill_button(hh, "Back to video", lambda e: hide_home(), icon="play", parent_bg=BG, height=32,
                            font_size=9, tip="Return to the video you were watching")
    pill_button(hh, "Refresh", lambda e: load_home(force=True), icon="refresh", parent_bg=BG, height=32,
                font_size=9, bold=False, tip="Get new recommendations").pack(side="right", padx=(px(8), 0))
    hc = tk.Canvas(home, bg=BG, highlightthickness=0)
    hc.pack(fill="both", expand=True)
    hin = tk.Frame(hc, bg=BG)
    hin_win = hc.create_window(0, 0, window=hin, anchor="nw")
    hin.bind("<Configure>", lambda e: hc.configure(scrollregion=hc.bbox("all")))

    # ---------------- results sidebar
    side_head = tk.Frame(side, bg=BG)
    side_head.pack(fill="x")
    res_title = tk.StringVar(value="Search results")       # label of the Results tab
    tabs = {}
    for key_, var_or_text in (("results", res_title), ("upnext", "Up next"), ("recent", "Recent")):
        tf = tk.Frame(side_head, bg=BG, cursor="hand2")
        tf.pack(side="left", padx=(0, px(16)))
        kw_ = {"textvariable": var_or_text} if isinstance(var_or_text, tk.StringVar) else {"text": var_or_text}
        tl = tk.Label(tf, bg=BG, fg=TXT, font=F(12, True), anchor="w", cursor="hand2", **kw_)
        tl.pack(anchor="w")
        bar_ = tk.Frame(tf, bg=BG, height=px(3))
        bar_.pack(fill="x", pady=(px(4), 0))
        for w_ in (tf, tl):
            w_.bind("<Button-1>", lambda e, k=key_: show_tab(k))
        tabs[key_] = (tl, bar_)
    clear_recent_lbl = tk.Label(side_head, text="Clear", bg=BG, fg=SUB, font=F(9), cursor="hand2")
    clear_recent_lbl.bind("<Button-1>", lambda e: clear_recent())
    Tooltip(clear_recent_lbl, "Forget the recently played list")
    tk.Frame(side, bg=LINE, height=1).pack(fill="x")
    search_status = tk.StringVar(value="Search above, or paste a YouTube link.")
    tk.Label(side, textvariable=search_status, bg=BG, fg=SUB, font=F(9), anchor="w", justify="left",
             wraplength=px(390)).pack(fill="x", pady=(px(6), px(8)))
    hist_box = tk.Frame(side, bg=BG)                  # recent searches (Results tab)
    hist_box.pack(fill="x")
    lst = tk.Canvas(side, bg=BG, highlightthickness=0)
    lst.pack(fill="both", expand=True)
    inner = tk.Frame(lst, bg=BG)
    lst_win = lst.create_window(0, 0, window=inner, anchor="nw")
    inner.bind("<Configure>", lambda e: lst.configure(scrollregion=lst.bbox("all")))
    lst.bind("<Configure>", lambda e: lst.itemconfigure(lst_win, width=e.width))

    def wheel(e):
        if e.widget.winfo_toplevel() is not root:
            return
        for cv_ in (lst, hc):
            if str(e.widget) == str(cv_) or str(e.widget).startswith(str(cv_) + "."):
                cv_.yview_scroll(int(-e.delta / 120) if e.delta else (-3 if e.num == 4 else 3), "units")
    root.bind_all("<MouseWheel>", wheel, add="+")
    root.bind_all("<Button-4>", wheel, add="+")
    root.bind_all("<Button-5>", wheel, add="+")

    # =========================================================== state + mpv
    state = {"url": "", "title": "", "in": None, "dur": None, "pos": None, "drag": None,
             "loop": None, "fs": False, "sel": None, "edit": None, "vol_drag": False, "stream": None}
    clips_by_url: dict[str, list] = {}
    for k_, v_ in (st.get("clips") or {}).items():          # older files keyed by raw URL: merge per video
        lst_ = clips_by_url.setdefault(video_key(k_), [])
        for item in v_:
            clip = (*item, 100) if len(item) == 2 else tuple(item)
            if clip not in lst_:
                lst_.append(clip)
    zooms_by_url: dict[str, list] = {k_: [list(x) for x in v_] for k_, v_ in (st.get("zooms") or {}).items()}
    vol_val = [float(st.get("volume", 80))]
    results: list[dict] = []
    thumbs: dict[int, object] = {}
    search_gen = [0]
    load_gen = [0]
    signin_retry_gen = [None]
    mpvmod, mpv_err = import_mpv()
    player = None
    cache_on = [bool(st.get("cache_ahead", True))]
    rtx_on = [bool(st.get("rtx_upscale", False))]
    proxy: list[StreamProxy | None] = [None]
    buffered: list[tuple[float, float]] = []      # seekable (already downloaded) ranges, for the seek bar

    pending_in: dict[str, float | None] = {}      # an IN mark without its OUT yet, per video

    def clips() -> list:
        """Clips of the video that is loaded now (each video keeps its own list)."""
        return clips_by_url.setdefault(video_key(state["url"]), [])

    def zoom_keys() -> list:
        """ClearZoom key frames [t, x, y, w] (fractions of the frame) of the video that is loaded now."""
        return zooms_by_url.setdefault(video_key(state["url"]), [])

    def show_msg(text: str):
        msg_lbl.configure(text=text)
        if text:
            msg_lbl.place(relx=0.5, rely=0.5, anchor="center")
        else:
            msg_lbl.place_forget()

    def update_account():
        if signin_watch["on"]:
            return
        ck = cookie_settings()
        if ck["cookies_file"]:
            t = "Signed in"
        elif ck["cookies_browser"] and not (yc and yc.COOKIE_NOTE["text"]):
            t = f"{ck['cookies_browser'].split(':')[0].title()} cookies"
        else:
            t = "Sign in"
        if acct_chip.text != t:
            acct_chip.text = t
            acct_chip.redraw()

    def set_account(mode, browser=None, file=None):
        st["account"] = {"cookies_mode": mode, "cookies_browser": browser, "cookies_file": file}
        persist()
        update_account()
        if mode != "none" and signin_retry_gen[0] == load_gen[0]:
            play(state["url"], meta_info=state.get("meta"))

    def account_menu(e):
        m = tk.Menu(root, **menu_kw)
        if yc:
            m.add_command(label="Sign in with a browser window (Chrome/Edge)", command=acct_open)
            m.add_command(label="Save sign-in now (if it wasn't picked up)", command=acct_save)
            m.add_separator()
        m.add_command(label="Use Firefox's cookies (logged in to YouTube there)",
                      command=lambda: set_account("browser", browser="firefox"))
        m.add_command(label="Use a cookies.txt file...", command=acct_file)
        m.add_command(label="Test sign-in", command=acct_test)
        m.add_separator()
        m.add_command(label="Sign out (no cookies)", command=lambda: set_account("none"))
        m.tk_popup(e.widget.winfo_rootx(), e.widget.winfo_rooty() + e.widget.winfo_height())

    def acct_bg(fn, ok_cb=None):
        def work():
            try:
                msg, ok = fn(), True
            except Exception as ex:  # noqa: BLE001
                msg, ok = str(ex).replace("ERROR: ", ""), False
            q.put(("call", lambda: (status_var.set(("" if ok else "Sign-in: ") + msg[-300:]),
                                    ok and ok_cb and ok_cb())))
        threading.Thread(target=work, daemon=True).start()

    signin_watch = {"on": False}

    def acct_open():
        status_var.set("Opening the sign-in window...")
        acct_bg(yc.open_signin_window, start_signin_watch)

    def start_signin_watch():
        """Poll the sign-in window; the moment YouTube's login cookies show up, save them and switch over."""
        if signin_watch["on"]:
            return
        signin_watch["on"] = True
        acct_chip.text = "Waiting for sign-in..."
        acct_chip.redraw()
        status_var.set("Sign in to YouTube in the window that opened - the app picks it up automatically.")

        def work():
            t_end = time.time() + 15 * 60
            msg, ok = "sign-in window timed out - open it again from the Sign in menu", False
            while time.time() < t_end and signin_watch["on"]:
                try:
                    msg, ok = yc.save_signin_cookies(), True
                    break
                except Exception as ex:  # noqa: BLE001
                    msg = str(ex)
                    if "closed" in msg or "open the sign-in window first" in msg:
                        break
                time.sleep(2.5)
            q.put(("call", lambda: signin_done(ok, msg)))
        threading.Thread(target=work, daemon=True).start()

    def signin_done(ok, msg):
        signin_watch["on"] = False
        if ok:
            set_account("file", file=yc.SIGNIN_COOKIES_FILE)
            status_var.set("Signed in - " + msg + ". Checking with YouTube...")
            acct_test()
        else:
            status_var.set("Sign-in: " + msg[-300:])
            update_account()

    def acct_save():
        signin_watch["on"] = False
        acct_bg(yc.save_signin_cookies,
                lambda: (set_account("file", file=yc.SIGNIN_COOKIES_FILE), acct_test()))

    def acct_file():
        from tkinter import filedialog
        p = filedialog.askopenfilename(title="Pick cookies.txt", filetypes=[("cookies.txt", "*.txt"), ("All", "*.*")])
        if p:
            set_account("file", file=p)

    def acct_test():
        if not yc:
            return
        status_var.set("Checking the sign-in...")
        ck = cookie_settings()

        def work():
            try:
                msg, ok = yc.youtube_check_login(**ck), True
            except Exception as ex:  # noqa: BLE001
                msg, ok = str(ex).replace("ERROR: ", ""), False

            def show():
                status_var.set(("YouTube: " + msg) if ok else ("Sign-in check failed: " + msg[-300:]))
                if ok:
                    acct_chip.text = "Signed in"
                    acct_chip.redraw()
            q.put(("call", show))
        threading.Thread(target=work, daemon=True).start()

    def make_player():
        nonlocal player
        root.update_idletasks()
        player = mpvmod.MPV(wid=str(video.winfo_id()), ytdl=False, osc=False, keep_open="yes",
                            input_default_bindings=False, input_vo_keyboard=False, cursor_autohide=1000,
                            hwdec="auto-safe", volume=vol_val[0], log_handler=mpv_log, loglevel="warn")
        try:        # default scaletempo2 mutes audio below 0.25x: widen it to the full speed range
            player["af"] = f"scaletempo2=min-speed={SPEED_MIN:g}:max-speed={SPEED_MAX:g}"
        except Exception:
            pass
        try:        # zoomed-in preview: a sharp upscaler instead of the soft default
            player["scale"] = "ewa_lanczossharp"
        except Exception:
            pass
        player.register_event_callback(mpv_event)
        player.observe_property("time-pos", lambda _n, t: zoom_view(t))     # ClearZoom preview, every frame
        try:                                    # big read-ahead goes to a temp file (deleted by mpv on close)
            os.makedirs(CACHE_DIR, exist_ok=True)
            for opt in ("demuxer-cache-dir", "cache-dir"):          # renamed in newer mpv
                try:
                    player[opt] = CACHE_DIR
                    break
                except Exception:
                    pass
            player["cache-on-disk"] = "yes"
        except Exception:
            pass
        apply_cache()
        if rtx_on[0]:
            apply_rtx()

    def apply_cache():
        """Push the current cache profile to mpv; the demuxer picks the new limits up while playing."""
        for k_, v_ in CACHE_PROFILES[cache_on[0]].items():
            setp(k_, v_)
        cache_chip.colors = ("#263850", "#30486a", "#cfe3ff") if cache_on[0] else ("#1f1f1f", "#333333", SUB)
        update_cache_chip(None, force=True)

    def update_cache_chip(ahead, force=False):
        if not cache_on[0]:
            txt = "Cache off"
        elif ahead is None:
            txt = "Cache ahead"
        elif state["dur"] and (state["pos"] or 0) + ahead >= state["dur"] - 0.5:
            txt = "Cached all"
        else:
            txt = "Cached +" + fmt_time(int(ahead))
        if txt != cache_chip.text or force:
            cache_chip.text = txt
            cache_chip.redraw()

    def apply_rtx():
        """RTX Video Super Resolution: mpv's d3d11vpp filter in NVIDIA mode upscales 2x on the GPU; it needs
        the frames to stay on the GPU (d3d11va decoding)."""
        h = getp("height") or 0
        on = rtx_on[0] and h <= 1440                 # 4K sources are already sharper than the screen
        if player:
            try:
                player["hwdec"] = "d3d11va" if on else "auto-safe"
                player["vf"] = "d3d11vpp=scale=2:scaling-mode=nvidia" if on else ""
            except Exception as ex_:  # noqa: BLE001
                status_var.set("RTX upscale is not available here: " + str(ex_))
        rtx_chip.colors = ("#263850", "#30486a", "#cfe3ff") if rtx_on[0] else ("#1f1f1f", "#333333", SUB)
        rtx_chip.redraw()

    def toggle_rtx():
        rtx_on[0] = not rtx_on[0]
        apply_rtx()
        status_var.set("RTX upscale ON: NVIDIA RTX Video Super Resolution sharpens playback (videos up to 1440p)"
                       if rtx_on[0] else "RTX upscale OFF")
        persist()

    def toggle_cache():
        cache_on[0] = not cache_on[0]
        apply_cache()
        status_var.set("Cache ahead ON: the video keeps downloading ahead of playback" if cache_on[0]
                       else "Cache ahead OFF: only a short window is buffered")
        persist()

    def cache_ranges():
        """-> (seconds buffered ahead of the play head or None, [(start, end), ...] seekable ranges)."""
        cs = getp("demuxer_cache_state")
        if not isinstance(cs, dict):
            return None, []
        rng = []
        for r_ in cs.get("seekable-ranges") or []:
            try:
                rng.append((float(r_["start"]), float(r_["end"])))
            except Exception:
                pass
        ahead = cs.get("cache-duration")
        return (float(ahead) if isinstance(ahead, (int, float)) else None), rng

    def mpv_log(level, component, text):
        if level in ("error", "fatal"):
            q.put(("status", f"[{component}] {text.strip()}"))

    def mpv_event(ev):
        try:
            d = ev.as_dict() if hasattr(ev, "as_dict") else {}
        except Exception:
            d = {}
        name = d.get("event")
        name = name.decode() if isinstance(name, bytes) else name
        reason = d.get("reason")
        reason = reason.decode() if isinstance(reason, bytes) else reason
        if name == "end-file" and reason in ("error", 4):
            err = d.get("file_error") or d.get("error")
            err = err.decode() if isinstance(err, bytes) else ("" if isinstance(err, int) else str(err or ""))
            q.put(("error", err or "the stream could not be opened"))
        elif name == "file-loaded":
            q.put(("loaded", None))

    def getp(name):
        if not player:
            return None
        try:
            return getattr(player, name)
        except Exception:
            return None

    def setp(name, val):
        if player:
            try:
                setattr(player, name, val)
            except Exception:
                pass

    def cmd(name, *a):
        if player:
            try:
                getattr(player, name)(*a)
            except Exception as ex:  # noqa: BLE001
                status_var.set(str(ex))

    # =========================================================== playback
    def play(url: str, start: float | None = None, meta_info: dict | None = None):
        url = (url or "").strip().strip('"')
        if not url:
            return
        if not player:
            messagebox.showerror(APP_NAME, mpv_err or "player not ready")
            return
        if "://" not in url and len(url) == 11 and not os.path.exists(url):
            url = "https://www.youtube.com/watch?v=" + url
        if state["url"]:                              # park the old video's open IN mark with that video
            pending_in[video_key(state["url"])] = state["in"]
        zoom_edit(False)
        zoom_view(None, force=True)
        reset_mixer(cleanup=True)
        state.update({"url": url, "title": "", "in": pending_in.get(video_key(url)), "dur": None, "pos": None,
                      "loop": None, "sel": None, "edit": None, "ready": False, "meta": meta_info or {}, "dur_saved": False,
                      "stream": None})
        buffered.clear()
        try:
            player.pause = True             # old video frozen; I/O are refused until the new one has loaded
            player["ab-loop-a"] = "no"
            player["ab-loop-b"] = "no"
        except Exception:
            pass
        title_var.set("Loading...")
        in_var.set("IN " + fmt_time(state["in"]) if state["in"] is not None else "")
        if meta_info:
            sub_var.set("  •  ".join(x for x in (meta_info.get("channel"),
                                                 fmt_views(meta_info.get("views")) or meta_info.get("info")) if x))
        else:
            sub_var.set("")
        refresh_clips()
        load_gen[0] += 1
        signin_retry_gen[0] = None
        gen = load_gen[0]
        if state.get("home"):
            hide_home()
        highlight_result()
        load_upnext(url)
        if not url.lower().startswith(("http://", "https://")):          # local file
            load_stream(gen, url, {"video": url, "audio": None, "headers": {}, "title": os.path.basename(url),
                                   "desc": "local file"}, start)
            return
        show_msg("Loading...")
        ck, qv, src = cookie_settings(), qual_var.get(), src_var.get()

        def work():
            try:
                r_ = resolve_stream(url, qv, ck, src, lambda m: q.put(("status", m)))
                q.put(("resolved", (gen, url, r_, start)))
            except Exception as ex:  # noqa: BLE001
                msg = str(ex).replace("ERROR: ", "")
                if yc:
                    msg = yc.explain_cookie_error(msg)
                needs_signin = (src == "yt-dlp" and video_key(url).startswith("yt:")
                                and any(term in msg.lower() for term in ("please sign in", "sign in to", "login required")))
                if needs_signin:
                    msg = ("YouTube requires sign-in for this video.\n"
                           "Use the account menu at the top right to sign in. The video will retry automatically.")
                q.put(("resolve_err", (gen, msg[:500], needs_signin)))
        threading.Thread(target=work, daemon=True).start()

    def load_stream(gen, url, r, start):
        if gen != load_gen[0] or url != state["url"]:
            return
        try:
            player["ab-loop-a"] = "no"
            player["ab-loop-b"] = "no"
            player["start"] = f"{start:.2f}" if start else "none"
            if cache_on[0] and url.lower().startswith(("http://", "https://")):
                r = dict(r)                     # fetch through the fast chunked proxy (see StreamProxy)
                try:
                    if proxy[0] is None:
                        proxy[0] = StreamProxy()
                    hdrs = r.get("headers") or {}
                    r["video"] = proxy[0].wrap(r["video"], hdrs)
                    if r.get("audio"):
                        r["audio"] = proxy[0].wrap(r["audio"], hdrs)
                except Exception as ex_:  # noqa: BLE001
                    status_var.set(f"cache proxy unavailable ({ex_}) - streaming directly")
            player.audio_files = [r["audio"]] if r.get("audio") else []
            player.http_header_fields = [f"{k}: {v}" for k, v in (r.get("headers") or {}).items()
                                         if k.lower() in ("user-agent", "referer", "origin", "accept-language")]
            player.force_media_title = r.get("title") or ""
            state["stream"] = dict(r)
            player.play(r["video"])
            player.pause = False
            state["title"] = r.get("title") or ""
            title_var.set(state["title"])
            root.title(f"{state['title']} - {APP_NAME}")
            add_recent(url, state["title"])
            note = yc.COOKIE_NOTE["text"] if yc else ""
            status_var.set((r.get("desc") or "")
                           + ("   |   signed out: browser cookies unreadable - use Sign in > Open sign-in window"
                              if note else ""))
        except Exception as ex:  # noqa: BLE001
            show_msg("Could not start playback:\n" + str(ex))

    def toggle():
        if player:
            setp("pause", not bool(getp("pause")))

    def toggle_mute():
        setp("mute", not bool(getp("mute")))

    def rel_seek(d: float):
        if player and getp("duration"):
            try:
                player.seek(d, reference="relative", precision="exact")
            except Exception:
                pass

    def abs_seek(t: float):
        if player and getp("duration"):
            try:
                player.seek(max(0.0, t), reference="absolute", precision="exact")
            except Exception:
                pass

    def toggle_fullscreen():
        if state.get("home") and not state["fs"]:
            return
        state["fs"] = not state["fs"]
        if state["fs"]:
            for w in (top, meta, card, status_lbl):
                w.pack_forget()
            side.grid_remove()
            body.columnconfigure(1, minsize=0)       # the hidden sidebar must not keep its column width
            body.grid_columnconfigure(0, weight=1)
            col.grid_configure(columnspan=2)
            body.pack_configure(padx=0, pady=0)
            root.configure(bg="black")
            body.configure(bg="black")
            col.configure(bg="black")
            root.attributes("-fullscreen", True)
        else:
            root.attributes("-fullscreen", False)
            root.configure(bg=BG)
            body.configure(bg=BG)
            col.configure(bg=BG)
            col.grid_configure(columnspan=1)
            body.columnconfigure(1, minsize=px(410))
            body.pack_forget()
            top.pack(fill="x")
            body.pack(fill="both", expand=True, padx=(px(24), px(12)), pady=(px(4), px(12)))
            side.grid()
            meta.pack(fill="x", pady=(px(12), 0))
            card.pack(fill="x", pady=(px(12), 0))
            status_lbl.pack(fill="x", pady=(px(8), 0))
        fs_btn.set_icon("unfullscreen" if state["fs"] else "fullscreen")

    def pop_menu(e, which):
        m = tk.Menu(root, **menu_kw)
        if which == "quality":
            for v in reversed(QUALITIES[:-1]):
                m.add_radiobutton(label=qual_label(v), value=v, variable=qual_var, command=requality)
            m.add_separator()
            m.add_radiobutton(label="Audio only", value="audio only", variable=qual_var, command=requality)
        elif which == "source":
            for name, (_, _, what) in SOURCES.items():
                m.add_radiobutton(label=f"{name}  -  {what}", value=name, variable=src_var, command=resource)
        else:
            for v in SPEEDS:
                m.add_radiobutton(label="Normal" if v == "1.0" else f"{float(v):g}x", value=v, variable=speed_var,
                                  command=set_speed)
            m.add_separator()
            m.add_command(label=f"Custom ({SPEED_MIN:g}x - {SPEED_MAX:g}x)...", command=custom_speed)
        popup_above(m, e.widget)

    def custom_speed():
        from tkinter import simpledialog
        v = simpledialog.askfloat(APP_NAME, f"Playback speed ({SPEED_MIN:g} - {SPEED_MAX:g}):", parent=root,
                                  initialvalue=float(speed_var.get()), minvalue=SPEED_MIN, maxvalue=SPEED_MAX)
        if v is not None:
            speed_var.set(f"{round(v, 2):g}" if round(v, 2) != 1 else "1.0")
            set_speed()

    def set_speed():
        setp("speed", float(speed_var.get()))
        speed_chip.text = "1x" if speed_var.get() == "1.0" else f"{float(speed_var.get()):g}x"
        speed_chip.redraw()

    def requality():
        qual_chip.text = qual_label(qual_var.get())
        qual_chip.redraw()
        if state["url"]:
            play(state["url"], start=getp("time_pos"))
        persist()

    def resource():
        src_chip.text = src_var.get()
        src_chip.redraw()
        if state["url"] and state["url"].lower().startswith(("http://", "https://")):
            play(state["url"], start=getp("time_pos"))
        persist()

    # =========================================================== clips
    volume_graphs = {}

    def clip_volume_control(row, i, bg):
        start, end, level = clips()[i]
        editor = tk.Frame(clip_rows, bg=SURF)
        controls = tk.Frame(editor, bg=SURF)
        controls.pack(fill="x")
        graph = tk.Canvas(editor, bg="#17191c", height=px(116), highlightthickness=0, cursor="crosshair")
        graph.pack(fill="x", pady=px(4))
        selected = 0
        dragging = False

        def points():
            gain = clips()[i][2]
            return gain if isinstance(gain, list) else [[start, gain], [end, gain]]

        def toggle(event):
            if editor.winfo_manager():
                volume_graphs.pop(i, None)
                editor.pack_forget()
                return
            editor.pack(fill="x", after=row, padx=px(10), pady=(0, px(4)))
            volume_graphs[i] = draw_cursor
            state["sel"] = i
            if not start <= (state["pos"] or 0) < end:
                abs_seek(start)
            preview_volume()
            draw()

        chip = pill_button(row, "Curve" if isinstance(level, list) else f"{level}%", toggle,
                           icon="volume", height=28, font_size=9, parent_bg=bg,
                           tip="Adjust volume or draw a fade")
        chip.pack(side="right", padx=px(4))
        readout = tk.Label(controls, bg=SURF, fg=TXT, font=F(9), anchor="w")
        readout.pack(side="left")

        def x_at(t):
            return px(44) + (t - start) / (end - start) * max(1, graph.winfo_width() - px(58))

        def y_at(gain):
            return px(10) + (200 - gain) * px(80) / 200

        def draw_cursor(pos):
            graph.delete("cursor")
            if pos is not None and start <= pos <= end:
                x = x_at(pos)
                graph.create_line(x, 0, x, px(100), fill=RED, tags="cursor")
                graph.tag_lower("cursor", "handle")

        def draw():
            graph.delete("all")
            curve = points()
            t, gain = curve[selected]
            dynamic = isinstance(clips()[i][2], list)
            readout.configure(text=f"{fmt_precise(t) if dynamic else 'Clip'}   {gain:.0f}%")
            scale_value.set(round(gain))
            for value in (0, 100, 200):
                y = y_at(value)
                graph.create_text(px(36), y, text=f"{value}%", font=F(8), anchor="e", fill=SUB)
                graph.create_line(x_at(start), y, x_at(end), y, fill="#45484d")
            for time_point, anchor in ((start, "w"), ((start + end) / 2, "center"), (end, "e")):
                graph.create_text(x_at(time_point), px(105), text=fmt_precise(time_point),
                                  font=F(8), anchor=anchor, fill=SUB)
            coords = [(x_at(t), y_at(g)) for t, g in curve]
            graph.create_line(*coords, fill=CLIP, width=px(2))
            for j, (x, y) in enumerate(coords):
                r = px(5)
                graph.create_oval(x-r, y-r, x+r, y+r, fill=AMBER if dynamic and j == selected else CLIP,
                                  outline="#161616", tags="handle")
            draw_cursor(state["pos"])

        def update(gain):
            state["sel"] = i
            clips()[i] = (start, end, gain)
            chip.text = "Curve" if isinstance(gain, list) else f"{gain}%"
            chip.redraw()
            draw()
            preview_volume()

        def change(value):
            gain = int(value)
            curve = points()
            if round(curve[selected][1]) == gain:
                return
            curve = curve.copy()
            curve[selected] = [curve[selected][0], gain]
            update(curve if isinstance(clips()[i][2], list) else gain)
            persist()

        def hit(event):
            for j, (t, gain) in enumerate(points()):
                if math.hypot(x_at(t) - event.x, y_at(gain) - event.y) <= px(8):
                    return j
            return None

        def move(event):
            if not dragging:
                return
            curve = points().copy()
            t = curve[selected][0]
            if 0 < selected < len(curve) - 1:
                fraction = (event.x - x_at(start)) / (x_at(end) - x_at(start))
                t = max(curve[selected-1][0] + .001, min(curve[selected+1][0] - .001,
                        round(start + fraction * (end - start), 3)))
            gain = round(200 * (y_at(0) - event.y) / px(80))
            curve[selected] = [round(t, 3), max(0, min(200, gain))]
            update(curve)

        def press(event):
            nonlocal selected, dragging
            curve = points().copy()
            j = hit(event)
            dragging = True
            if j is not None:
                selected = j
                draw()
                return
            t = round(start + (event.x - x_at(start)) / (x_at(end) - x_at(start)) * (end - start), 3)
            t = min(end, max(start, t))
            selected = next(j for j, point in enumerate(curve) if point[0] >= t)
            if curve[selected][0] != t:
                curve.insert(selected, [t, 100])
                clips()[i] = (start, end, curve)
            move(event)

        def release(event):
            nonlocal dragging
            dragging = False
            persist()

        def remove(event):
            nonlocal selected
            j = hit(event)
            curve = points().copy()
            if j is not None and 0 < j < len(curve) - 1:
                curve.pop(j)
                selected = j - 1
                update(curve)
                persist()

        def constant(value):
            nonlocal selected
            selected = 0
            update(value)
            persist()

        scale_value = tk.IntVar(value=round(points()[0][1]))
        scale = tk.Scale(controls, from_=0, to=200, orient="horizontal", showvalue=False,
                         variable=scale_value, command=change, bg=SURF, troughcolor="#454545",
                         activebackground=CLIP, highlightthickness=0, bd=0, sliderlength=px(14), width=px(12))
        scale.pack(side="left", fill="x", expand=True, padx=px(10))
        for label, value in (("Mute clip", 0), ("Reset", 100)):
            pill_button(controls, label, lambda e, v=value: constant(v), height=26,
                        font_size=9, parent_bg=SURF).pack(side="left", padx=px(2))
        tk.Label(editor, text="Click to add a point   ·   Drag to change time and level   ·   Right-click to remove",
                 bg=SURF, fg=SUB, font=F(9), anchor="w").pack(fill="x")
        graph.bind("<Configure>", lambda e: draw())
        graph.bind("<Button-1>", press)
        graph.bind("<B1-Motion>", move)
        graph.bind("<ButtonRelease-1>", release)
        graph.bind("<Button-3>", remove)

    clip_exp = {"open": set(), "data": {}, "ui": {}, "last_click": (-1, 0.0)}

    def clip_key(a: float, b: float):
        return (video_key(state["url"]), round(float(a), 3), round(float(b), 3))

    def _clip_entry(ck):
        d = clip_exp["data"].get(ck)
        if d is None:
            d = {"res": None, "busy": False, "cancel": False, "gen": 0,
                 "frac": 0.0, "status": "", "err": None, "speakers": None,
                 "volumes": [], "mutes": [], "solos": [], "bypass": False}
            clip_exp["data"][ck] = d
        return d

    def _clip_resolve_src():
        src = state["url"]
        headers = {}
        if not src:
            return None, headers, "Play a video or audio file first."
        if not os.path.isfile(src):
            st_ = state.get("stream") or {}
            src = st_.get("audio") or st_.get("video") or ""
            if not src:
                return None, headers, "Stream is still loading — wait a moment and click Retry."
            if not str(src).startswith("http://127.0.0.1:"):
                headers = dict(st_.get("headers") or {})
        return src, headers, None

    def _activate_clip_mix(ck, seek_into: bool = False):
        """Attach an expanded clip's separated audio tracks to live mpv playback."""
        d = clip_exp["data"].get(ck)
        if not d or not d.get("res"):
            return
        res = d["res"]
        if mix["res"] is res and mix["aid"] is not None:
            mix["bypass"] = d["bypass"]
            if seek_into and res["clipped"] and player:
                pos = getp("time_pos")
                if pos is None or pos < res["t0"] - 0.15 or pos > res["t1"] + 0.15:
                    abs_seek(res["t0"])
            apply_mixer_audio(immediate=True)
            _redraw_all_mix_strips()
            return
        _activate_mix_result(
            res, volumes=d["volumes"], mutes=d["mutes"], solos=d["solos"],
            bypass=d["bypass"], seek_into=seek_into,
        )

    def _clip_split_prog(ck, gen, frac, txt):
        d = clip_exp["data"].get(ck)
        if not d or d["gen"] != gen:
            return
        d["frac"] = frac
        d["status"] = txt
        ui = clip_exp["ui"].get(ck)
        if ui and ui.get("prog_fn"):
            try:
                ui["prog_fn"](frac, txt)
            except Exception:
                pass

    def _clip_split_done(ck, gen, res, err):
        d = clip_exp["data"].get(ck)
        if not d or d["gen"] != gen:
            return
        d["busy"] = False
        if err:
            d["frac"] = 0.0
            if "cancelled" in err.lower():
                d["status"] = "Audio split cancelled."
                d["err"] = "cancelled"
            else:
                d["status"] = "Audio split failed"
                d["err"] = err
                status_var.set("Clip audio split failed: " + err[-300:])
            refresh_clips()
            return
        n = len(res["channels"])
        d["res"] = res
        d["err"] = None
        d["frac"] = 1.0
        d["volumes"] = [100.0] * n
        d["mutes"] = [False] * n
        d["solos"] = [False] * n
        d["bypass"] = False
        n_p = sum(1 for c in res["channels"] if c.get("is_person"))
        has_bg = any(not c.get("is_person") for c in res["channels"])
        d["status"] = f"{n_p} {'person' if n_p == 1 else 'people'}" + (" + Background Sound" if has_bg else "")
        _activate_clip_mix(ck, seek_into=True)
        refresh_clips()
        refresh_extract()
        status_var.set(f"Clip expanded: {d['status']} ready — live Solo / Mute / Volume active.")

    def start_clip_auto_split(ck, a: float, b: float, force: bool = False):
        """Auto-split a clip's audio by person voices + background sound when expanded."""
        d = _clip_entry(ck)
        if d["busy"]:
            return
        if d["res"] is not None and not force:
            _activate_clip_mix(ck, seek_into=True)
            return
        if not state.get("ready"):
            d["err"] = "Wait until the video finishes loading, then click Retry."
            d["status"] = d["err"]
            refresh_clips()
            return
        if not channels_engine_ready("persons"):
            d["err"] = "AI voice separation engine needs install (see prompt)."
            d["status"] = d["err"]
            refresh_clips()
            return
        src, headers, src_err = _clip_resolve_src()
        if src_err:
            d["err"] = src_err
            d["status"] = src_err
            refresh_clips()
            return
        cs = channelsplit_mod()
        d["gen"] += 1
        my_gen = d["gen"]
        d["busy"] = True
        d["cancel"] = False
        d["err"] = None
        d["frac"] = 0.03
        d["status"] = "AI splitting person voices & background sound..."
        import tempfile
        work_dir = tempfile.mkdtemp(prefix="ytc_clip_")
        mix["tmp_dirs"].append(work_dir)
        ff = yc.find_ffmpeg() if yc else None
        num_spk = d["speakers"]
        refresh_clips()

        def work():
            try:
                res = cs.separate_to_dir(
                    src, work_dir, preset="persons", t0=float(a), t1=float(b),
                    num_speakers=num_spk, ffmpeg=ff, headers=headers,
                    progress=lambda f, txt: q.put(("call", lambda f=f, txt=txt: _clip_split_prog(ck, my_gen, f, txt))),
                    log=lambda m: q.put(("status", m)),
                    cancel=lambda: d["cancel"] or d["gen"] != my_gen,
                )
                q.put(("call", lambda r=res: _clip_split_done(ck, my_gen, r, None)))
            except Exception as ex_:  # noqa: BLE001
                q.put(("call", lambda e=str(ex_): _clip_split_done(ck, my_gen, None, e)))
        threading.Thread(target=work, daemon=True).start()

    def _cancel_clip_split(ck):
        d = clip_exp["data"].get(ck)
        if d and d["busy"]:
            d["cancel"] = True
            _clip_split_prog(ck, d["gen"], d["frac"], "Cancelling...")

    def _clip_speakers_menu(e, ck, a: float, b: float):
        d = _clip_entry(ck)
        m = tk.Menu(root, **menu_kw)

        def pick(n):
            d["speakers"] = n
            start_clip_auto_split(ck, a, b, force=True)

        m.add_command(label="Auto-detect" + ("   ✓" if not d["speakers"] else ""), command=lambda: pick(None))
        m.add_separator()
        for n in range(2, 9):
            m.add_command(label=f"{n} people" + ("   ✓" if d["speakers"] == n else ""),
                          command=lambda n=n: pick(n))
        popup_above(m, e.widget)

    def _export_clip_video_track(ck, a: float, b: float):
        """Export Clip [a, b] as MP4 — uses its custom split audio mix if split, else original audio."""
        d = clip_exp["data"].get(ck)
        if d and d.get("res"):
            _activate_clip_mix(ck, seek_into=False)
            mixer_export("video", res_override=d["res"],
                         vols_override=d["volumes"], mutes_override=d["mutes"], solos_override=d["solos"])
            return
        # Fast direct MP4 clip export when audio hasn't finished splitting yet
        src_v = state["url"]
        headers = {}
        if not os.path.isfile(src_v):
            st_ = state.get("stream") or {}
            src_v = st_.get("video") or ""
            if not src_v:
                status_var.set("No video stream available to save.")
                return
            if not str(src_v).startswith("http://127.0.0.1:"):
                headers = dict(st_.get("headers") or {})
        ff = yc.find_ffmpeg() if yc else shutil.which("ffmpeg")
        if not ff:
            status_var.set("ffmpeg not found.")
            return
        out_dir = ex["out_dir"]
        os.makedirs(out_dir, exist_ok=True)
        stem = safe_name(state["title"] or os.path.splitext(os.path.basename(state["url"] or "clip"))[0])
        tag = f" [{fmt_time(a).replace(':', '-')}_{fmt_time(b).replace(':', '-')}]"
        dst = os.path.join(out_dir, f"{stem}{tag}.mp4")
        n_ = 2
        while os.path.exists(dst):
            dst = os.path.join(out_dir, f"{stem}{tag} ({n_}).mp4")
            n_ += 1
        status_var.set(f"Saving clip video {fmt_time(a)}–{fmt_time(b)}...")

        def work():
            try:
                cmd = [ff, "-v", "error", "-y"]
                if headers and src_v.lower().startswith(("http://", "https://")):
                    hdr = "".join(f"{k}: {v}\r\n" for k, v in headers.items())
                    if hdr:
                        cmd += ["-headers", hdr]
                cmd += ["-ss", f"{a:.4f}", "-i", src_v, "-t", f"{max(0.05, b - a):.4f}",
                        "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
                        "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", dst]
                r = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, **_no_window())
                if r.returncode != 0:
                    raise RuntimeError(r.stderr.decode(errors="replace")[-300:])
                q.put(("call", lambda p=dst: (add_output_row(p), status_var.set("Saved clip video: " + p))))
            except Exception as ex_:  # noqa: BLE001
                q.put(("status", "Clip video export failed: " + str(ex_)))
        threading.Thread(target=work, daemon=True).start()

    def _render_clip_expanded(i: int, a: float, b: float, ck):
        """Render the expanded Video + AI-split Audio (Person voices & Background Sound) sub-tree under Clip i."""
        d = _clip_entry(ck)
        tree_bg = "#151515"
        row_bg = "#1c1c1c"
        ch_bg = "#212121"
        box = tk.Frame(clip_rows, bg=tree_bg)
        box.pack(fill="x", padx=(px(18), px(4)), pady=(0, px(4)))
        tk.Frame(box, bg=CLIP, width=px(2)).pack(side="left", fill="y")
        inner = tk.Frame(box, bg=tree_bg)
        inner.pack(side="left", fill="x", expand=True, padx=(px(6), 0), pady=px(3))

        # -------- 1) Video track row
        vrow = tk.Frame(inner, bg=row_bg)
        vrow.pack(fill="x", pady=(0, px(3)))
        tk.Frame(vrow, bg="#60a5fa", width=px(3)).pack(side="left", fill="y")
        icon_label(vrow, "film", px(16), "#60a5fa", row_bg).pack(side="left", padx=(px(8), px(6)), pady=px(5))
        tk.Label(vrow, text="Video", bg=row_bg, fg=TXT, font=F(9, True), width=6, anchor="w").pack(side="left")
        vw, vh = getp("width"), getp("height")
        has_vid = bool(vw and vh)
        dur_s = f"{b - a:.1f} s" if abs((b - a) * 10 - round((b - a) * 10)) < 1e-6 else f"{b - a:.3f} s"
        vinfo = f"{vw}×{vh}  ·  {dur_s}" if has_vid else f"Audio-only source  ·  {dur_s}"
        tk.Label(vrow, text=vinfo, bg=row_bg, fg=SUB, font=F(9), anchor="w").pack(side="left", padx=px(6))

        def _play_this_clip():
            if d.get("res"):
                _activate_clip_mix(ck, seek_into=False)
            loop_clip(i)

        if has_vid:
            has_mix = bool(d.get("res") and not d.get("bypass"))
            pill_button(vrow, "Export Video + Mix" if has_mix else "Export MP4",
                        lambda e: _export_clip_video_track(ck, a, b),
                        icon="download", parent_bg=row_bg, height=24, font_size=8, bold=has_mix,
                        bg="#163042" if has_mix else SURF2,
                        hover="#1e4259" if has_mix else "#3f3f3f",
                        fg="#7dd3fc" if has_mix else TXT,
                        tip="Export MP4 video with your current mixed Person / Background Sound audio").pack(side="right", padx=(px(2), px(6)), pady=px(2))
            icon_button(vrow, "zoom", lambda: (abs_seek(a), zoom_edit(True)), size=26, bg=row_bg, hover="#383838",
                        fg="#60a5fa", tip="Open ClearZoom on this clip (Z)").pack(side="right", padx=px(2))
        icon_button(vrow, "play", _play_this_clip, size=26, bg=row_bg, hover="#383838", fg="#60a5fa",
                    tip="Play & loop this clip with your current audio mix").pack(side="right", padx=px(2))

        # -------- 2) Audio track header + AI-separated child channels
        abox = tk.Frame(inner, bg=row_bg)
        abox.pack(fill="x")
        ahdr = tk.Frame(abox, bg=row_bg)
        ahdr.pack(fill="x")
        tk.Frame(ahdr, bg="#38bdf8", width=px(3)).pack(side="left", fill="y")
        icon_label(ahdr, "volume", px(16), "#38bdf8", row_bg).pack(side="left", padx=(px(8), px(6)), pady=px(5))
        tk.Label(ahdr, text="Audio", bg=row_bg, fg=TXT, font=F(9, True), width=6, anchor="w").pack(side="left")

        ui_slot = {"prog_fn": None, "redraws": []}
        clip_exp["ui"][ck] = ui_slot

        if d["busy"]:
            p_cv = tk.Canvas(ahdr, height=px(5), bg=row_bg, highlightthickness=0)
            p_cv.pack(side="left", fill="x", expand=True, padx=(px(4), px(8)))
            st_v = tk.StringVar(value=d["status"] or "AI splitting person voices & background sound...")
            tk.Label(ahdr, textvariable=st_v, bg=row_bg, fg="#7dd3fc", font=F(8), anchor="e").pack(side="left", padx=(0, px(6)))
            pill_button(ahdr, "Cancel", lambda e: _cancel_clip_split(ck), bg="#5a2020", hover="#7a2c2c",
                        fg="white", parent_bg=row_bg, height=22, font_size=8, bold=False,
                        tip="Cancel audio separation").pack(side="right", padx=(px(2), px(6)), pady=px(3))

            def draw_p(frac=d["frac"], txt=None, cv=p_cv, sv=st_v):
                if txt is not None:
                    sv.set(txt)
                cv.delete("all")
                w_ = max(cv.winfo_width(), 40)
                h_ = px(5)
                cv.create_rectangle(0, px(1), w_, h_ - px(1), fill="#333333", width=0)
                if frac:
                    cv.create_rectangle(0, px(1), w_ * max(0.0, min(1.0, frac)), h_ - px(1), fill="#38bdf8", width=0)

            p_cv.bind("<Configure>", lambda _e: draw_p(d["frac"]))
            draw_p(d["frac"])
            ui_slot["prog_fn"] = draw_p
            return

        if d["res"] is None:
            msg_t = d["status"] or "Click Split Audio to separate person voices & background sound."
            tk.Label(ahdr, text=msg_t, bg=row_bg, fg="#f59e0b" if d["err"] else SUB,
                     font=F(8), anchor="w").pack(side="left", fill="x", expand=True, padx=px(4))
            pill_button(ahdr, "Retry" if d["err"] else "Split Audio",
                        lambda e: start_clip_auto_split(ck, a, b, force=True),
                        bg=RED, hover="#cc0029", fg="white", parent_bg=row_bg, height=24, font_size=8,
                        tip="Auto-split clip audio by person voices and background sound").pack(side="right", padx=(px(2), px(6)), pady=px(3))
            return

        # Split complete! Show summary + clip-level audio actions
        res = d["res"]
        tk.Label(ahdr, text=d["status"], bg=row_bg, fg=SUB, font=F(8), anchor="w").pack(side="left", padx=px(4))

        def _clip_export(kind, ch_idx=None):
            _activate_clip_mix(ck, seek_into=False)
            mixer_export(kind, ch_index=ch_idx, res_override=res,
                         vols_override=d["volumes"], mutes_override=d["mutes"], solos_override=d["solos"])

        def _toggle_clip_bypass():
            d["bypass"] = not d["bypass"]
            _activate_clip_mix(ck, seek_into=False)
            refresh_clips()
            refresh_extract()

        def _reset_clip_mix():
            n_ = len(res["channels"])
            d["volumes"][:] = [100.0] * n_
            d["mutes"][:] = [False] * n_
            d["solos"][:] = [False] * n_
            d["bypass"] = False
            _activate_clip_mix(ck, seek_into=False)
            _redraw_all_mix_strips()
            draw_seek()

        def _play_all_clip():
            d["solos"][:] = [False] * len(res["channels"])
            d["bypass"] = False
            _activate_clip_mix(ck, seek_into=True)
            setp("ab_loop_a", a)
            setp("ab_loop_b", b)
            state["loop"] = (a, b)
            setp("pause", False)
            _redraw_all_mix_strips()
            draw_seek()
            status_var.set("Playing all channels of this clip together.")

        icon_button(ahdr, "download", lambda: _clip_export("separate"), size=26, bg=row_bg, hover="#383838",
                    tip="Save all active audio tracks of this clip as separate files").pack(side="right", padx=(px(1), px(4)))
        if res.get("has_persons"):
            icon_button(ahdr, "scissors", lambda: _clip_export("trimmed"), size=26, bg=row_bg, hover="#383838",
                        fg="#38bdf8", tip="Save speech-only files for every person in this clip (silences trimmed)").pack(side="right", padx=px(1))
        pill_button(ahdr, "Reset", lambda e: _reset_clip_mix(), parent_bg=row_bg, height=22, font_size=8, bold=False,
                    tip="Reset channel volumes & Solo / Mute").pack(side="right", padx=px(2), pady=px(3))
        pill_button(ahdr, "Play all", lambda e: _play_all_clip(), parent_bg=row_bg, height=22, font_size=8, bold=False,
                    tip="Un-solo and play all channels together").pack(side="right", padx=px(2), pady=px(3))
        byp_chip = pill_button(ahdr, "Original  (ON)" if d["bypass"] else "Original",
                               lambda e: _toggle_clip_bypass(), parent_bg=row_bg, height=22, font_size=8, bold=False,
                               bg="#263850" if d["bypass"] else SURF2,
                               hover="#30486a" if d["bypass"] else "#3f3f3f",
                               fg="#cfe3ff" if d["bypass"] else TXT,
                               tip="A/B compare original clip audio vs AI-split channels")
        byp_chip.pack(side="right", padx=px(2), pady=px(3))

        def _rd_byp(bc=byp_chip):
            on = bool(d["bypass"])
            bc.text = "Original  (ON)" if on else "Original"
            bc.colors = ("#263850", "#30486a", "#cfe3ff") if on else (SURF2, "#3f3f3f", TXT)
            bc.redraw()

        ui_slot["redraws"].append(_rd_byp)
        spk_txt = ("People: Auto" if not d["speakers"] else f"People: {d['speakers']}") + "  ▾"
        pill_button(ahdr, spk_txt, lambda e: _clip_speakers_menu(e, ck, a, b),
                    parent_bg=row_bg, height=22, font_size=8, bold=False,
                    tip="Change number of people and re-split this clip").pack(side="right", padx=px(2), pady=px(3))

        # Indented child rows for each separated voice & background sound
        ch_list = tk.Frame(abox, bg=tree_bg)
        ch_list.pack(fill="x", padx=(px(14), px(4)), pady=(px(2), px(4)))
        tk.Frame(ch_list, bg="#2c2c2c", width=px(2)).pack(side="left", fill="y")
        ch_in = tk.Frame(ch_list, bg=tree_bg)
        ch_in.pack(side="left", fill="x", expand=True, padx=(px(5), 0))

        for c_idx, ch in enumerate(res["channels"]):
            crow = tk.Frame(ch_in, bg=ch_bg, cursor="hand2")
            crow.pack(fill="x", pady=1)
            tk.Frame(crow, bg=ch["color"], width=px(3)).pack(side="left", fill="y")

            def _play_ch(ci=c_idx):
                _activate_clip_mix(ck, seek_into=False)
                _play_channel(ci, loop_range=(a, b))

            pbtn = icon_button(crow, "play", _play_ch, size=24, bg=ch_bg, hover="#383838", fg=ch["color"],
                               tip=f"Play ONLY {ch['name']} (click again for next turn)")
            pbtn.pack(side="left", padx=(px(4), px(2)), pady=px(2))
            ic_lbl = icon_label(crow, "user" if ch.get("is_person") else "sliders", px(14), ch["color"], ch_bg)
            ic_lbl.pack(side="left", padx=(px(2), px(4)), pady=px(4))

            # Click to play channel; double-click or right-click name to rename
            nbox = tk.Frame(crow, bg=ch_bg, cursor="hand2")
            nbox.pack(side="left", padx=(0, px(4)))
            nv = tk.StringVar(value=ch["name"])
            nlbl = tk.Label(nbox, textvariable=nv, bg=ch_bg, fg=TXT, font=F(9, True), width=17, anchor="w", cursor="hand2")
            nlbl.pack(side="left")

            def _make_crename(ci=c_idx, lbl=nlbl, bx=nbox, var=nv):
                def _go(_e=None):
                    ent = tk.Entry(bx, textvariable=var, bg="#2c2c2c", fg=TXT, insertbackground=TXT,
                                   bd=0, relief="flat", font=F(9, True), width=17)
                    lbl.pack_forget()
                    ent.pack(side="left")
                    ent.focus_set()
                    ent.select_range(0, "end")
                    done = [False]

                    def _fin(_ev=None, cancel=False):
                        if done[0]:
                            return
                        done[0] = True
                        if cancel:
                            var.set(res["channels"][ci]["name"])
                        else:
                            nm = var.get().strip() or f"Channel {ci + 1}"
                            res["channels"][ci]["name"] = nm
                            var.set(nm)
                            if mix["res"] is res:
                                render_mixer_rows()
                        ent.destroy()
                        lbl.pack(side="left")

                    ent.bind("<Return>", lambda _ev: (_fin(), "break")[1])
                    ent.bind("<Escape>", lambda _ev: (_fin(cancel=True), "break")[1])
                    ent.bind("<FocusOut>", lambda _ev: _fin())
                return _go

            ren_fn = _make_crename()
            nlbl.bind("<Double-Button-1>", ren_fn)
            nlbl.bind("<Button-3>", ren_fn)

            # Volume level (dB) badge — sorted loudest to quietest
            db_v = ch.get("loudness_db")
            db_txt = f"{db_v:.0f} dB" if db_v is not None else ""
            sp_s = ch.get("speaking_sec")
            info_tip = f"Click to solo & play {ch['name']}" + (f" ({sp_s:.1f} s speaking, {db_txt})" if sp_s is not None else (f" ({db_txt})" if db_txt else "")) + " · Double-click name to rename"
            db_lbl = tk.Label(crow, text=db_txt, bg=ch_bg, fg=SUB, font=F(8), width=6, anchor="e", cursor="hand2")
            db_lbl.pack(side="left", padx=(0, px(6)))
            for w_ in (crow, ic_lbl, nbox, nlbl, db_lbl):
                w_.bind("<Button-1>", lambda _e, fn=_play_ch: fn())
            Tooltip(nlbl, info_tip)
            Tooltip(db_lbl, info_tip)

            def _c_solo(ci=c_idx):
                d["solos"][ci] = not d["solos"][ci]
                d["bypass"] = False
                _activate_clip_mix(ck, seek_into=True)
                _redraw_all_mix_strips()
                draw_seek()

            def _c_mute(ci=c_idx):
                d["mutes"][ci] = not d["mutes"][ci]
                d["bypass"] = False
                _activate_clip_mix(ck, seek_into=True)
                _redraw_all_mix_strips()
                draw_seek()

            sb = pill_button(crow, "S", lambda e, fn=_c_solo: fn(), parent_bg=ch_bg, height=21, font_size=8, bold=True,
                             tip=f"Solo {ch['name']} (hear ONLY this person/sound)")
            sb.pack(side="left", padx=px(2))
            mb = pill_button(crow, "M", lambda e, fn=_c_mute: fn(), parent_bg=ch_bg, height=21, font_size=8, bold=True,
                             tip=f"Mute {ch['name']}")
            mb.pack(side="left", padx=(px(1), px(6)))

            sl = tk.Canvas(crow, width=px(120), height=px(22), bg=ch_bg, highlightthickness=0, cursor="hand2")
            sl.pack(side="left", padx=px(4))
            Tooltip(sl, f"Volume for {ch['name']}: drag left to mute (0%), center = 100%, right = boost (200%) · Double-click to reset")
            pv = tk.StringVar(value=f"{int(round(d['volumes'][c_idx]))}%")
            tk.Label(crow, textvariable=pv, bg=ch_bg, fg=SUB, font=F(8), width=5, anchor="e").pack(side="left", padx=px(3))

            icon_button(crow, "download", lambda ci=c_idx: _clip_export("single", ci), size=24, bg=ch_bg, hover="#383838",
                        tip=f"Save {ch['name']} track for this clip").pack(side="right", padx=(px(1), px(4)))
            if ch.get("is_person"):
                icon_button(crow, "scissors", lambda ci=c_idx: _clip_export("single_trimmed", ci), size=24, bg=ch_bg,
                            hover="#383838", fg=ch["color"],
                            tip=f"Save ONLY what {ch['name']} spoke (silences trimmed)").pack(side="right", padx=px(1))

            def _make_crd(ci=c_idx, cv=sl, s_b=sb, m_b=mb, p_b=pbtn, p_v=pv, col=ch["color"]):
                def _rd(_e=None):
                    if ci >= len(d["volumes"]):
                        return
                    vp = d["volumes"][ci]
                    p_v.set("Mute" if d["mutes"][ci] or vp < 0.5 else f"{int(round(vp))}%")
                    any_s = any(d["solos"])
                    byp = d["bypass"] or (mix["res"] is res and mix["bypass"])
                    aud = (not byp) and ((d["solos"][ci] and not d["mutes"][ci]) if any_s else (not d["mutes"][ci])) and vp > 0.5
                    p_b.set_active(bool(d["solos"][ci] and not byp and not d["mutes"][ci]), col, "#2f2f2f")
                    s_b.colors = (AMBER, "#d98200", "#111111") if d["solos"][ci] else ("#2c2c2c", "#3e3e3e", SUB)
                    s_b.redraw()
                    m_b.colors = (RED, "#cc0029", "white") if d["mutes"][ci] else ("#2c2c2c", "#3e3e3e", SUB)
                    m_b.redraw()
                    cv.delete("all")
                    w_ = cv.winfo_width() if cv.winfo_width() > 20 else px(120)
                    h_ = max(cv.winfo_height(), px(20))
                    pad_x = px(8)
                    cy = h_ / 2
                    span = max(1, w_ - 2 * pad_x)
                    mid_x = pad_x + span * 0.5
                    cv.create_line(mid_x, cy - px(5), mid_x, cy + px(5), fill="#4a4a4a", width=1)
                    cv.create_line(pad_x, cy, w_ - pad_x, cy, fill="#383838", width=px(3), capstyle="round")
                    kx = pad_x + span * max(0.0, min(1.0, vp / 200.0))
                    if kx > pad_x:
                        cv.create_line(pad_x, cy, kx, cy, fill=col if aud else "#555555", width=px(3), capstyle="round")
                    rk = px(5)
                    cv.create_oval(kx - rk, cy - rk, kx + rk, cy + rk, fill="white" if aud else "#888888", outline="")
                return _rd

            rd_fn = _make_crd()
            ui_slot["redraws"].append(rd_fn)
            sl.bind("<Configure>", rd_fn)

            def _make_cdrag(ci=c_idx, cv=sl):
                def _pos(e):
                    w_ = cv.winfo_width() if cv.winfo_width() > 20 else px(120)
                    pad_x = px(8)
                    span = max(1, w_ - 2 * pad_x)
                    val = max(0.0, min(200.0, (e.x - pad_x) / span * 200.0))
                    if abs(val - 100.0) < 3.5:
                        val = 100.0
                    d["volumes"][ci] = val
                    if d["mutes"][ci] and val > 0:
                        d["mutes"][ci] = False
                    d["bypass"] = False
                    _activate_clip_mix(ck, seek_into=True)
                    _redraw_all_mix_strips()
                def _rst(_e):
                    d["volumes"][ci] = 100.0
                    d["mutes"][ci] = False
                    d["bypass"] = False
                    _activate_clip_mix(ck, seek_into=True)
                    _redraw_all_mix_strips()
                return _pos, _rst

            dp, dr = _make_cdrag()
            sl.bind("<Button-1>", dp)
            sl.bind("<B1-Motion>", dp)
            sl.bind("<Double-Button-1>", dr)
            sl.bind("<Button-3>", dr)
            rd_fn()

    def toggle_clip_expand(i: int):
        cl = clips()
        if i < 0 or i >= len(cl):
            return
        a, b, _ = cl[i]
        ck = clip_key(a, b)
        state["sel"] = i
        if ck in clip_exp["open"]:
            clip_exp["open"].discard(ck)
            refresh_clips()
            return
        clip_exp["open"].add(ck)
        d = _clip_entry(ck)
        if d["res"] is not None:
            _activate_clip_mix(ck, seek_into=True)
            refresh_clips()
        elif not d["busy"]:
            start_clip_auto_split(ck, a, b)
        else:
            refresh_clips()

    def on_clip_click(i: int):
        now = time.monotonic()
        prev_i, prev_t = clip_exp["last_click"]
        if prev_i == i and (now - prev_t) < 0.45:
            clip_exp["last_click"] = (-1, 0.0)
            toggle_clip_expand(i)
            return
        clip_exp["last_click"] = (i, now)
        select_clip(i)

    def refresh_clips():
        volume_graphs.clear()
        clip_exp["ui"].clear()
        for w in clip_rows.winfo_children():
            w.destroy()
        cl = clips()
        if state["edit"] is not None and state["edit"] >= len(cl):
            state["edit"] = None
        if not cl:
            tk.Label(clip_rows, text="No clips yet - press I at the start and O at the end of a part you want.",
                     bg=SURF, fg=SUB, font=F(9), anchor="w").pack(fill="x", pady=px(4))
        for i, (a, b, _) in enumerate(cl):
            ck = clip_key(a, b)
            is_open = ck in clip_exp["open"]
            sel = state["sel"] == i
            rbg = SURF2 if sel else SURF
            row = tk.Frame(clip_rows, bg=rbg, cursor="hand2")
            row.pack(fill="x", pady=1)
            chev = icon_button(row, "chev_d" if is_open else "chev_r", lambda i=i: toggle_clip_expand(i),
                               size=22, bg=rbg, hover="#444444", fg=CLIP if is_open else SUB,
                               tip="Expand / collapse Video & AI-split Audio (or double-click clip)")
            chev.pack(side="left", padx=(px(4), 0))
            dimg = dot_img(px(9), CLIP)
            dot = tk.Label(row, image=dimg, bg=rbg) if dimg else tk.Label(row, text="●", fg=CLIP, bg=rbg)
            dot.image = dimg
            dot.pack(side="left", padx=(px(4), px(8)), pady=px(7))
            lb = tk.Label(row, text=f"Clip {i + 1}", bg=rbg, fg=TXT, font=F(10, True), anchor="w", width=6)
            lb.pack(side="left")
            tm_lbl = tk.Label(row, text=f"{fmt_precise(a)}  –  {fmt_precise(b)}", bg=rbg, fg=TXT, font=F(10))
            tm_lbl.pack(side="left", padx=px(8))
            icon_button(row, "trash", lambda i=i: del_clip(i), size=30, bg=rbg, hover="#444444",
                        tip="Delete clip").pack(side="right", padx=px(4))
            icon_button(row, "loop", lambda i=i: loop_clip(i), size=30, bg=rbg, hover="#444444",
                        tip="Loop this clip").pack(side="right")
            eb = icon_button(row, "edit", lambda i=i: edit_clip(i), size=30, bg=rbg, hover="#444444",
                             tip="Edit: drag its IN / OUT on the seek bar")
            eb.pack(side="right")
            if state["edit"] == i:
                eb.set_active(True, AMBER, "#3a2a10")
            clip_volume_control(row, i, rbg)
            dur_lbl = tk.Label(row, text=(f"{b - a:.1f} s" if abs((b - a) * 10 - round((b - a) * 10)) < 1e-6
                               else f"{b - a:.3f} s"), bg=rbg, fg=SUB, font=F(9))
            dur_lbl.pack(side="left", padx=px(12))
            for w in (row, lb, dot, tm_lbl, dur_lbl):
                w.bind("<Button-1>", lambda e, i=i: on_clip_click(i))
            Tooltip(lb, "Double-click to expand into Video & auto-split Audio (person voices + background sound)")
            if is_open:
                _render_clip_expanded(i, a, b, ck)
        draw_seek()
        update_scope()
        update_zoom_chip()
        refresh_mixer_chrome()

    def select_clip(i):
        state["sel"] = i
        refresh_clips()
        if i < len(clips()):
            abs_seek(clips()[i][0])

    def not_ready() -> bool:
        if state.get("ready"):
            return False
        status_var.set("Wait until the video has loaded before marking clips.")
        return True

    def mark_in():
        t = getp("time_pos")
        if t is None or not_ready():
            return
        if state["edit"] is not None:
            return set_edge(0, float(t))
        state["in"] = float(t)
        in_var.set("IN " + (fmt_precise(t) if state.get("frames") else fmt_time(t)))
        draw_seek()

    def mark_out():
        t = getp("time_pos")
        if t is None or not_ready():
            return
        if state["edit"] is not None:
            return set_edge(1, float(t))
        a = state["in"]
        if a is None:
            status_var.set("Mark IN first (I), then OUT (O).")
            return
        a, b = sorted((a, float(t)))
        if b - a < (0.03 if state.get("frames") else 0.2):
            status_var.set("Clip too short.")
            return
        nd = 3 if state.get("frames") else 1          # frame mode keeps the exact frame time
        a, b = round(a, nd), round(b, nd)
        clips().append((a, b, 100))
        clips().sort(key=lambda clip: clip[:2])
        state["in"] = None
        state["sel"] = clips().index((a, b, 100))
        ex["whole"] = False
        in_var.set("")
        refresh_clips()
        persist()
        status_var.set(f"Clip added: {fmt_precise(a)} - {fmt_precise(b)}")

    def edit_clip(i):
        """Edit mode for clip i: drag its IN / OUT handles on the seek bar, or press I / O to move
        them to the playhead. The pencil again, Enter or Esc finishes."""
        if state["edit"] == i or i >= len(clips()):
            state["edit"] = None
            status_var.set("")
        else:
            state["edit"] = state["sel"] = i
            abs_seek(clips()[i][0])
            status_var.set(f"Editing clip {i + 1}: drag IN / OUT on the seek bar, or press I / O to set them "
                           "at the playhead. Enter or Esc when done.")
        refresh_clips()

    def set_edge(side, t, final=True):
        """Move the start (side 0) or end (1) of the clip being edited to t."""
        i = state["edit"]
        a, b, _ = clips()[i]
        gap = 0.03 if state.get("frames") else 0.2
        d = state["dur"] or b
        a, b = (max(0.0, min(t, b - gap)), b) if side == 0 else (a, min(d, max(t, a + gap)))
        if final:
            nd = 3 if state.get("frames") else 1
            a, b = round(a, nd), round(b, nd)
        gain = clips()[i][2]
        edited = (a, b, trim_volume(gain, a, b) if final else gain)
        clips()[i] = edited
        if final:
            clips().sort(key=lambda clip: clip[:2])
            state["edit"] = state["sel"] = clips().index(edited)
            refresh_clips()
            persist()
        else:
            draw_seek()
        status_var.set(f"Clip {state['edit'] + 1}: {fmt_precise(a)} - {fmt_precise(b)}  ({b - a:.1f} s)")

    def loop_clip(i=None):
        if i is None:
            i = state["sel"] if state["sel"] is not None else len(clips()) - 1
        if i is None or i < 0 or i >= len(clips()) or not player:
            return
        a, b, _ = clips()[i]
        state["sel"] = i
        setp("ab_loop_a", a)
        setp("ab_loop_b", b)
        state["loop"] = (a, b)
        abs_seek(a)
        setp("pause", False)
        refresh_clips()
        loop_btn.set_icon("loop")
        status_var.set(f"Looping clip {i + 1}: {fmt_time(a)} - {fmt_time(b)}   (L again to stop)")

    def stop_loop():
        if player:
            player["ab-loop-a"] = "no"
            player["ab-loop-b"] = "no"
        state["loop"] = None
        status_var.set("Loop off")

    def loop_toggle():
        stop_loop() if state["loop"] else loop_clip()

    def del_clip(i=None):
        if i is None:
            i = state["sel"]
        if i is not None and 0 <= i < len(clips()):
            a, b, _ = clips()[i]
            ck = clip_key(a, b)
            _cancel_clip_split(ck)
            clip_exp["open"].discard(ck)
            clip_exp["data"].pop(ck, None)
            del clips()[i]
            state["sel"] = state["edit"] = None
            refresh_clips()
            persist()

    def clear_clips():
        if clips() and messagebox.askyesno(APP_NAME, "Remove all clips of this video?"):
            for ck, d_ in list(clip_exp["data"].items()):
                if d_.get("busy"):
                    d_["cancel"] = True
                    d_["gen"] += 1
            clip_exp["open"].clear()
            clip_exp["data"].clear()
            clips().clear()
            state["sel"] = state["edit"] = None
            refresh_clips()
            persist()

    # =========================================================== extract
    busy = [False]

    def paint_chip(c, on):
        c.colors = ("#f1f1f1", "#d9d9d9", "#0f0f0f") if on else (SURF2, "#3f3f3f", TXT)
        c.redraw()

    def paint_accent_chip(c, on):
        c.colors = ("#1a3346", "#23445e", "#38bdf8") if on else (SURF2, "#3f3f3f", TXT)
        c.redraw()

    def _short_dir(path: str) -> str:
        norm = os.path.normpath(path or "")
        parts = [p for p in norm.replace("/", os.sep).split(os.sep) if p]
        s = os.sep.join(parts[-2:]) if len(parts) > 2 else norm
        return s if len(s) <= 30 else "..." + s[-27:]

    def on_mix_badge():
        cl_ = [] if use_whole() else list(clips())
        opened = False
        for a, b, _ in cl_:
            k = clip_key(a, b)
            d = clip_exp["data"].get(k)
            if d and d.get("res") and not d.get("bypass"):
                if k not in clip_exp["open"]:
                    clip_exp["open"].add(k)
                    opened = True
        if opened:
            refresh_clips()
            status_var.set("Export will use your custom Person / Background Sound mix from the expanded clip(s).")
            return
        if mix.get("res") and not mix.get("bypass"):
            toggle_mixer()
            return
        status_var.set("Export will use your custom Person / Background Sound mix (click Original on a clip to bypass).")

    def refresh_extract():
        for k in ("video", "slowmo", "audio", "voice", "channels"):
            mode_bar.set_item(k, on=(ex["mode"] == k))
        mode_bar.set_item("voice", text=("Voice only" if filt["ok"]
                                         else ("Installing..." if filt["proc"] else "Voice only ↓")))
        mode_bar.set_item("channels", text=("Channels" if ch_ok[0] else "Channels ↓"))
        mode_bar.redraw()
        update_zoom_chip()
        for w_ in (slow_speed_chip, deblur_chip, rife_chip, res_chip, zoom_chip, bgm_chip,
                   ch_preset_chip, ch_spk_chip, opt_chip, ch_mixer_chip, mix_badge_chip):
            w_.pack_forget()
        fmt_s = f"{ex['fmt'].upper()} {ex['bitrate']}k" if ex["fmt"] in ("mp3", "m4a", "opus") else ex["fmt"].upper()
        has_mix = _has_active_custom_mix()
        bgm_chip.text = "AI BGM ✓" if (ex["bgm_on"] and bgm["wav"] and os.path.isfile(bgm["wav"])) else "AI BGM"
        paint_accent_chip(bgm_chip, ex["bgm_on"] or bgm["open"])
        if ex["mode"] == "video":
            res_chip.text = ("Best" if ex["res"] == "best" else ex["res"] + "p") + " ▾"
            paint_chip(res_chip, False)
            res_chip.pack(side="left", padx=(0, px(6)))
            zoom_chip.pack(side="left", padx=(0, px(6)))
            bgm_chip.pack(side="left", padx=(0, px(6)))
            extras = (["Deblur"] if ex["vid_deblur"] else []) + (["Enhance"] if ex["enhance"] else [])
            opt_chip.text = ("Options · " + " · ".join(extras) if extras else "Options") + " ▾"
            paint_accent_chip(opt_chip, bool(extras))
            if opt_chip.tooltip:
                opt_chip.tooltip.text = (f"MP4 · pad {ex['pad']}s"
                                         + (" · AI Deblur ON" if ex["vid_deblur"] else "")
                                         + (" · Enhance ON" if ex["enhance"] else "")
                                         + " (click for AI Deblur, Enhance, ClearZoom model & padding)")
            opt_chip.pack(side="left", padx=(0, px(6)))
            if has_mix:
                paint_accent_chip(mix_badge_chip, True)
                mix_badge_chip.pack(side="left", padx=(0, px(6)))
        elif ex["mode"] == "slowmo":
            sp = max(0.05, min(0.95, float(ex["slow_speed"])))
            slow_speed_chip.text = f"{sp:g}x ▾"
            paint_chip(slow_speed_chip, False)
            slow_speed_chip.pack(side="left", padx=(0, px(6)))
            paint_accent_chip(deblur_chip, ex["deblur"])
            deblur_chip.pack(side="left", padx=(0, px(6)))
            paint_accent_chip(rife_chip, ex["rife"])
            rife_chip.pack(side="left", padx=(0, px(6)))
            bgm_chip.pack(side="left", padx=(0, px(6)))
            res_chip.text = ("Best" if ex["res"] == "best" else ex["res"] + "p") + " ▾"
            paint_chip(res_chip, False)
            res_chip.pack(side="left", padx=(0, px(6)))
            zoom_chip.pack(side="left", padx=(0, px(6)))
            extras = (["Muted"] if ex["slow_mute"] else []) + (["Enhance"] if ex["enhance"] else [])
            opt_chip.text = ("Options · " + " · ".join(extras) if extras else "Options") + " ▾"
            paint_accent_chip(opt_chip, bool(extras))
            if opt_chip.tooltip:
                opt_chip.tooltip.text = (f"Slow-Mo {sp:g}x · Deblur model: {ex['deblur_model']} · pad {ex['pad']}s"
                                         + (" · Audio muted" if ex["slow_mute"] else " · Slowed audio")
                                         + " (click for Deblur model, audio & padding)")
            opt_chip.pack(side="left", padx=(0, px(6)))
            if has_mix and not ex["slow_mute"]:
                paint_accent_chip(mix_badge_chip, True)
                mix_badge_chip.pack(side="left", padx=(0, px(6)))
        elif ex["mode"] == "channels":
            cs = channelsplit_mod()
            plab = cs.PRESETS.get(ex["ch_preset"], {}).get("short", ex["ch_preset"]) if cs else ex["ch_preset"]
            ch_preset_chip.text = plab + " ▾"
            paint_chip(ch_preset_chip, False)
            ch_preset_chip.pack(side="left", padx=(0, px(6)))
            by_p = bool(cs and cs.is_person_preset(ex["ch_preset"]))
            if by_p:
                ch_spk_chip.text = ("Auto" if not ex["ch_speakers"] else f"{ex['ch_speakers']} people") + " ▾"
                paint_chip(ch_spk_chip, False)
                ch_spk_chip.pack(side="left", padx=(0, px(6)))
            extra = ".mka" if ex["ch_multitrack"] else ("Speech" if by_p and ex["ch_trimmed"] else "")
            opt_chip.text = fmt_s + (f" · {extra}" if extra else "") + " ▾"
            paint_chip(opt_chip, False)
            if opt_chip.tooltip:
                opt_chip.tooltip.text = f"Channel export format, packaging & clip padding (pad {ex['pad']}s)"
            opt_chip.pack(side="left", padx=(0, px(6)))
            paint_accent_chip(ch_mixer_chip, mix["open"])
            ch_mixer_chip.pack(side="left", padx=(0, px(6)))
        elif ex["mode"] == "voice":
            flt_s = "BS-RoFormer" if ex["quality"] == "best" else "Demucs"
            clean_on = bool(ex["denoise"] and yc and yc.roformer_available())
            opt_chip.text = f"{fmt_s} · {flt_s}" + (" · Clean-up" if clean_on else "") + " ▾"
            paint_chip(opt_chip, False)
            if opt_chip.tooltip:
                opt_chip.tooltip.text = f"Voice isolation format, filter & clip padding (pad {ex['pad']}s)"
            opt_chip.pack(side="left", padx=(0, px(6)))
        else:
            opt_chip.text = fmt_s + " ▾"
            paint_chip(opt_chip, False)
            if opt_chip.tooltip:
                opt_chip.tooltip.text = f"Audio format & clip padding (pad {ex['pad']}s)"
            opt_chip.pack(side="left", padx=(0, px(6)))
            if has_mix:
                paint_accent_chip(mix_badge_chip, True)
                mix_badge_chip.pack(side="left", padx=(0, px(6)))
        folder_chip.text = _short_dir(ex["out_dir"])
        if folder_chip.tooltip:
            folder_chip.tooltip.text = f"Save to: {ex['out_dir']}  (click to change)"
        paint_chip(folder_chip, False)
        update_scope()
        refresh_mixer_chrome()
        refresh_bgm_chrome()

    def use_whole() -> bool:
        return ex["whole"] or not clips()

    def update_scope():
        n = len(clips())
        scope_bar.set_item("whole", on=use_whole())
        scope_bar.set_item("clips", on=(not use_whole()), muted=(n == 0),
                           text=("Clips" if n == 0 else "1 clip" if n == 1 else f"{n} clips"))
        scope_bar.redraw()
        if n > 1 and not use_whole():
            merge_bar.set_item("merge", on=ex["merge"])
            merge_bar.set_item("split", on=(not ex["merge"]))
            merge_bar.redraw()
            merge_bar.pack(side="left", padx=(px(8), 0), before=xr2_div)
        else:
            merge_bar.pack_forget()

    def set_scope(whole: bool):
        if not whole and not clips():
            status_var.set("Mark clips first: press I at the start and O at the end of each part you want.")
            return
        ex["whole"] = whole
        refresh_extract()

    def set_merge(merge: bool):
        ex["merge"] = merge
        update_scope()
        persist()

    def slow_speed_menu(e):
        m = tk.Menu(root, **menu_kw)

        def sets(v):
            ex["slow_speed"] = float(v)
            refresh_extract()
            persist()
        cur = float(ex["slow_speed"])
        for v, desc in ((0.5, "0.5x  (2x slower)"), (0.25, "0.25x  (4x slower)"),
                        (0.2, "0.2x  (5x slower)"), (0.1, "0.1x  (10x slower)")):
            m.add_command(label=desc + ("   ✓" if abs(cur - v) < 1e-3 else ""), command=lambda v=v: sets(v))
        try:
            ps = float(speed_var.get())
        except ValueError:
            ps = 1.0
        if 0.05 <= ps < 0.99 and all(abs(ps - v) >= 1e-3 for v in (0.5, 0.25, 0.2, 0.1)):
            m.add_separator()
            m.add_command(label=f"Match player speed ({ps:g}x)" + ("   ✓" if abs(cur - ps) < 1e-3 else ""),
                          command=lambda ps=ps: sets(ps))
        popup_above(m, e.widget)

    def res_menu(e):
        m = tk.Menu(root, **menu_kw)

        def setr(r):
            ex["res"] = r
            refresh_extract()
            persist()
        for r in (yc.RESOLUTIONS if yc else ["best", "1080", "720"]):
            m.add_command(label=("Best available" if r == "best" else r + "p") + ("   ✓" if ex["res"] == r else ""),
                          command=lambda r=r: setr(r))
        popup_above(m, e.widget)

    def set_mode(k):
        if k == "voice" and not filt["ok"]:
            install_filter()
            return
        if k == "channels" and not channels_engine_ready(ex["ch_preset"]):
            return
        ex["mode"] = k
        refresh_extract()
        persist()

    def install_filter():
        if filt["proc"] and filt["proc"].poll() is None:
            status_var.set("The BGM filter installer is still running in its own window.")
            return
        bat = os.path.join(HERE, "install_vocals.bat")
        if os.name != "nt" or not os.path.isfile(bat):
            status_var.set("Voice only needs the BGM filter: pip install torch audio-separator demucs")
            return
        if not messagebox.askyesno(APP_NAME, "Voice only removes the background music with an AI model "
                                   "(the BGM filter).\n\nIt needs a one-time install: PyTorch + BS-RoFormer, "
                                   "about 3.5 GB (uses your NVIDIA GPU if present).\n\nInstall it now?"):
            return
        filt["proc"] = subprocess.Popen(["cmd", "/c", bat], cwd=HERE, creationflags=0x00000010)  # new console
        status_var.set("Installing the BGM filter in a separate window - Voice only unlocks when it finishes.")
        refresh_extract()
        root.after(3000, watch_install)

    def watch_install():
        p_ = filt["proc"]
        if p_ and p_.poll() is None:
            root.after(3000, watch_install)
            return

        def check():
            try:            # check in a fresh interpreter: this one may have cached the failed imports
                ok = subprocess.run([sys.executable, "-c", "import torch, audio_separator"],
                                    capture_output=True, stdin=subprocess.DEVNULL, **_no_window()).returncode == 0
            except Exception:
                ok = False
            q.put(("call", lambda: filter_checked(ok)))
        threading.Thread(target=check, daemon=True).start()

    def filter_checked(ok):
        filt["proc"] = None
        if ok:
            filt["ok"] = True
            ch_ok[0] = True
            for m in [m for m in list(sys.modules) if m.startswith(("torch", "audio_separator", "demucs"))]:
                sys.modules.pop(m, None)
            mode_bar.set_item("voice", text="Voice only")
            mode_bar.set_item("channels", text="Channels")
            ex["mode"] = "voice"
            status_var.set("BGM filter & audio engines installed - Voice only and Channels are ready.")
        else:
            status_var.set("The BGM filter install did not finish - check its window, then click Voice only to retry.")
        refresh_extract()
        persist()

    def flip(k):
        ex[k] = not ex[k]
        refresh_extract()
        persist()

    def extract_menu(e):
        m = tk.Menu(root, **menu_kw)

        def setv(k, v):
            ex[k] = v
            refresh_extract()
            persist()
        if ex["mode"] not in ("video", "slowmo"):
            for f in (yc.FORMATS if yc else ["mp3"]):
                m.add_command(label=f.upper() + ("   ✓" if ex["fmt"] == f else ""), command=lambda f=f: setv("fmt", f))
            m.add_separator()
            for b in (yc.BITRATES if yc else ["192"]):
                m.add_command(label=f"{b} kbps" + ("   ✓" if ex["bitrate"] == b else ""),
                              command=lambda b=b: setv("bitrate", b))
            if ex["mode"] == "voice":
                m.add_separator()
                for k_, lb in (("best", "Filter: BS-RoFormer (best)"), ("fast", "Filter: Demucs (fast)")):
                    m.add_command(label=lb + ("   ✓" if ex["quality"] == k_ else ""), command=lambda k_=k_: setv("quality", k_))
                if yc and yc.roformer_available():
                    m.add_command(label="Extra clean-up (remove ambience)" + ("   ✓" if ex["denoise"] else ""),
                                  command=lambda: flip("denoise"))
            elif ex["mode"] == "channels":
                cs = channelsplit_mod()
                by_p = bool(cs and cs.is_person_preset(ex["ch_preset"]))
                m.add_separator()
                m.add_command(label="Output: Separate files" + ("   ✓" if not ex["ch_multitrack"] else ""),
                              command=lambda: setv("ch_multitrack", False))
                m.add_command(label="Output: Multi-track .mka" + ("   ✓" if ex["ch_multitrack"] else ""),
                              command=lambda: setv("ch_multitrack", True))
                if by_p and not ex["ch_multitrack"]:
                    m.add_command(label="Trim silences (speech only)" + ("   ✓" if ex["ch_trimmed"] else ""),
                                  command=lambda: flip("ch_trimmed"))
            m.add_separator()
        else:
            vm = videomotion_mod()
            if ex["mode"] == "video":
                m.add_command(label="AI Deblur (reduce motion blur)" + ("   ✓" if ex["vid_deblur"] else ""),
                              command=lambda: flip("vid_deblur"))
            if ex["mode"] == "slowmo" or ex["vid_deblur"]:
                if ex["mode"] == "video":
                    m.add_separator()
                dm = vm.DEBLUR_MODELS if vm else {"reds": ("NAFNet-REDS (video, best)",)}
                for k_, vals in dm.items():
                    m.add_command(label="Deblur: " + vals[0] + ("   ✓" if ex["deblur_model"] == k_ else ""),
                                  command=lambda k_=k_: setv("deblur_model", k_))
            if ex["mode"] == "slowmo":
                m.add_separator()
                m.add_command(label="Slow-mo audio: Keep slowed audio" + ("   ✓" if not ex["slow_mute"] else ""),
                              command=lambda: setv("slow_mute", False))
                m.add_command(label="Slow-mo audio: Mute audio" + ("   ✓" if ex["slow_mute"] else ""),
                              command=lambda: setv("slow_mute", True))
            m.add_separator()
            m.add_command(label="Enhance frames (AI restore, slow)" + ("   ✓" if ex["enhance"] else ""),
                          command=lambda: flip("enhance"))
            cz = clearzoom()
            if cz and cz.MODELS:
                m.add_separator()
                for k_, (lb, *_r) in cz.MODELS.items():
                    m.add_command(label="ClearZoom: " + lb + ("   ✓" if ex["zoom_model"] == k_ else ""),
                                  command=lambda k_=k_: setv("zoom_model", k_))
            m.add_separator()
        for p in ("0", "0.2", "0.3", "0.5", "1.0"):
            m.add_command(label=f"Pad clips {p} s" + ("   ✓" if ex["pad"] == p else ""), command=lambda p=p: setv("pad", p))
        popup_above(m, e.widget)

    def pick_folder():
        from tkinter import filedialog
        d = filedialog.askdirectory(initialdir=ex["out_dir"] if os.path.isdir(ex["out_dir"]) else None)
        if d:
            ex["out_dir"] = os.path.normpath(d)
            refresh_extract()
            persist()

    def draw_prog(frac):
        prog.delete("all")
        w = max(prog.winfo_width(), 20)
        h = px(6)
        prog.create_rectangle(0, px(1), w, h - px(1), fill="#3a3a3a", width=0)
        if frac:
            prog.create_rectangle(0, px(1), w * max(0.0, min(1.0, frac)), h - px(1), fill=RED, width=0)

    # =========================================================== AI BGM Studio
    bgm = {"open": False, "busy": False, "proc": None, "wav": None, "sig": None,
           "dur": 0.0, "playing": False, "dir": None, "inst_proc": None}

    def _bgm_active_prompt() -> str:
        txt = bgm_prompt_var.get().strip()
        if txt:
            return txt
        bm = bgmmusic_mod()
        if bm:
            return bm.PRESETS.get(ex["bgm_preset"], bm.PRESETS["stadium"])[1] or bm.PRESETS["stadium"][1]
        return "epic soccer stadium highlight anthem, driving drums, brass fanfare, energetic instrumental, no vocals"

    def _bgm_target_duration() -> float:
        cl_ = [] if use_whole() else list(clips())
        if cl_:
            base = sum(b - a for a, b, _ in cl_) if (len(cl_) > 1 and ex["merge"]) else max(b - a for a, b, _ in cl_)
        else:
            base = float(state["dur"] or 18.0)
        if ex["mode"] == "slowmo":
            sp = max(0.05, min(0.95, float(ex["slow_speed"])))
            base = base / sp
        return max(6.0, min(45.0, round(base, 1)))

    def draw_bgm_prog(frac: float):
        bgm_prog.delete("all")
        w = max(bgm_prog.winfo_width(), 20)
        h = px(5)
        bgm_prog.create_rectangle(0, px(1), w, h - px(1), fill="#333333", width=0)
        if frac > 0:
            bgm_prog.create_rectangle(0, px(1), w * max(0.0, min(1.0, frac)), h - px(1), fill="#38bdf8", width=0)

    def refresh_bgm_chrome():
        bm = bgmmusic_mod()
        plab = bm.PRESETS.get(ex["bgm_preset"], ("Soccer: Stadium Anthem", ""))[0] if bm else "Soccer: Stadium Anthem"
        bgm_preset_chip.text = plab + " ▾"
        paint_chip(bgm_preset_chip, False)
        bgm_model_chip.text = ("Small (Fast)" if ex["bgm_model"] == "small" else "Medium (Best)") + " ▾"
        paint_chip(bgm_model_chip, False)
        if bgm["busy"]:
            bgm_gen_chip.text = "Cancel"
            bgm_gen_chip.colors = ("#5a2020", "#7a2c2c", "white")
        else:
            has_w = bool(bgm["wav"] and os.path.isfile(bgm["wav"]))
            bgm_gen_chip.text = "Regenerate" if has_w else "Generate"
            bgm_gen_chip.colors = (RED, "#cc0029", "white")
        bgm_gen_chip.redraw()
        has_w = bool(bgm["wav"] and os.path.isfile(bgm["wav"]))
        if has_w and not bgm["busy"]:
            bgm_play_chip.text = "Stop" if bgm["playing"] else "Listen"
            paint_accent_chip(bgm_play_chip, bgm["playing"])
            bgm_play_chip.pack(side="left", padx=px(4), after=bgm_gen_chip)
            paint_chip(bgm_save_chip, False)
            bgm_save_chip.pack(side="left", padx=px(4), after=bgm_play_chip)
        else:
            bgm_play_chip.pack_forget()
            bgm_save_chip.pack_forget()
        bgm_use_chip.text = "Include in export ✓" if ex["bgm_on"] else "Include in export"
        paint_accent_chip(bgm_use_chip, ex["bgm_on"])

    def toggle_bgm_panel(show: bool | None = None):
        want = (not bgm["open"]) if show is None else bool(show)
        bgm["open"] = want
        if want:
            if not ex["bgm_on"]:
                ex["bgm_on"] = True
                persist()
            bgm_panel.pack(fill="x", before=ex_sep)
            draw_bgm_prog(1.0 if (bgm["wav"] and os.path.isfile(bgm["wav"])) else 0.0)
        else:
            bgm_panel.pack_forget()
        refresh_extract()

    def bgm_preset_menu(e):
        bm = bgmmusic_mod()
        if not bm:
            return
        m = tk.Menu(root, **menu_kw)

        def pick(k_):
            ex["bgm_preset"] = k_
            if k_ != "custom":
                p_ = bm.PRESETS[k_][1]
                bgm_prompt_var.set(p_)
                ex["bgm_prompt"] = p_
            else:
                bgm_prompt_entry.focus_set()
                bgm_prompt_entry.select_range(0, "end")
            refresh_bgm_chrome()
            persist()
        for k_ in bm.PRESET_ORDER:
            lb = bm.PRESETS[k_][0]
            m.add_command(label=lb + ("   ✓" if ex["bgm_preset"] == k_ else ""), command=lambda k_=k_: pick(k_))
        popup_above(m, e.widget)

    def bgm_model_menu(e):
        bm = bgmmusic_mod()
        if not bm:
            return
        m = tk.Menu(root, **menu_kw)

        def pick(k_):
            ex["bgm_model"] = k_
            refresh_bgm_chrome()
            persist()
        for k_, (lb, _repo) in bm.MODELS.items():
            m.add_command(label=lb + ("   ✓" if ex["bgm_model"] == k_ else ""), command=lambda k_=k_: pick(k_))
        popup_above(m, e.widget)

    def _on_bgm_prompt_edit(_e=None):
        ex["bgm_prompt"] = bgm_prompt_var.get()

    bgm_prompt_entry.bind("<KeyRelease>", _on_bgm_prompt_edit)
    bgm_prompt_entry.bind("<FocusOut>", lambda _e: (_on_bgm_prompt_edit(), persist()))
    bgm_prompt_entry.bind("<Return>", lambda _e: (_on_bgm_prompt_edit(), start_or_cancel_bgm_gen()))
    bgm_prompt_entry.bind("<Escape>", lambda _e: root.focus_set())

    def bgm_engine_ready() -> bool:
        bm = bgmmusic_mod()
        if bm and bm.musicgen_available():
            return True
        if bgm["inst_proc"] and bgm["inst_proc"].poll() is None:
            status_var.set("AI BGM packages are still installing...")
            return False
        if not messagebox.askyesno(
            APP_NAME,
            "AI BGM uses Meta MusicGen Stereo (PyTorch + HuggingFace transformers).\n\n"
            "Install `transformers` into YtubeCatcher's Python environment now?",
        ):
            return False
        exe = sys.executable
        con = os.path.join(os.path.dirname(exe), "python.exe")
        if os.path.basename(exe).lower() == "pythonw.exe" and os.path.isfile(con):
            exe = con
        bgm["inst_proc"] = subprocess.Popen([exe, "-m", "pip", "install", "transformers"],
                                            cwd=HERE, creationflags=0x00000010 if os.name == "nt" else 0)
        status_var.set("Installing transformers for AI BGM - click Generate again when it finishes.")
        return False

    def run_bgm_subprocess(prompt: str, duration: float, model_key: str,
                           progress_cb=lambda f, t: None, store_proc: bool = False) -> str:
        import tempfile
        exe = sys.executable
        con = os.path.join(os.path.dirname(exe), "python.exe")
        if os.path.basename(exe).lower() == "pythonw.exe" and os.path.isfile(con):
            exe = con
        if not bgm["dir"] or not os.path.isdir(bgm["dir"]):
            bgm["dir"] = tempfile.mkdtemp(prefix="ytc_bgm_")
        dst_wav = os.path.join(bgm["dir"], f"ai_bgm_{int(time.time() * 1000) % 1000000}.wav")
        args = [exe, os.path.join(HERE, "bgmmusic.py"), "--dst", dst_wav,
                "--preset", ex["bgm_preset"], "--prompt", prompt,
                "--duration", f"{float(duration):.2f}", "--model", model_key]
        p_ = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                              text=True, encoding="utf-8", errors="replace", **_no_window())
        if store_proc:
            bgm["proc"] = p_
        tail = []
        for line in p_.stdout:
            line = line.rstrip()
            if line.startswith("P "):
                f_, _, txt = line[2:].partition(" ")
                try:
                    progress_cb(float(f_), txt)
                except ValueError:
                    pass
            elif line.startswith("L "):
                q.put(("xlog", line[2:]))
            elif line:
                tail = (tail + [line])[-20:]
        rc = p_.wait()
        if store_proc and bgm["proc"] is p_:
            bgm["proc"] = None
        if rc != 0:
            raise RuntimeError("AI BGM generation failed: " + "\n".join(tail)[-500:])
        return dst_wav

    def stop_bgm_listen():
        if bgm["playing"]:
            bgm["playing"] = False
            if os.name == "nt":
                try:
                    import winsound
                    winsound.PlaySound(None, winsound.SND_PURGE)
                except Exception:
                    pass
            refresh_bgm_chrome()

    def toggle_bgm_listen():
        if bgm["playing"]:
            stop_bgm_listen()
            return
        w_ = bgm.get("wav")
        if not w_ or not os.path.isfile(w_):
            bgm_status_var.set("Click Generate first to create an AI BGM track.")
            return
        if os.name == "nt":
            try:
                import winsound
                winsound.PlaySound(w_, winsound.SND_FILENAME | winsound.SND_ASYNC)
                bgm["playing"] = True
                refresh_bgm_chrome()
                bgm_status_var.set(f"Playing AI BGM ({bgm['dur']:.1f}s) — click Stop to silence.")
                # Auto-reset Listen button after track duration finishes
                dur_ms = int((bgm["dur"] or 15.0) * 1000) + 400
                cur_wav = w_

                def _auto_done():
                    if bgm["playing"] and bgm.get("wav") == cur_wav:
                        bgm["playing"] = False
                        refresh_bgm_chrome()
                root.after(dur_ms, _auto_done)
            except Exception as ex_:  # noqa: BLE001
                bgm_status_var.set(f"Preview playback failed: {ex_}")

    def save_bgm_wav():
        w_ = bgm.get("wav")
        if not w_ or not os.path.isfile(w_):
            return
        os.makedirs(ex["out_dir"], exist_ok=True)
        base_ = safe_name((state["title"] or "soccer") + f" - AI BGM ({ex['bgm_preset']})")
        dst = os.path.join(ex["out_dir"], base_ + ".wav")
        n_ = 2
        while os.path.exists(dst):
            dst = os.path.join(ex["out_dir"], f"{base_} ({n_}).wav")
            n_ += 1
        shutil.copy2(w_, dst)
        add_output_row(dst)
        bgm_status_var.set(f"Saved AI BGM: {os.path.basename(dst)}")

    def start_or_cancel_bgm_gen():
        if bgm["busy"]:
            p_ = bgm.get("proc")
            if p_ and p_.poll() is None:
                try:
                    p_.terminate()
                except Exception:
                    pass
            bgm["busy"] = False
            draw_bgm_prog(0.0)
            bgm_status_var.set("AI BGM generation cancelled.")
            refresh_bgm_chrome()
            return
        if not bgm_engine_ready():
            return
        stop_bgm_listen()
        prompt = _bgm_active_prompt()
        ex["bgm_prompt"] = prompt
        ex["bgm_on"] = True
        dur = _bgm_target_duration()
        model_k = ex["bgm_model"]
        bgm["busy"] = True
        draw_bgm_prog(0.03)
        bgm_status_var.set(f"Generating {dur:.0f}s stereo AI soccer BGM...")
        refresh_extract()
        persist()

        def worker():
            try:
                wav = run_bgm_subprocess(
                    prompt, dur, model_k,
                    progress_cb=lambda f_, t_: q.put(("call", lambda f_=f_, t_=t_: (draw_bgm_prog(f_), bgm_status_var.set(t_)))),
                    store_proc=True,
                )

                def _done():
                    bgm["busy"] = False
                    bgm["wav"] = wav
                    bgm["sig"] = (prompt, model_k)
                    bgm["dur"] = dur
                    draw_bgm_prog(1.0)
                    bgm_status_var.set(f"Ready — {dur:.1f}s stereo AI BGM (click Listen or Extract).")
                    refresh_extract()
                q.put(("call", _done))
            except Exception as err_:  # noqa: BLE001
                msg = str(err_)

                def _fail():
                    if bgm["busy"]:
                        bgm["busy"] = False
                        draw_bgm_prog(0.0)
                        bgm_status_var.set(msg[-220:])
                        refresh_extract()
                q.put(("call", _fail))
        threading.Thread(target=worker, daemon=True).start()

    def cleanup_bgm():
        stop_bgm_listen()
        p_ = bgm.get("proc")
        if p_ and p_.poll() is None:
            try:
                p_.kill()
            except Exception:
                pass
        d_ = bgm.get("dir")
        if d_ and os.path.isdir(d_):
            shutil.rmtree(d_, ignore_errors=True)
            bgm["dir"] = None

    def _custom_mix_for_range(a: float | None, b: float | None):
        """Return (res, volumes, mutes, solos) if a non-bypassed custom split mix exists for [a, b] or whole video."""
        if a is not None and b is not None:
            d = clip_exp["data"].get(clip_key(a, b))
            if d and d.get("res") and not d.get("bypass"):
                return d["res"], list(d["volumes"]), list(d["mutes"]), list(d["solos"])
            r_ = mix.get("res")
            if r_ and not mix.get("bypass") and r_.get("clipped"):
                if abs(float(r_["t0"]) - float(a)) < 0.08 and abs(float(r_["t1"]) - float(b)) < 0.08:
                    return r_, list(mix["volumes"]), list(mix["mutes"]), list(mix["solos"])
            return None
        r_ = mix.get("res")
        if r_ and not mix.get("bypass") and not r_.get("clipped"):
            return r_, list(mix["volumes"]), list(mix["mutes"]), list(mix["solos"])
        return None

    def _has_active_custom_mix() -> bool:
        cl_ = [] if use_whole() else list(clips())
        if not cl_:
            return _custom_mix_for_range(None, None) is not None
        return any(_custom_mix_for_range(a, b) is not None for a, b, _ in cl_)

    def _mux_wav_onto_mp4(video_mp4: str, audio_wav: str, dst_mp4: str, ff: str, speed: float = 1.0) -> str:
        vm = videomotion_mod()
        af = (vm.combine_audio_args([], speed=speed, mute=False) if vm and speed < 0.999 else [])
        r = subprocess.run([
            ff, "-v", "error", "-y",
            "-i", video_mp4, "-i", audio_wav,
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "copy", *af, "-c:a", "aac", "-b:a", "192k",
            "-shortest", "-movflags", "+faststart", dst_mp4,
        ], stdin=subprocess.DEVNULL, capture_output=True, **_no_window())
        if r.returncode != 0:
            raise RuntimeError("Audio mux failed: " + r.stderr.decode(errors="replace")[-300:])
        return dst_mp4

    def extract():
        if busy[0]:
            status_var.set("An extraction is already running.")
            return
        if not yc:
            messagebox.showerror(APP_NAME, "ytubecatcher.py is missing next to this file")
            return
        if not state["url"]:
            status_var.set("Play a video first, mark clips (I / O), then Extract.")
            return
        cl = [] if use_whole() else list(clips())
        timeline = [(None, fmt_precise(a), fmt_precise(b)) for a, b, _ in cl] or None
        try:
            pad = float(ex["pad"])
        except ValueError:
            pad = 0.0
        mode = ex["mode"]
        is_vid = mode in ("video", "slowmo")
        slow_on = mode == "slowmo"
        slow_speed = max(0.05, min(0.95, float(ex["slow_speed"]))) if slow_on else 1.0
        deblur_on = (ex["deblur"] if slow_on else ex["vid_deblur"]) if is_vid else False
        rife_on = slow_on and bool(ex["rife"])
        mute_slow = slow_on and bool(ex["slow_mute"])
        zoom_on = is_vid and ex["zoom"] and bool(zoom_keys())
        enhance = is_vid and ex["enhance"]
        need_gpu = zoom_on or enhance or deblur_on or slow_on
        bgm_on = is_vid and bool(ex["bgm_on"])
        if need_gpu and not zoom_engine_ready():
            return
        if bgm_on and not bgm_engine_ready():
            return
        if mode == "channels" and not channels_engine_ready(ex["ch_preset"]):
            return
        bgm_prompt_snap = _bgm_active_prompt() if bgm_on else ""
        bgm_model_snap = ex["bgm_model"]
        bgm_vol_snap = int(ex["bgm_vol"])
        bgm_orig_snap = int(ex["bgm_orig_vol"])
        vid_suffix = (f" ({slow_speed:g}x slow-mo)" if slow_on else (" (deblur)" if deblur_on else ""))
        # Snapshot any ready custom channel mixes (expanded clip or Channel Mixer) for Video / Slow-Mo / Audio export!
        clip_mixes = {}
        whole_mix = None
        if (is_vid and not mute_slow) or mode == "audio":
            if cl:
                for ci_, (ca_, cb_, _) in enumerate(cl):
                    cm_ = _custom_mix_for_range(ca_, cb_)
                    if cm_ is not None:
                        clip_mixes[ci_] = cm_
            else:
                whole_mix = _custom_mix_for_range(None, None)
        has_cmix = bool(clip_mixes or whole_mix)
        common = dict(out_dir=ex["out_dir"], combine=len(cl) > 1 and ex["merge"], gap=0.5,
                      timeline=timeline, clip_volumes=[level for _, _, level in cl],
                      pad=(0.0 if has_cmix else pad) if cl else 0.0, **cookie_settings(),
                      log=lambda m: q.put(("xlog", m)),
                      progress=lambda p, t: q.put(("xprog", (p, t))))
        if need_gpu:
            common["transform"] = zoom_transform([list(k_) for k_ in zoom_keys()] if zoom_on else [],
                                                 ex["zoom_model"], enhance,
                                                 deblur=deblur_on, deblur_model=ex["deblur_model"],
                                                 speed=slow_speed, rife=rife_on, mute_audio=mute_slow)
        busy[0] = True
        go_chip.text = "Working..."
        go_chip.colors = ("#5a5a5a", "#5a5a5a", "white")
        go_chip.redraw()
        draw_prog(0.01)
        what = (f"{len(cl)} clip{'s' if len(cl) != 1 else ''}"
                + ("" if len(cl) < 2 else " -> 1 file" if ex["merge"] else " -> separate files")
                if cl else "the whole video") + (" with custom mix" if has_cmix else "") + (
                f" + Slow-Mo {slow_speed:g}x" if slow_on else "") + (
                " + AI Deblur" if deblur_on else "") + (
                " + Smooth AI" if rife_on else "") + (
                " + AI BGM" if bgm_on else "") + (
                " + ClearZoom" if zoom_on else "") + (" + Enhance" if enhance else "")
        prog_var.set(f"Starting - {what}...")
        url = state["url"]
        stem_title = state["title"] or os.path.splitext(os.path.basename(url or "video"))[0]
        artist = (state.get("meta") or {}).get("channel") or ""
        src_vid = url
        vid_hdrs = {}
        if not os.path.isfile(src_vid):
            st_ = state.get("stream") or {}
            src_vid = st_.get("video") or ""
            if src_vid and not str(src_vid).startswith("http://127.0.0.1:"):
                vid_hdrs = dict(st_.get("headers") or {})
        ff_exe = yc.find_ffmpeg() if yc else shutil.which("ffmpeg")
        cs_mod = channelsplit_mod()

        def work():
            try:
                os.makedirs(ex["out_dir"], exist_ok=True)
                p_cb = lambda p, t: q.put(("xprog", (p, t)))  # noqa: E731

                def _apply_ai_bgm(files):
                    if not (bgm_on and files and ff_exe):
                        return files
                    bm = bgmmusic_mod()
                    if not bm:
                        return files
                    max_dur = 10.0
                    for fp in files:
                        d_, _ = bm._probe_video(ff_exe, fp)
                        if d_ > max_dur:
                            max_dur = d_
                    want_sig = (bgm_prompt_snap, bgm_model_snap)
                    wav_p = bgm.get("wav") if (bgm.get("wav") and os.path.isfile(bgm["wav"]) and bgm.get("sig") == want_sig) else None
                    if not wav_p:
                        p_cb(80, "Composing AI soccer BGM...")
                        gen_dur = min(max(max_dur, 6.0), 45.0)
                        wav_p = run_bgm_subprocess(
                            bgm_prompt_snap, gen_dur, bgm_model_snap,
                            progress_cb=lambda f_, t_: p_cb(80 + 14 * f_, t_),
                        )
                        bgm["wav"] = wav_p
                        bgm["sig"] = want_sig
                        bgm["dur"] = gen_dur
                        q.put(("call", refresh_extract))
                    for idx_, fp in enumerate(files):
                        p_cb(95, f"Mixing AI BGM onto video {idx_ + 1}/{len(files)}...")
                        tmp_b = fp + ".bgm.mp4"
                        bm.mix_bgm_onto_video(fp, wav_p, tmp_b, ff_exe,
                                              music_vol=bgm_vol_snap, orig_vol=bgm_orig_snap)
                        os.replace(tmp_b, fp)
                    return files

                # Custom mixed sound + Video / Audio export path!
                if has_cmix and cs_mod:
                    # 1. Whole video with custom mix
                    if whole_mix is not None:
                        res_, vols_, mutes_, solos_ = whole_mix
                        gains_ = cs_mod.effective_gains(vols_, mutes_, solos_)
                        if mode == "audio":
                            files = [cs_mod.export_custom_mix(res_, gains_, ex["out_dir"], stem_title,
                                                              ex["fmt"], ex["bitrate"], ffmpeg=ff_exe,
                                                              artist=artist, progress=p_cb)]
                        elif not need_gpu and src_vid:
                            files = [cs_mod.export_video_with_mix(res_, gains_, src_vid, ex["out_dir"],
                                                                  stem_title, ffmpeg=ff_exe,
                                                                  headers=vid_hdrs, progress=p_cb)]
                        else:
                            files = yc.dump_video([url], resolution=ex["res"], suffix=vid_suffix, **common)
                            if files and ff_exe:
                                p_cb(90, "Muxing custom audio mix onto video...")
                                tw = os.path.join(res_["dir"], "_extract_mix.wav")
                                cs_mod.render_custom_mix_wav(res_, gains_, tw)
                                tmp_m = files[0] + ".mix.mp4"
                                _mux_wav_onto_mp4(files[0], tw, tmp_m, ff_exe, speed=slow_speed)
                                os.replace(tmp_m, files[0])
                        q.put(("xdone", _apply_ai_bgm(files)))
                        return

                    # 2. Single clip with custom mix
                    if len(cl) == 1 and 0 in clip_mixes:
                        ca_, cb_, _ = cl[0]
                        res_, vols_, mutes_, solos_ = clip_mixes[0]
                        gains_ = cs_mod.effective_gains(vols_, mutes_, solos_)
                        tag_ = f" [{fmt_time(ca_).replace(':', '-')}_{fmt_time(cb_).replace(':', '-')}]"
                        if mode == "audio":
                            files = [cs_mod.export_custom_mix(res_, gains_, ex["out_dir"], stem_title,
                                                              ex["fmt"], ex["bitrate"], tag=tag_,
                                                              ffmpeg=ff_exe, artist=artist, progress=p_cb)]
                        elif not need_gpu and src_vid:
                            files = [cs_mod.export_video_with_mix(res_, gains_, src_vid, ex["out_dir"],
                                                                  stem_title, tag=tag_, ffmpeg=ff_exe,
                                                                  headers=vid_hdrs, progress=p_cb)]
                        else:
                            files = yc.dump_video([url], resolution=ex["res"], suffix=vid_suffix, **common)
                            if files and ff_exe:
                                p_cb(90, "Muxing custom audio mix onto clip video...")
                                tw = os.path.join(res_["dir"], "_extract_mix.wav")
                                cs_mod.render_custom_mix_wav(res_, gains_, tw)
                                tmp_m = files[0] + ".mix.mp4"
                                _mux_wav_onto_mp4(files[0], tw, tmp_m, ff_exe, speed=slow_speed)
                                os.replace(tmp_m, files[0])
                        q.put(("xdone", _apply_ai_bgm(files)))
                        return

                    # 3. Multiple clips where 1+ clips have custom mixes
                    if len(cl) > 1:
                        import tempfile
                        tmp_mc = tempfile.mkdtemp(prefix="ytc_mc_")
                        per_files = []
                        try:
                            for ci_, (ca_, cb_, clvl_) in enumerate(cl):
                                frac0 = ci_ / len(cl)
                                p_cb(frac0 + 0.05, f"Exporting clip {ci_ + 1}/{len(cl)}...")
                                tag_ = f" [{fmt_time(ca_).replace(':', '-')}_{fmt_time(cb_).replace(':', '-')}]"
                                dst_d = tmp_mc if ex["merge"] else ex["out_dir"]
                                if ci_ in clip_mixes:
                                    res_, vols_, mutes_, solos_ = clip_mixes[ci_]
                                    gains_ = cs_mod.effective_gains(vols_, mutes_, solos_)
                                    if mode == "audio":
                                        f_ = cs_mod.export_custom_mix(res_, gains_, dst_d, stem_title,
                                                                      "wav" if ex["merge"] else ex["fmt"],
                                                                      ex["bitrate"], tag=tag_, ffmpeg=ff_exe,
                                                                      artist=artist)
                                        per_files.append(f_)
                                    elif not need_gpu and src_vid:
                                        f_ = cs_mod.export_video_with_mix(res_, gains_, src_vid, dst_d,
                                                                          stem_title, tag=tag_, ffmpeg=ff_exe,
                                                                          headers=vid_hdrs)
                                        per_files.append(f_)
                                    else:
                                        kw1 = {**common, "out_dir": dst_d, "combine": False,
                                               "timeline": [(None, fmt_precise(ca_), fmt_precise(cb_))],
                                               "clip_volumes": [clvl_], "pad": 0.0}
                                        fs1 = yc.dump_video([url], resolution=ex["res"], suffix=vid_suffix, **kw1)
                                        if fs1 and ff_exe:
                                            tw = os.path.join(res_["dir"], f"_extract_mix_{ci_}.wav")
                                            cs_mod.render_custom_mix_wav(res_, gains_, tw)
                                            tm = fs1[0] + ".mix.mp4"
                                            _mux_wav_onto_mp4(fs1[0], tw, tm, ff_exe, speed=slow_speed)
                                            os.replace(tm, fs1[0])
                                            per_files.append(fs1[0])
                                else:
                                    kw1 = {**common, "out_dir": dst_d, "combine": False,
                                           "timeline": [(None, fmt_precise(ca_), fmt_precise(cb_))],
                                           "clip_volumes": [clvl_], "pad": 0.0}
                                    if is_vid:
                                        per_files.extend(yc.dump_video([url], resolution=ex["res"], suffix=vid_suffix, **kw1))
                                    else:
                                        per_files.extend(yc.dump_audio([url], fmt="wav" if ex["merge"] else ex["fmt"],
                                                                       bitrate=ex["bitrate"], **kw1))
                            if ex["merge"] and len(per_files) > 1 and ff_exe:
                                p_cb(0.90, "Joining clips into 1 file...")
                                lst_f = os.path.join(tmp_mc, "concat.txt")
                                with open(lst_f, "w", encoding="utf-8") as fh:
                                    for pf in per_files:
                                        ep = pf.replace("\\", "/").replace("'", "'\\''")
                                        fh.write(f"file '{ep}'\n")
                                base_ = safe_name(stem_title)
                                ext_ = "mp4" if is_vid else ex["fmt"]
                                dst_m = cs_mod._unique_path(os.path.join(ex["out_dir"], f"{base_} (custom mix){vid_suffix}.{ext_}"))
                                if is_vid:
                                    c_cmd = [ff_exe, "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst_f,
                                             "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
                                             "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", dst_m]
                                else:
                                    c_cmd = [ff_exe, "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst_f,
                                             *cs_mod._codec_args(ex["fmt"], ex["bitrate"]), dst_m]
                                r_c = subprocess.run(c_cmd, stdin=subprocess.DEVNULL, capture_output=True, **_no_window())
                                if r_c.returncode != 0:
                                    raise RuntimeError("Merge failed: " + r_c.stderr.decode(errors="replace")[-300:])
                                files = [dst_m]
                            else:
                                files = per_files
                            q.put(("xdone", _apply_ai_bgm(files)))
                            return
                        finally:
                            shutil.rmtree(tmp_mc, ignore_errors=True)

                def run(kw):
                    if is_vid:
                        return yc.dump_video([url], resolution=ex["res"], suffix=vid_suffix, **kw)
                    if mode == "channels":
                        return yc.dump_channels([url], preset=ex["ch_preset"], fmt=ex["fmt"],
                                                bitrate=ex["bitrate"], multitrack=ex["ch_multitrack"],
                                                num_speakers=ex["ch_speakers"], trimmed=ex["ch_trimmed"], **kw)
                    return yc.dump_audio([url], fmt=ex["fmt"], bitrate=ex["bitrate"],
                                         voice_only=(mode == "voice"), quality=ex["quality"],
                                         denoise=ex["denoise"] and mode == "voice" and yc.roformer_available(),
                                         **kw)
                try:
                    files = run(common)
                except Exception as e1:  # noqa: BLE001
                    if not ((common.get("cookies_file") or common.get("cookies_browser"))
                            and yc.is_no_formats_error(str(e1))):
                        raise
                    q.put(("xlog", "signed-in download found no formats (needs Deno) - retrying signed out"))
                    files = run({**common, "cookies_file": None, "cookies_browser": None})
                q.put(("xdone", _apply_ai_bgm(files)))
            except Exception as ex_:  # noqa: BLE001
                q.put(("xerr", yc.explain_cookie_error(str(ex_))))
        threading.Thread(target=work, daemon=True).start()

    def extract_finished(files=None, err=None):
        busy[0] = False
        go_chip.text = "Extract"
        go_chip.colors = (RED, "#cc0029", "white")
        go_chip.redraw()
        if err:
            draw_prog(0)
            prog_var.set("Failed")
            status_var.set("Extract failed: " + err[-400:])
            return
        draw_prog(1.0)
        prog_var.set(f"Done - {len(files)} file{'s' if len(files) != 1 else ''}")
        for f in files[-12:]:
            add_output_row(f)
        status_var.set("Saved to " + ex["out_dir"])

    def add_output_row(f, kind="file"):
        r = tk.Frame(outs, bg=SURF)
        r.pack(fill="x", pady=1)
        icon_label(r, "camera" if kind == "shot" else "check", px(16), CLIP, SURF).pack(side="left",
                                                                                     padx=(px(2), 0))
        name = os.path.basename(f)
        lb = tk.Label(r, text=name, bg=SURF, fg=TXT, font=F(9, False, name), anchor="w", cursor="hand2")
        lb.pack(side="left", padx=px(6))
        if kind == "shot":
            Tooltip(lb, "Click to open the picture")
            lb.bind("<Button-1>", lambda e, f=f: open_path(f))
        else:
            Tooltip(lb, "Click to preview in the player")
            lb.bind("<Button-1>", lambda e, f=f: play(f))
        icon_button(r, "folder", lambda f=f: show_in_folder(f), size=28, bg=SURF, hover=SURF2,
                    tip="Show in folder").pack(side="left")
        kids = outs.winfo_children()
        for w in kids[:-10]:                         # keep the list short
            w.destroy()

    # =========================================================== channel mixer (live multi-source)
    BASE_AF = f"scaletempo2=min-speed={SPEED_MIN:g}:max-speed={SPEED_MAX:g}"
    mix = {"open": False, "busy": False, "cancel": False, "gen": 0, "scope": "clip",
           "res": None, "volumes": [], "mutes": [], "solos": [], "bypass": False,
           "aid": None, "orig_aid": None, "active_track": "orig",
           "tmp_dirs": [], "apply_job": None, "strip_redraws": []}

    def draw_mix_prog(frac):
        mix_prog.delete("all")
        w = max(mix_prog.winfo_width(), 20)
        h = px(5)
        mix_prog.create_rectangle(0, px(1), w, h - px(1), fill="#333333", width=0)
        if frac:
            mix_prog.create_rectangle(0, px(1), w * max(0.0, min(1.0, frac)), h - px(1), fill="#38bdf8", width=0)

    def channels_engine_ready(preset: str) -> bool:
        cs = channelsplit_mod()
        if not cs:
            status_var.set("channelsplit.py is missing next to this file.")
            return False
        ok, reason = cs.preset_available(preset)
        if ok:
            ch_ok[0] = True
            return True
        if "onnxruntime" in reason or "Demucs" in reason or "BS-RoFormer" in reason:
            install_filter()
            return False
        if not cs.torch_available():
            return zoom_engine_ready()
        status_var.set(reason)
        return False

    def mix_clip_range():
        """Return (t0, t1, clip_index) when splitting a clip, else (None, None, None) for whole video."""
        cl = clips()
        if mix["scope"] == "clip" and cl:
            idx = state["sel"] if (state["sel"] is not None and 0 <= state["sel"] < len(cl)) else len(cl) - 1
            a, b, _ = cl[idx]
            return float(a), float(b), idx
        return None, None, None

    def refresh_mixer_chrome():
        cs = channelsplit_mod()
        pmeta = cs.PRESETS.get(ex["ch_preset"], {}) if cs else {}
        mix_preset_chip.text = (pmeta.get("label") or ex["ch_preset"]) + "  ▾"
        paint_chip(mix_preset_chip, False)
        if cs and cs.is_person_preset(ex["ch_preset"]):
            mix_spk_chip.text = ("People: Auto" if not ex["ch_speakers"] else f"People: {ex['ch_speakers']}") + "  ▾"
            paint_chip(mix_spk_chip, False)
            mix_spk_chip.pack(side="left", padx=px(2), before=mix_scope_chip)
        else:
            mix_spk_chip.pack_forget()
        a, b, cidx = mix_clip_range()
        if a is not None:
            mix_scope_chip.text = f"Clip {cidx + 1}  ({fmt_time(a)}–{fmt_time(b)})"
            mix_scope_chip.colors = ("#1f3328", "#2b4738", "#86efac")
        else:
            mix_scope_chip.text = "Whole video"
            mix_scope_chip.colors = (SURF2, "#3f3f3f", TXT)
        mix_scope_chip.redraw()
        if mix["busy"]:
            mix_split_chip.text = "Cancel"
            mix_split_chip.colors = ("#5a2020", "#7a2c2c", "white")
            mix_lock_chip.pack_forget()
        else:
            mix_split_chip.text = "Re-split" if mix["res"] else "Split"
            mix_split_chip.colors = (RED, "#cc0029", "white")
            mix_lock_chip.pack(side="left", padx=px(2), after=mix_split_chip)
            cl = clips()
            if cl:
                lc_idx = state["sel"] if (state["sel"] is not None and 0 <= state["sel"] < len(cl)) else len(cl) - 1
                mix_lock_chip.text = f"Lock voice (Clip {lc_idx + 1})"
                mix_lock_chip.colors = ("#163042", "#1e4259", "#7dd3fc")
            else:
                mix_lock_chip.text = "Lock voice"
                mix_lock_chip.colors = (SURF2, "#3f3f3f", SUB)
            mix_lock_chip.redraw()
        mix_split_chip.redraw()
        if mix["res"] and not mix["busy"]:
            mix_bypass_chip.pack(side="left", padx=px(4))
            mix_reset_chip.pack(side="left", padx=px(2))
            mix_bypass_chip.colors = ("#263850", "#30486a", "#cfe3ff") if mix["bypass"] else (SURF2, "#3f3f3f", TXT)
            mix_bypass_chip.text = "Original  (ON)" if mix["bypass"] else "Original"
            mix_bypass_chip.redraw()
            paint_chip(mix_reset_chip, False)
            mix_exp_bar.pack(fill="x", padx=px(14), pady=(px(4), px(10)))
            if mix["res"].get("has_persons"):
                mix_save_trim_chip.pack(side="left", padx=px(4), before=mix_save_mix_chip)
            else:
                mix_save_trim_chip.pack_forget()
            has_vid = bool(getp("width"))
            if has_vid:
                mix_save_vid_chip.pack(side="left", padx=px(4), before=mix_save_mka_chip)
            else:
                mix_save_vid_chip.pack_forget()
        else:
            mix_bypass_chip.pack_forget()
            mix_reset_chip.pack_forget()
            mix_exp_bar.pack_forget()
        mix_btn.set_active(mix["open"] or bool(mix["res"]), "#38bdf8", "#152b38")

    def toggle_mixer(on: bool | None = None):
        want = (not mix["open"]) if on is None else bool(on)
        mix["open"] = want
        if want:
            mix_panel.pack(fill="x", before=ex_sep)
            draw_mix_prog(1.0 if mix["res"] else 0.0)
        else:
            mix_panel.pack_forget()
        refresh_extract()

    def mix_preset_menu(e):
        cs = channelsplit_mod()
        if not cs:
            return
        m = tk.Menu(root, **menu_kw)

        def pick(pk):
            ex["ch_preset"] = pk
            refresh_extract()
            persist()

        for i_p, pk in enumerate(cs.PRESET_ORDER):
            if i_p == 2:
                m.add_separator()
            meta = cs.PRESETS[pk]
            ok, _ = cs.preset_available(pk)
            lbl = meta["label"] + ("   ✓" if ex["ch_preset"] == pk else "") + ("" if ok else "  (install needed)")
            m.add_command(label=lbl, command=lambda pk=pk: pick(pk))
        popup_above(m, e.widget)

    def mix_speakers_menu(e):
        m = tk.Menu(root, **menu_kw)

        def pick(n):
            ex["ch_speakers"] = n
            refresh_extract()
            persist()

        m.add_command(label="Auto-detect" + ("   ✓" if not ex["ch_speakers"] else ""), command=lambda: pick(None))
        m.add_separator()
        for n in range(2, 9):
            m.add_command(label=f"{n} people" + ("   ✓" if ex["ch_speakers"] == n else ""),
                          command=lambda n=n: pick(n))
        popup_above(m, e.widget)

    def toggle_mix_scope():
        if not clips():
            mix["scope"] = "whole"
            status_var.set("Mark a clip with I / O to split just one section, or click Split for the whole video.")
        else:
            mix["scope"] = "whole" if mix["scope"] == "clip" else "clip"
        refresh_mixer_chrome()

    def _restore_original_audio():
        if not player:
            return
        try:
            player["af"] = BASE_AF
            player["audio-delay"] = 0.0
            if mix["orig_aid"] is not None:
                player["aid"] = mix["orig_aid"]
        except Exception:
            pass
        mix["active_track"] = "orig"

    def _apply_mixer_now():
        mix["apply_job"] = None
        res = mix["res"]
        cs = channelsplit_mod()
        if not player or not res or not cs or mix["aid"] is None:
            return
        if mix["bypass"]:
            _restore_original_audio()
            return
        padded = bool(res.get("mix_padded"))
        has_vid = bool(getp("width"))
        pos = getp("time_pos")
        if res["clipped"] and (padded or has_vid) and pos is not None:
            if pos < res["t0"] - 0.15 or pos > res["t1"] + 0.15:
                if mix["active_track"] != "orig":
                    _restore_original_audio()
                return
        gains = cs.effective_gains(mix["volumes"], mix["mutes"], mix["solos"])
        pan = cs.build_mpv_pan_filter(gains)
        try:
            need_delay = 0.0 if padded else (float(res["t0"]) if (res["clipped"] and has_vid) else 0.0)
            if mix["active_track"] != "channels" or getp("aid") != mix["aid"]:
                player["audio-delay"] = need_delay
                player["aid"] = mix["aid"]
                mix["active_track"] = "channels"
            player["af"] = f"{pan},{BASE_AF}"
        except Exception as ex_:  # noqa: BLE001
            status_var.set(f"Mixer audio update failed: {ex_}")

    def apply_mixer_audio(immediate: bool = False):
        if mix["apply_job"] is not None:
            try:
                root.after_cancel(mix["apply_job"])
            except Exception:
                pass
            mix["apply_job"] = None
        if immediate:
            _apply_mixer_now()
        else:
            mix["apply_job"] = root.after(35, _apply_mixer_now)

    def sync_mixer_range():
        """Keep clip-scoped Channel Mixer synced: original audio outside [t0, t1], separated mix inside."""
        res = mix["res"]
        if not player or not res or mix["bypass"] or mix["aid"] is None or not res["clipped"]:
            return
        if not res.get("mix_padded") and not getp("width"):
            return
        pos = getp("time_pos")
        if pos is None:
            return
        inside = (res["t0"] - 0.15) <= pos <= (res["t1"] + 0.15)
        if inside and mix["active_track"] != "channels":
            _apply_mixer_now()
        elif not inside and mix["active_track"] != "orig":
            _restore_original_audio()

    def _redraw_all_mix_strips():
        for fn in list(mix["strip_redraws"]):
            try:
                fn()
            except Exception:
                pass
        for ui in list(clip_exp["ui"].values()):
            for fn in list(ui.get("redraws") or []):
                try:
                    fn()
                except Exception:
                    pass

    def toggle_mix_bypass():
        if not mix["res"]:
            return
        mix["bypass"] = not mix["bypass"]
        for d_ in clip_exp["data"].values():
            if d_.get("res") is mix["res"]:
                d_["bypass"] = mix["bypass"]
        apply_mixer_audio(immediate=True)
        refresh_mixer_chrome()
        draw_seek()
        _redraw_all_mix_strips()

    def reset_mix_levels():
        if not mix["res"]:
            return
        n = len(mix["res"]["channels"])
        mix["volumes"][:] = [100.0] * n
        mix["mutes"][:] = [False] * n
        mix["solos"][:] = [False] * n
        mix["bypass"] = False
        for d_ in clip_exp["data"].values():
            if d_.get("res") is mix["res"]:
                d_["bypass"] = False
        apply_mixer_audio(immediate=True)
        refresh_mixer_chrome()
        draw_seek()
        _redraw_all_mix_strips()

    def reset_mixer(cleanup: bool = False):
        mix["gen"] += 1
        mix["cancel"] = True
        mix["busy"] = False
        for d_ in list(clip_exp["data"].values()):
            if d_.get("busy"):
                d_["cancel"] = True
                d_["gen"] += 1
        clip_exp["open"].clear()
        clip_exp["data"].clear()
        clip_exp["ui"].clear()
        if mix["apply_job"] is not None:
            try:
                root.after_cancel(mix["apply_job"])
            except Exception:
                pass
            mix["apply_job"] = None
        if player and mix["aid"] is not None:
            _restore_original_audio()
            try:
                player.command("audio-remove", mix["aid"])
            except Exception:
                pass
        mix["aid"] = None
        mix["orig_aid"] = None
        mix["res"] = None
        mix["volumes"] = []
        mix["mutes"] = []
        mix["solos"] = []
        mix["bypass"] = False
        mix["active_track"] = "orig"
        mix["strip_redraws"] = []
        for w in mix_rows.winfo_children():
            w.destroy()
        draw_mix_prog(0.0)
        mix_status_var.set("Click Split for AI per-person + sound separation, or mark 2–5 s with I / O and click Lock voice.")
        if cleanup and mix["tmp_dirs"]:
            for d_ in list(mix["tmp_dirs"]):
                shutil.rmtree(d_, ignore_errors=True)
            mix["tmp_dirs"].clear()
        refresh_mixer_chrome()
        draw_seek()

    def _play_channel(i: int, loop_range: tuple[float, float] | None = None):
        """Solo & immediately play channel `i` (Person 1..8, Background Sound, or any stem)."""
        res = mix["res"]
        if not res or i < 0 or i >= len(res["channels"]) or not player:
            return
        n = len(res["channels"])
        already_solo = (sum(1 for s in mix["solos"] if s) == 1 and i < len(mix["solos"])
                        and mix["solos"][i] and not mix["bypass"])
        mix["solos"][:] = [j == i for j in range(n)]
        mix["mutes"][i] = False
        if mix["volumes"][i] < 1.0:
            mix["volumes"][i] = 100.0
        mix["bypass"] = False
        for d_ in clip_exp["data"].values():
            if d_.get("res") is res:
                d_["bypass"] = False
        if loop_range is not None:
            la, lb = loop_range
            setp("ab_loop_a", la)
            setp("ab_loop_b", lb)
            state["loop"] = (la, lb)
        ch = res["channels"][i]
        segs = ch.get("segments") or []
        t0_r = float(res.get("t0", 0.0))
        t1_r = float(res.get("t1", t0_r + float(res.get("duration", 0.0))))
        if segs:
            cur = ch.get("_jump_idx", -1)
            if not already_solo or cur < 0:
                best_t = ch.get("best_time", segs[0][0])
                nxt = min(range(len(segs)), key=lambda j: abs(segs[j][0] - best_t))
            else:
                nxt = (cur + 1) % len(segs)
            ch["_jump_idx"] = nxt
            t_abs = t0_r + float(segs[nxt][0])
            abs_seek(t_abs)
            extra = f" · turn {nxt + 1}/{len(segs)} at {fmt_time(t_abs)}"
        else:
            pos = getp("time_pos")
            if pos is None or pos < t0_r - 0.1 or pos > t1_r - 0.3 or not already_solo:
                abs_seek(t0_r)
            extra = ""
        apply_mixer_audio(immediate=True)
        setp("pause", False)
        refresh_mixer_chrome()
        draw_seek()
        _redraw_all_mix_strips()
        db_s = f" ({ch['loudness_db']:.0f} dB)" if "loudness_db" in ch else ""
        status_var.set(f"Playing {ch['name']}{db_s}{extra}   ·   click another channel to switch, or Play all / Reset")

    def render_mixer_rows():
        for w in mix_rows.winfo_children():
            w.destroy()
        mix["strip_redraws"] = []
        res = mix["res"]
        if not res:
            return
        lr = (float(res["t0"]), float(res["t1"])) if res.get("clipped") else None
        for idx, ch in enumerate(res["channels"]):
            rbg = "#202020"
            row = tk.Frame(mix_rows, bg=rbg, cursor="hand2")
            row.pack(fill="x", pady=px(2))
            tk.Frame(row, bg=ch["color"], width=px(4)).pack(side="left", fill="y")

            p_btn = icon_button(row, "play", lambda i=idx: _play_channel(i, loop_range=lr),
                                size=26, bg=rbg, hover="#383838", fg=ch["color"],
                                tip=f"Play ONLY {ch['name']} (click again for next turn)")
            p_btn.pack(side="left", padx=(px(4), px(2)))

            # Click to play channel; double-click or right-click name to rename
            name_box = tk.Frame(row, bg=rbg, cursor="hand2")
            name_box.pack(side="left", padx=(px(2), px(4)), pady=px(4))
            nm_var = tk.StringVar(value=ch["name"])
            nm_lbl = tk.Label(name_box, textvariable=nm_var, bg=rbg, fg=TXT, font=F(10, True),
                              width=16, anchor="w", cursor="hand2")
            nm_lbl.pack(side="left")

            def make_rename(i=idx, lbl=nm_lbl, box=name_box, var=nm_var):
                def start_rename(_e=None):
                    if not mix["res"] or i >= len(mix["res"]["channels"]):
                        return
                    ent = tk.Entry(box, textvariable=var, bg="#2c2c2c", fg=TXT, insertbackground=TXT,
                                   bd=0, relief="flat", font=F(10, True), width=16)
                    lbl.pack_forget()
                    ent.pack(side="left")
                    ent.focus_set()
                    ent.select_range(0, "end")
                    done = [False]

                    def finish(_ev=None, cancel=False):
                        if done[0]:
                            return
                        done[0] = True
                        if cancel:
                            var.set(mix["res"]["channels"][i]["name"])
                        else:
                            nv = var.get().strip() or f"Channel {i + 1}"
                            mix["res"]["channels"][i]["name"] = nv
                            var.set(nv)
                        ent.destroy()
                        lbl.pack(side="left")

                    ent.bind("<Return>", lambda _ev: (finish(), "break")[1])
                    ent.bind("<Escape>", lambda _ev: (finish(cancel=True), "break")[1])
                    ent.bind("<FocusOut>", lambda _ev: finish())
                return start_rename

            r_fn = make_rename()
            nm_lbl.bind("<Double-Button-1>", r_fn)
            nm_lbl.bind("<Button-3>", r_fn)

            db_v = ch.get("loudness_db")
            db_txt = f"{db_v:.0f} dB" if db_v is not None else ""
            db_lbl = tk.Label(row, text=db_txt, bg=rbg, fg=SUB, font=F(8), width=6, anchor="e", cursor="hand2")
            db_lbl.pack(side="left", padx=(0, px(6)))
            sp_sec = ch.get("speaking_sec")
            tip_t = f"Click to solo & play {ch['name']}" + (f" ({sp_sec:.1f} s, {db_txt})" if sp_sec is not None else (f" ({db_txt})" if db_txt else "")) + " · Double-click name to rename"
            Tooltip(nm_lbl, tip_t)
            Tooltip(db_lbl, tip_t)
            for w_ in (row, name_box, nm_lbl, db_lbl):
                w_.bind("<Button-1>", lambda _e, i=idx: _play_channel(i, loop_range=lr))

            s_btn = pill_button(row, "S", lambda e, i=idx: _toggle_solo(i),
                                parent_bg=rbg, height=24, font_size=9, bold=True,
                                tip=f"Solo {ch['name']}")
            s_btn.pack(side="left", padx=px(2))
            m_btn = pill_button(row, "M", lambda e, i=idx: _toggle_mute(i),
                                parent_bg=rbg, height=24, font_size=9, bold=True,
                                tip=f"Mute {ch['name']}")
            m_btn.pack(side="left", padx=(px(2), px(8)))

            sl = tk.Canvas(row, width=px(140), height=px(26), bg=rbg, highlightthickness=0, cursor="hand2")
            sl.pack(side="left", padx=px(6))
            Tooltip(sl, f"Volume for {ch['name']}: drag left to mute (0%), center = 100%, right = boost (200%) · Double-click to reset")
            pct_var = tk.StringVar(value="100%")
            tk.Label(row, textvariable=pct_var, bg=rbg, fg=SUB, font=F(9), width=5, anchor="e").pack(side="left", padx=(px(4), px(4)))
            icon_button(row, "download", lambda i=idx: mixer_export("single", ch_index=i),
                        size=28, bg=rbg, hover="#383838",
                        tip=f"Save full-length track for {ch['name']}").pack(side="right", padx=(px(2), px(4)))
            if ch.get("is_person"):
                icon_button(row, "scissors", lambda i=idx: mixer_export("single_trimmed", ch_index=i),
                            size=28, bg=rbg, hover="#383838", fg=ch["color"],
                            tip=f"Save ONLY what {ch['name']} spoke (silences trimmed)").pack(side="right", padx=px(2))

            def make_redraw(i=idx, cv=sl, sb=s_btn, mb=m_btn, pb=p_btn, pv=pct_var, col=ch["color"]):
                def redraw(_e=None):
                    if i >= len(mix["volumes"]):
                        return
                    vol_pct = mix["volumes"][i]
                    pv.set("Mute" if mix["mutes"][i] or vol_pct < 0.5 else f"{int(round(vol_pct))}%")
                    any_solo = any(mix["solos"])
                    audible = (not mix["bypass"]) and ((mix["solos"][i] and not mix["mutes"][i]) if any_solo else (not mix["mutes"][i])) and vol_pct > 0.5
                    pb.set_active(bool(mix["solos"][i] and not mix["bypass"] and not mix["mutes"][i]), col, "#2f2f2f")
                    sb.colors = (AMBER, "#d98200", "#111111") if mix["solos"][i] else ("#2c2c2c", "#3e3e3e", SUB)
                    sb.redraw()
                    mb.colors = (RED, "#cc0029", "white") if mix["mutes"][i] else ("#2c2c2c", "#3e3e3e", SUB)
                    mb.redraw()
                    cv.delete("all")
                    w = cv.winfo_width() if cv.winfo_width() > 20 else px(140)
                    h = max(cv.winfo_height(), px(24))
                    pad_x = px(10)
                    cy = h / 2
                    span = max(1, w - 2 * pad_x)
                    # 100% reference tick at midpoint
                    mid_x = pad_x + span * 0.5
                    cv.create_line(mid_x, cy - px(6), mid_x, cy + px(6), fill="#4a4a4a", width=1)
                    # Track background
                    cv.create_line(pad_x, cy, w - pad_x, cy, fill="#383838", width=px(4), capstyle="round")
                    frac = max(0.0, min(1.0, vol_pct / 200.0))
                    kx = pad_x + span * frac
                    bar_col = col if audible else "#555555"
                    if kx > pad_x:
                        cv.create_line(pad_x, cy, kx, cy, fill=bar_col, width=px(4), capstyle="round")
                    r_k = px(6)
                    cv.create_oval(kx - r_k, cy - r_k, kx + r_k, cy + r_k,
                                   fill="white" if audible else "#888888", outline="")
                return redraw

            rd = make_redraw()
            mix["strip_redraws"].append(rd)
            sl.bind("<Configure>", rd)

            def make_drag(i=idx, cv=sl):
                def on_pos(e):
                    w = cv.winfo_width() if cv.winfo_width() > 20 else px(140)
                    pad_x = px(10)
                    span = max(1, w - 2 * pad_x)
                    val = max(0.0, min(200.0, (e.x - pad_x) / span * 200.0))
                    if abs(val - 100.0) < 3.5:
                        val = 100.0
                    mix["volumes"][i] = val
                    if mix["mutes"][i] and val > 0:
                        mix["mutes"][i] = False
                    mix["bypass"] = False
                    refresh_mixer_chrome()
                    _redraw_all_mix_strips()
                    apply_mixer_audio(immediate=False)
                def on_reset(_e):
                    mix["volumes"][i] = 100.0
                    mix["mutes"][i] = False
                    mix["bypass"] = False
                    refresh_mixer_chrome()
                    _redraw_all_mix_strips()
                    apply_mixer_audio(immediate=True)
                return on_pos, on_reset

            drag_fn, reset_fn = make_drag()
            sl.bind("<Button-1>", drag_fn)
            sl.bind("<B1-Motion>", drag_fn)
            sl.bind("<Double-Button-1>", reset_fn)
            sl.bind("<Button-3>", reset_fn)
            rd()

    def _toggle_solo(i: int):
        if i < len(mix["solos"]):
            mix["solos"][i] = not mix["solos"][i]
            mix["bypass"] = False
            refresh_mixer_chrome()
            draw_seek()
            _redraw_all_mix_strips()
            apply_mixer_audio(immediate=True)

    def _toggle_mute(i: int):
        if i < len(mix["mutes"]):
            mix["mutes"][i] = not mix["mutes"][i]
            mix["bypass"] = False
            refresh_mixer_chrome()
            draw_seek()
            _redraw_all_mix_strips()
            apply_mixer_audio(immediate=True)

    def start_mix_voice_lock():
        """Enroll one person's voice from the selected I/O clip and extract ONLY that person across the whole video."""
        if mix["busy"]:
            return
        if not state["url"] or not state.get("ready"):
            status_var.set("Play a video or audio file first, mark 2–5 s of one person with I / O, then click Lock voice.")
            return
        cl = clips()
        if not cl:
            status_var.set("Mark a 2–5 s clip where ONLY your target person speaks (press I and O), then click Lock voice.")
            mix_status_var.set("Mark 2–5 s of one person with I / O first.")
            return
        cidx = state["sel"] if (state["sel"] is not None and 0 <= state["sel"] < len(cl)) else len(cl) - 1
        ea, eb, _ = cl[cidx]
        if eb - ea < 0.5:
            status_var.set("Selected clip is too short — mark at least 1–3 seconds of the target person speaking.")
            return
        if not channels_engine_ready("persons"):
            return
        cs = channelsplit_mod()
        src = state["url"]
        headers = {}
        if not os.path.isfile(src):
            st_ = state.get("stream") or {}
            src = st_.get("audio") or st_.get("video") or ""
            if not src:
                status_var.set("Stream is still loading - wait a moment and click Lock voice again.")
                return
            if not str(src).startswith("http://127.0.0.1:"):
                headers = dict(st_.get("headers") or {})
        mix["gen"] += 1
        my_gen = mix["gen"]
        mix["busy"] = True
        mix["cancel"] = False
        refresh_mixer_chrome()
        draw_mix_prog(0.02)
        mix_status_var.set(f"Learning voice from Clip {cidx + 1} ({fmt_time(ea)}–{fmt_time(eb)})...")
        import tempfile
        work_dir = tempfile.mkdtemp(prefix="ytc_lock_")
        mix["tmp_dirs"].append(work_dir)
        ff = yc.find_ffmpeg() if yc else None

        def work():
            try:
                res = cs.extract_person_from_clip(
                    src, work_dir, enroll_t0=float(ea), enroll_t1=float(eb),
                    t0=None, t1=None, target_name="Locked Person",
                    ffmpeg=ff, headers=headers,
                    progress=lambda f, txt: q.put(("call", lambda f=f, txt=txt, g=my_gen: _mix_prog_cb(g, f, txt))),
                    log=lambda m: q.put(("status", m)),
                    cancel=lambda: mix["cancel"] or my_gen != mix["gen"],
                )
                q.put(("call", lambda: _finish_mix_split(my_gen, res)))
            except Exception as ex_:  # noqa: BLE001
                q.put(("call", lambda e=str(ex_): _fail_mix_split(my_gen, e)))
        threading.Thread(target=work, daemon=True).start()

    def start_or_cancel_mix_split():
        if mix["busy"]:
            mix["cancel"] = True
            mix_status_var.set("Cancelling...")
            return
        if not state["url"] or not state.get("ready"):
            status_var.set("Play a video or audio file first, then click Split.")
            return
        preset = ex["ch_preset"]
        if not channels_engine_ready(preset):
            return
        cs = channelsplit_mod()
        # Resolve direct audio source (local file or already-resolved stream URL)
        src = state["url"]
        headers = {}
        if not os.path.isfile(src):
            st_ = state.get("stream") or {}
            src = st_.get("audio") or st_.get("video") or ""
            if not src:
                status_var.set("Stream is still loading - wait a moment and click Split again.")
                return
            if not str(src).startswith("http://127.0.0.1:"):
                headers = dict(st_.get("headers") or {})
        t0, t1, _ = mix_clip_range()
        mix["gen"] += 1
        my_gen = mix["gen"]
        mix["busy"] = True
        mix["cancel"] = False
        refresh_mixer_chrome()
        draw_mix_prog(0.02)
        mix_status_var.set(f"Starting {cs.PRESETS[preset]['label']}...")
        import tempfile
        work_dir = tempfile.mkdtemp(prefix="ytc_mix_")
        mix["tmp_dirs"].append(work_dir)
        ff = yc.find_ffmpeg() if yc else None
        num_spk = ex["ch_speakers"] if cs.is_person_preset(preset) else None

        def work():
            try:
                res = cs.separate_to_dir(
                    src, work_dir, preset=preset, t0=t0, t1=t1, num_speakers=num_spk,
                    ffmpeg=ff, headers=headers,
                    progress=lambda f, txt: q.put(("call", lambda f=f, txt=txt, g=my_gen: _mix_prog_cb(g, f, txt))),
                    log=lambda m: q.put(("status", m)),
                    cancel=lambda: mix["cancel"] or my_gen != mix["gen"],
                )
                q.put(("call", lambda: _finish_mix_split(my_gen, res)))
            except Exception as ex_:  # noqa: BLE001
                q.put(("call", lambda e=str(ex_): _fail_mix_split(my_gen, e)))
        threading.Thread(target=work, daemon=True).start()

    def _mix_prog_cb(gen, frac, txt):
        if gen != mix["gen"]:
            return
        draw_mix_prog(frac)
        mix_status_var.set(txt)

    def _fail_mix_split(gen, err_msg):
        if gen != mix["gen"]:
            return
        mix["busy"] = False
        draw_mix_prog(0.0)
        if "cancelled" in err_msg.lower():
            mix_status_var.set("Split cancelled.")
        else:
            mix_status_var.set("Split failed")
            status_var.set("Channel split failed: " + err_msg[-300:])
        refresh_mixer_chrome()

    def _activate_mix_result(res, volumes=None, mutes=None, solos=None, bypass: bool = False, seek_into: bool = True):
        """Attach a separated multi-channel result to live mpv playback and refresh mixer & seek UI."""
        if player and mix["aid"] is not None:
            _restore_original_audio()
            try:
                player.command("audio-remove", mix["aid"])
            except Exception:
                pass
            mix["aid"] = None
        if player:
            if mix["orig_aid"] is None:
                cur_aid = getp("aid")
                if isinstance(cur_aid, int):
                    mix["orig_aid"] = cur_aid
                else:
                    for t in (getp("track_list") or []):
                        if t.get("type") == "audio":
                            mix["orig_aid"] = t.get("id", 1)
                            break
            try:
                need_delay = 0.0 if res.get("mix_padded") else (float(res["t0"]) if (res["clipped"] and getp("width")) else 0.0)
                player["audio-delay"] = need_delay
                player.command("audio-add", res["mix_file"], "select", "Channels")
                new_aid = None
                for t in reversed(getp("track_list") or []):
                    if t.get("type") == "audio" and (t.get("title") == "Channels" or t.get("external")):
                        new_aid = t.get("id")
                        break
                mix["aid"] = new_aid if new_aid is not None else getp("aid")
            except Exception as ex_:  # noqa: BLE001
                status_var.set(f"Could not attach live mixer track: {ex_}")
                mix["aid"] = None
        n = len(res["channels"])
        mix["res"] = res
        mix["volumes"] = volumes if volumes is not None else [100.0] * n
        mix["mutes"] = mutes if mutes is not None else [False] * n
        mix["solos"] = solos if solos is not None else [False] * n
        mix["bypass"] = bool(bypass)
        mix["active_track"] = "orig"
        if seek_into and res["clipped"] and player and (res.get("mix_padded") or getp("width")):
            pos = getp("time_pos")
            if pos is None or pos < res["t0"] - 0.15 or pos > res["t1"] + 0.15:
                abs_seek(res["t0"])
            elif not res.get("mix_padded") and res["t0"] > 0.02:
                abs_seek(pos)
        apply_mixer_audio(immediate=True)
        draw_mix_prog(1.0)
        rng = f"{fmt_time(res['t0'])}–{fmt_time(res['t1'])}" if res["clipped"] else "Whole video"
        if res.get("has_persons"):
            n_p = sum(1 for c in res["channels"] if c.get("is_person"))
            mix_status_var.set(f"{n_p} {'person' if n_p == 1 else 'people'} sorted by volume ({rng}) · Click any channel to play")
        else:
            mix_status_var.set(f"{n} channels ready ({rng}) · Click any channel to play, drag sliders or press S / M")
        render_mixer_rows()
        refresh_mixer_chrome()
        refresh_extract()
        draw_seek()

    def _finish_mix_split(gen, res):
        if gen != mix["gen"]:
            return
        mix["busy"] = False
        _activate_mix_result(res, seek_into=True)
        status_var.set(f"Channel Mixer ready ({res['preset_label']}) - live Solo / Mute / Volume active.")

    def mixer_export(kind: str, ch_index: int | None = None, res_override=None,
                     vols_override=None, mutes_override=None, solos_override=None):
        res = res_override if res_override is not None else mix["res"]
        cs = channelsplit_mod()
        if not res or not cs:
            return
        if mix["busy"]:
            status_var.set("Wait for the current mixer operation to finish.")
            return
        vols = vols_override if vols_override is not None else mix["volumes"]
        mutes = mutes_override if mutes_override is not None else mix["mutes"]
        solos = solos_override if solos_override is not None else mix["solos"]
        gains = cs.effective_gains(vols, mutes, solos)
        stem_title = state["title"] or os.path.splitext(os.path.basename(state["url"] or "audio"))[0]
        tag = f" [{fmt_time(res['t0']).replace(':', '-')}_{fmt_time(res['t1']).replace(':', '-')}]" if res["clipped"] else ""
        artist = (state.get("meta") or {}).get("channel") or ""
        out_dir = ex["out_dir"]
        fmt, bitrate = ex["fmt"], ex["bitrate"]
        ff = yc.find_ffmpeg() if yc else None

        src_video = state["url"]
        vid_headers = {}
        if kind == "video" and not os.path.isfile(src_video):
            st_ = state.get("stream") or {}
            src_video = st_.get("video") or ""
            if not src_video:
                status_var.set("No video stream available for video export.")
                return
            if not str(src_video).startswith("http://127.0.0.1:"):
                vid_headers = dict(st_.get("headers") or {})

        mix["busy"] = True
        refresh_mixer_chrome()
        draw_mix_prog(0.1)
        mix_status_var.set("Exporting...")
        my_gen = mix["gen"]

        def work():
            try:
                p_cb = lambda f, t: q.put(("call", lambda f=f, t=t: _mix_prog_cb(my_gen, f, t)))  # noqa: E731
                if kind == "single" and ch_index is not None:
                    files = [cs.export_single_channel(res, ch_index, out_dir, stem_title, fmt, bitrate,
                                                      tag=tag, ffmpeg=ff, artist=artist)]
                elif kind == "single_trimmed" and ch_index is not None:
                    files = [cs.export_person_trimmed(res, ch_index, out_dir, stem_title, fmt, bitrate,
                                                      tag=tag, ffmpeg=ff, artist=artist)]
                elif kind == "trimmed":
                    active = [i for i, g in enumerate(gains) if g > 1e-4 and res["channels"][i].get("is_person")]
                    idxs = active if active else [i for i, c in enumerate(res["channels"]) if c.get("is_person")]
                    files = cs.export_trimmed_channels(res, out_dir, stem_title, fmt, bitrate, tag=tag,
                                                       indices=idxs, ffmpeg=ff, artist=artist, progress=p_cb)
                elif kind == "separate":
                    active = [i for i, g in enumerate(gains) if g > 1e-4]
                    idxs = active if active else list(range(len(res["channels"])))
                    files = cs.export_separate_channels(res, out_dir, stem_title, fmt, bitrate, tag=tag,
                                                        indices=idxs, ffmpeg=ff, artist=artist, progress=p_cb)
                elif kind == "mix":
                    files = [cs.export_custom_mix(res, gains, out_dir, stem_title, fmt, bitrate, tag=tag,
                                                  ffmpeg=ff, artist=artist, progress=p_cb)]
                elif kind == "video":
                    files = [cs.export_video_with_mix(res, gains, src_video, out_dir, stem_title, tag=tag,
                                                      ffmpeg=ff, headers=vid_headers, progress=p_cb)]
                elif kind == "multitrack":
                    files = [cs.export_multitrack(res, out_dir, stem_title, tag=tag, bitrate=bitrate,
                                                  ffmpeg=ff, progress=p_cb)]
                else:
                    files = []
                q.put(("call", lambda fs=files: _mix_export_done(my_gen, fs, None)))
            except Exception as ex_:  # noqa: BLE001
                q.put(("call", lambda e=str(ex_): _mix_export_done(my_gen, None, e)))
        threading.Thread(target=work, daemon=True).start()

    def _mix_export_done(gen, files, err):
        if gen != mix["gen"]:
            return
        mix["busy"] = False
        refresh_mixer_chrome()
        if err:
            draw_mix_prog(0.0)
            mix_status_var.set("Export failed")
            status_var.set("Mixer export failed: " + err[-300:])
            return
        draw_mix_prog(1.0)
        for f in (files or [])[-12:]:
            add_output_row(f)
        mix_status_var.set(f"Saved {len(files)} file{'s' if len(files) != 1 else ''} to {os.path.basename(ex['out_dir'])}")
        status_var.set("Saved to " + ex["out_dir"])

    def open_path(f):
        try:
            if os.name == "nt":
                os.startfile(f)  # noqa: S606
            else:
                subprocess.Popen(["xdg-open", f])
        except Exception as ex_:  # noqa: BLE001
            status_var.set(str(ex_))

    def take_screenshot():
        """Save the frame on screen at the video's own resolution (PNG), into <folder>/Screenshots."""
        if not player or not state.get("ready") or not getp("duration"):
            status_var.set("Play a video first, then pause on the frame you want and press S.")
            return
        if not getp("pause"):
            setp("pause", True)                      # freeze on this frame, so what you see is what you get
        t = getp("time_pos") or 0.0
        folder = os.path.join(ex["out_dir"], "Screenshots")
        try:
            os.makedirs(folder, exist_ok=True)
        except OSError as ex_:
            status_var.set(f"Cannot create {folder}: {ex_}")
            return
        stamp = fmt_precise(t).replace(":", "-")
        name_ = state["title"] or os.path.basename(state["url"])
        if not state["url"].lower().startswith(("http://", "https://")):
            name_ = os.path.splitext(name_)[0]                 # "clip.mp4" -> "clip"
        base = safe_name(name_)
        path = os.path.join(folder, f"{base} [{stamp}].png")
        n = 2
        while os.path.exists(path):
            path = os.path.join(folder, f"{base} [{stamp}] ({n}).png")
            n += 1
        try:
            player.command("screenshot-to-file", path, "video")
        except Exception as ex_:  # noqa: BLE001
            status_var.set("Screenshot failed: " + str(ex_))
            return
        fr = getp("estimated_frame_number")
        w_, h_ = getp("width"), getp("height")
        add_output_row(path, "shot")
        status_var.set(f"Screenshot saved ({w_}x{h_}" + (f", frame {fr}" if fr is not None else "") + f"): {path}")

    def open_file():
        from tkinter import filedialog
        exts = " ".join(f"*{e}" for e in sorted(yc.MEDIA_EXT)) if yc else "*.mp4 *.mkv *.webm *.mov *.mp3 *.m4a *.wav"
        start = st.get("last_dir") or os.path.expanduser("~")
        f = filedialog.askopenfilename(title="Play a file", initialdir=start if os.path.isdir(start) else None,
                                       filetypes=[("Video / audio", exts), ("All files", "*.*")])
        if f:
            st["last_dir"] = os.path.dirname(f)
            query_var.set(f)
            play(os.path.normpath(f))

    def show_in_folder(f):
        try:
            if os.name == "nt":
                subprocess.Popen(["explorer", "/select,", os.path.normpath(f)])
            else:
                subprocess.Popen(["xdg-open", os.path.dirname(f)])
        except Exception as ex_:  # noqa: BLE001
            status_var.set(str(ex_))

    # =========================================================== ClearZoom
    # Key frames [t, x, y, w]: the rectangle's top-left corner and width as fractions of the frame (its
    # height is the same fraction, so it keeps the video's shape). The editor is a canvas laid over the
    # paused frame; the preview pans/zooms mpv's output; Extract (Video) renders it with Real-ESRGAN.
    zed = {"on": False, "t": None, "img": None, "photo": None, "pkey": None, "box": None, "rect": None,
           "drag": None, "moved": False}
    zview = {"last": None}
    zinst = {"proc": None}

    def zoom_model_label() -> str:
        cz = clearzoom()
        return cz.MODELS.get(ex["zoom_model"], cz.MODELS["video"])[0].split(" (")[0] if cz else "Real-ESRGAN"

    def update_zoom_chip():
        n = len(zoom_keys())
        zoom_chip.text = f"ClearZoom ({n})" if n else "ClearZoom"
        paint_accent_chip(zoom_chip, ex["zoom"] and n > 0)

    def flip_zoom():
        if not zoom_keys():
            status_var.set("ClearZoom: pause on a frame, press Z and drag a rectangle - add more on other frames "
                           "and it glides between them.")
            return
        ex["zoom"] = not ex["zoom"]
        refresh_extract()
        zoom_view(getp("time_pos"), force=True)
        persist()

    def zoom_tol() -> float:
        fps = getp("container_fps") or getp("estimated_vf_fps") or 30.0
        return 0.5 / max(1.0, float(fps))

    def zoom_key_at(t):
        for i, k_ in enumerate(zoom_keys()):
            if t is not None and abs(k_[0] - t) <= zoom_tol():
                return i
        return None

    def zoom_view(t, force=False):
        """Live preview: show only the rectangle at time t (mpv video-zoom / pan). Runs on mpv's thread too."""
        cz = clearzoom()
        r = None
        if cz and t is not None and ex["zoom"] and not zed["on"]:
            r = cz.rect_at(zooms_by_url.get(video_key(state["url"])) or [], t)
        if r and r[2] < 0.999:
            x, y, w = r
            v = (round(-math.log2(w), 5), round(0.5 - (x + w / 2), 5), round(0.5 - (y + w / 2), 5))
        else:
            v = (0.0, 0.0, 0.0)
        if v != zview["last"] or force:
            zview["last"] = v
            setp("video_zoom", v[0])
            setp("video_pan_x", v[1])
            setp("video_pan_y", v[2])

    # The live zoom above just stretches mpv's picture, which looks soft. When the video is paused the frame
    # is run through Real-ESRGAN (clearzoom.py --serve, a child process that keeps the model loaded) and
    # shown on top of the player, so a paused zoom looks like the export will.
    zs = {"proc": None, "model": None, "busy": False, "want": None, "shown": None, "photo": None, "dead": False,
          "told": False}

    def zsharp_want():
        """What the sharp overlay should show now, or None."""
        cz = clearzoom()
        if (not cz or not player or zed["on"] or not ex["zoom"] or zs["dead"] or state.get("home")
                or not state.get("ready") or not getp("pause") or state.get("pos") is None):
            return None
        r = cz.rect_at(zoom_keys(), state["pos"])
        if not r or r[2] >= 0.999:
            return None
        vw, vh = video.winfo_width(), video.winfo_height()
        if vw < 16 or vh < 16:
            return None
        return (state["url"], round(state["pos"], 4), tuple(round(v, 5) for v in r), vw, vh, ex["zoom_model"])

    def zsharp_tick():
        """From tick(): hide a stale overlay and ask for the current frame."""
        want = zsharp_want()
        zs["want"] = want
        if zs["shown"] and zs["shown"] != want:
            zs_lbl.place_forget()
            zs["shown"] = zs["photo"] = None
        if want and want != zs["shown"] and not zs["busy"]:
            zsharp_request(want)

    def zsharp_request(want):
        import importlib.util
        if not (importlib.util.find_spec("torch") and importlib.util.find_spec("numpy")):
            zs["dead"] = True                        # no PyTorch yet: Extract offers the install
            return
        try:
            im = player.screenshot_raw("video").convert("RGB")
        except Exception:
            return
        zs["busy"] = True
        _url, _t, (x, y, w), vw, vh, model = want
        W, H = im.size
        sc = min(vw / W, vh / H)
        ow, oh = max(2, int(W * sc)), max(2, int(H * sc))

        def work():
            res = None
            try:
                m = 8                                # margin: the network sees real context at the edges
                px0, py0, pw, ph = x * W, y * H, w * W, w * H
                bx0, by0 = max(0, int(px0) - m), max(0, int(py0) - m)
                bx1, by1 = min(W, int(math.ceil(px0 + pw)) + m), min(H, int(math.ceil(py0 + ph)) + m)
                os.makedirs(CACHE_DIR, exist_ok=True)
                src, dst = os.path.join(CACHE_DIR, "cz_in.bmp"), os.path.join(CACHE_DIR, "cz_out.bmp")
                im.crop((bx0, by0, bx1, by1)).save(src)
                p_ = zsharp_proc(model)
                p_.stdin.write(json.dumps({"src": src, "dst": dst, "box": [px0 - bx0, py0 - by0, pw, ph],
                                           "w": ow, "h": oh}) + "\n")
                p_.stdin.flush()
                line = p_.stdout.readline().strip()
                if line != "OK":
                    raise RuntimeError(line[4:] if line.startswith("ERR") else "the preview process stopped")
                from PIL import Image
                res = Image.open(dst)
                res.load()
            except Exception as ex_:  # noqa: BLE001
                zs["dead"] = True
                zsharp_stop()
                q.put(("status", "ClearZoom sharp preview unavailable: " + str(ex_)))

            def done():
                zs["busy"] = False
                if res is not None and want == zs["want"]:
                    from PIL import ImageTk
                    zs["photo"] = ImageTk.PhotoImage(res)
                    zs_lbl.configure(image=zs["photo"])
                    zs_lbl.place(in_=video, x=0, y=0, relwidth=1, relheight=1)
                    zs_lbl.tk.call("raise", zs_lbl._w)
                    zs["shown"] = want
                    if not zs["told"]:
                        zs["told"] = True
                        status_var.set("ClearZoom: paused frames are shown upscaled with Real-ESRGAN, as Extract "
                                       "will save them; playback shows a quick preview.")
            q.put(("call", done))
        threading.Thread(target=work, daemon=True).start()

    def zsharp_proc(model):
        """The preview server (worker thread); started on first use, restarted for another model."""
        p_ = zs["proc"]
        if p_ and p_.poll() is None and zs["model"] == model:
            return p_
        zsharp_stop()
        exe = sys.executable
        con = os.path.join(os.path.dirname(exe), "python.exe")
        if os.path.basename(exe).lower() == "pythonw.exe" and os.path.isfile(con):
            exe = con
        p_ = subprocess.Popen([exe, os.path.join(HERE, "clearzoom.py"), "--serve", "--model", model],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                              text=True, encoding="utf-8", errors="replace", **_no_window())
        zs.update(proc=p_, model=model)
        q.put(("status", "ClearZoom: loading the Real-ESRGAN model for the sharp preview..."))
        while True:                                  # skip download / log lines until the model is up
            line = p_.stdout.readline()
            if not line:
                raise RuntimeError("the preview process could not start")
            if line.startswith("READY"):
                return p_

    def zsharp_stop():
        p_, zs["proc"] = zs["proc"], None
        if p_:
            try:
                p_.kill()
            except Exception:
                pass

    def zoom_edit(on=None):
        on = (not zed["on"]) if on is None else bool(on)
        if on == zed["on"]:
            return
        if on:
            if not player or not state.get("ready") or not getp("width") or state.get("home"):
                status_var.set("ClearZoom: play a video first, then pause on a frame and press Z.")
                return
            setp("pause", True)
            zed.update(on=True, t=None, img=None, rect=None, drag=None)
            zoom_view(None, force=True)              # the editor shows the whole frame
            zc.place(in_=video, x=0, y=0, relwidth=1, relheight=1)
            zc.tk.call("raise", zc._w)               # Canvas.lift() raises items, not the widget
            zoom_btn.set_active(True, ZOOMC, "#10283a")
            zoom_grab()
            status_var.set("ClearZoom: drag a rectangle (corners resize, inside moves, wheel zooms) - it becomes "
                           "a key frame here.  , . step frames,  [ ] jump between keys,  Del removes this key,  "
                           "Z / Esc done")
        else:
            zed["on"] = False
            zed["img"] = zed["photo"] = None
            zc.place_forget()
            zoom_btn.set_active(False)
            zoom_view(getp("time_pos"), force=True)
            n = len(zoom_keys())
            if n:
                status_var.set(f"ClearZoom: {n} key frame{'s' if n != 1 else ''} - the player previews the zoom; "
                               "Extract as Video renders it sharp with Real-ESRGAN.")

    def zoom_grab():
        """Freeze the frame on screen into the editor."""
        t = getp("time_pos")
        try:
            im = player.screenshot_raw("video").convert("RGB")
        except Exception as ex_:  # noqa: BLE001
            status_var.set("ClearZoom: could not grab the frame: " + str(ex_))
            zoom_edit(False)
            return
        cz = clearzoom()
        zed.update(t=t, img=im, pkey=None)
        zed["rect"] = cz.rect_at(zoom_keys(), t) if cz and t is not None else None
        zoom_draw()

    def zoom_draw():
        zc.delete("all")
        im = zed["img"]
        cw, ch = max(zc.winfo_width(), 2), max(zc.winfo_height(), 2)
        if im is None:
            return
        W, H = im.size
        sc = min(cw / W, ch / H)
        iw, ih = max(1, int(W * sc)), max(1, int(H * sc))
        ox, oy = (cw - iw) // 2, (ch - ih) // 2
        from PIL import Image, ImageEnhance, ImageTk
        if zed["pkey"] != (iw, ih, id(im)):
            zed["small"] = im.resize((iw, ih), Image.BILINEAR)
            zed["dim"] = ImageEnhance.Brightness(zed["small"]).enhance(0.4)
            zed["pkey"] = (iw, ih, id(im))
        r = zed["rect"]
        pic = zed["small"]
        if r:                                       # outside the rectangle dimmed
            x, y, w = r
            box = (int(x * iw), int(y * ih), int((x + w) * iw), int((y + w) * ih))
            pic = zed["dim"].copy()
            pic.paste(zed["small"].crop(box), box[:2])
        zed["photo"] = ImageTk.PhotoImage(pic)
        zc.create_image(ox, oy, image=zed["photo"], anchor="nw")
        zed["box"] = (ox, oy, iw, ih)
        key_i = zoom_key_at(zed["t"])
        if r:
            X0, Y0, X1, Y1 = ox + x * iw, oy + y * ih, ox + (x + w) * iw, oy + (y + w) * ih
            zc.create_rectangle(X0, Y0, X1, Y1, outline=ZOOMC, width=px(2), dash=() if key_i is not None else (6, 4))
            hs = px(5)
            for cx_, cy_ in ((X0, Y0), (X1, Y0), (X0, Y1), (X1, Y1)):
                zc.create_rectangle(cx_ - hs, cy_ - hs, cx_ + hs, cy_ + hs, fill=ZOOMC, outline="white")
            lbl = f"{1 / w:.1f}x   " + ("key frame" if key_i is not None else "in between keys - drag to make a key")
            zc.create_text(X0 + px(6), Y0 + px(6), text=lbl, anchor="nw", fill="white", font=F(9, True))
        n = len(zoom_keys())
        hint = (f"ClearZoom  ·  {n} key frame{'s' if n != 1 else ''}  ·  drag a rectangle  ·  [ ] keys  ·  "
                "Del remove  ·  Z done")
        zc.create_rectangle(0, 0, cw, px(26), fill="#101010", width=0)
        zc.create_text(cw / 2, px(13), text=hint, fill="white", font=F(9))

    def zoom_norm(e):
        ox, oy, iw, ih = zed["box"]
        return (e.x - ox) / iw, (e.y - oy) / ih

    def zoom_press(e):
        if not zed["box"]:
            return
        nx, ny = zoom_norm(e)
        r = zed["rect"]
        zed["moved"] = False
        if r:
            x, y, w = r
            ox, oy, iw, ih = zed["box"]
            for cx_, cy_, ax, ay in ((x, y, x + w, y + w), (x + w, y, x, y + w), (x, y + w, x + w, y),
                                     (x + w, y + w, x, y)):
                if abs(ox + cx_ * iw - e.x) <= px(10) and abs(oy + cy_ * ih - e.y) <= px(10):
                    zed["drag"] = ("size", ax, ay)
                    return
            if x <= nx <= x + w and y <= ny <= y + w:
                zed["drag"] = ("move", nx - x, ny - y)
                return
        zed["drag"] = ("size", min(1.0, max(0.0, nx)), min(1.0, max(0.0, ny)))

    def zoom_motion(e):
        d = zed["drag"]
        cz = clearzoom()
        if not d or not cz:
            return
        nx, ny = zoom_norm(e)
        if d[0] == "move":
            zed["rect"] = cz.clamp_rect(nx - d[1], ny - d[2], zed["rect"][2])
        else:
            ax, ay = d[1], d[2]
            sx, sy = (1 if nx >= ax else -1), (1 if ny >= ay else -1)
            room = min(1 - ax if sx > 0 else ax, 1 - ay if sy > 0 else ay)
            size = min(max(abs(nx - ax), abs(ny - ay)), room)
            if size < 0.02 and not zed["moved"]:
                return                               # a click, not a drag (yet)
            size = max(cz.MIN_W, size)
            zed["rect"] = cz.clamp_rect(ax if sx > 0 else ax - size, ay if sy > 0 else ay - size, size)
        zed["moved"] = True
        zoom_draw()

    def zoom_release(_e):
        if zed["drag"] and zed["moved"] and zed["rect"]:
            zoom_set_key(zed["rect"])
        zed["drag"] = None

    def zoom_wheel(e):
        cz = clearzoom()
        r = zed["rect"]
        if not r or not cz:
            return
        x, y, w = r
        nw = max(cz.MIN_W, min(1.0, w * (0.9 if e.delta > 0 else 1 / 0.9)))
        zed["rect"] = cz.clamp_rect(x + (w - nw) / 2, y + (w - nw) / 2, nw)
        zoom_set_key(zed["rect"])

    def zoom_set_key(rect):
        t = zed["t"]
        if t is None:
            return
        keys = zoom_keys()
        i = zoom_key_at(t)
        k_ = [round(t, 3), *(round(v, 5) for v in rect)]
        if i is None:
            keys.append(k_)
            keys.sort()
        else:
            keys[i] = [keys[i][0], *k_[1:]]
        if len(keys) == 1:
            ex["zoom"] = True                        # the first key turns ClearZoom on
        refresh_extract()
        draw_seek()
        zoom_draw()
        persist()

    def zoom_del_key():
        i = zoom_key_at(zed["t"])
        if i is None:
            status_var.set("ClearZoom: no key frame on this frame ([ ] jump to one).")
            return
        del zoom_keys()[i]
        cz = clearzoom()
        zed["rect"] = cz.rect_at(zoom_keys(), zed["t"]) if cz else None
        refresh_extract()
        draw_seek()
        zoom_draw()
        persist()

    def zoom_jump(direction):
        t = getp("time_pos")
        keys = zoom_keys()
        if t is None or not keys:
            return
        tol = zoom_tol()
        cand = [k_[0] for k_ in keys if (k_[0] > t + tol if direction > 0 else k_[0] < t - tol)]
        if cand:
            setp("pause", True)
            abs_seek(min(cand) if direction > 0 else max(cand))

    def zoom_engine_ready() -> bool:
        """PyTorch is needed for Real-ESRGAN; offer the one-time install when it is missing."""
        import importlib.util
        if importlib.util.find_spec("torch") and importlib.util.find_spec("numpy"):
            return True
        if zinst["proc"] and zinst["proc"].poll() is None:
            status_var.set("The ClearZoom installer is still running in its own window.")
            return False
        bat = os.path.join(HERE, "install_clearzoom.bat")
        if os.name != "nt" or not os.path.isfile(bat):
            status_var.set("ClearZoom needs PyTorch: pip install torch numpy")
            return False
        if messagebox.askyesno(APP_NAME, "ClearZoom upscales with an AI model (Real-ESRGAN).\n\nIt needs a one-time "
                               "install: PyTorch, about 3 GB (uses your NVIDIA GPU if present).\n\nInstall it now?"):
            zinst["proc"] = subprocess.Popen(["cmd", "/c", bat], cwd=HERE, creationflags=0x00000010)
            status_var.set("Installing PyTorch for ClearZoom in a separate window - press Extract again when it "
                           "finishes.")
        return False

    def zoom_transform(keys, model, enhance=False, deblur=False, deblur_model="reds",
                       speed=1.0, rife=True, mute_audio=False):
        """dump_video's cut step: render each cut through clearzoom.py (a child process, keeps the GPU apart)."""
        exe = sys.executable
        con = os.path.join(os.path.dirname(exe), "python.exe")
        if os.path.basename(exe).lower() == "pythonw.exe" and os.path.isfile(con):
            exe = con                                # pythonw has no stdout to report progress on

        def run(src, dst, t0, t1, volume=100):
            args = [exe, os.path.join(HERE, "clearzoom.py"), "--src", src, "--dst", dst, "--keys", json.dumps(keys),
                    "--model", model, "--volume", json.dumps(volume)]
            if enhance:
                args.append("--enhance")
            if deblur:
                args += ["--deblur", "--deblur-model", deblur_model]
            if float(speed) < 0.999:
                args += ["--speed", f"{float(speed):.4g}"]
                if not rife:
                    args.append("--no-rife")
            if mute_audio:
                args.append("--mute-audio")
            if t0 is not None:
                args += ["--t0", f"{t0:.3f}"]
            if t1 is not None:
                args += ["--t1", f"{t1:.3f}"]
            p_ = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                  text=True, encoding="utf-8", errors="replace", **_no_window())
            tail = []
            for line in p_.stdout:
                line = line.rstrip()
                if line.startswith("P "):
                    f_, _, txt = line[2:].partition(" ")
                    q.put(("xprog", (float(f_) * 100, txt)))
                elif line.startswith("L "):
                    q.put(("xlog", line[2:]))
                elif line:
                    tail = (tail + [line])[-20:]
            if p_.wait() != 0:
                raise RuntimeError("Video AI render failed: " + "\n".join(tail)[-600:])
            return dst
        return run

    zc.bind("<Button-1>", zoom_press)
    zc.bind("<B1-Motion>", zoom_motion)
    zc.bind("<ButtonRelease-1>", zoom_release)
    zc.bind("<MouseWheel>", zoom_wheel)
    zc.bind("<Configure>", lambda e: zoom_draw() if zed["on"] else None)

    # =========================================================== seek bar + volume
    hover_seek = [False]

    def x_of(t, w):
        d = state["dur"] or 0
        m = px(4)
        return m + (w - 2 * m) * (t / d) if d else m

    def draw_seek():
        seek.delete("all")
        w = max(seek.winfo_width(), 50)
        cy = px(10)
        th = px(5) if hover_seek[0] else px(3)
        y0, y1 = cy - th / 2, cy + th / 2
        seek.create_rectangle(px(4), y0, w - px(4), y1, fill="#4d4d4d", width=0)
        d = state["dur"]
        if not d:
            return
        for a, b in buffered:                                    # already downloaded: lighter grey
            if b > a:
                seek.create_rectangle(x_of(max(0.0, a), w), y0, x_of(min(d, b), w), y1, fill="#8a8a8a", width=0)
        for i, (a, b, _) in enumerate(clips()):
            col_ = "#7dffb0" if state["sel"] == i else CLIP
            seek.create_rectangle(x_of(a, w), cy - px(6), max(x_of(b, w), x_of(a, w) + 2), cy + px(6),
                                  fill=col_, width=0)
        if state["edit"] is not None and state["edit"] < len(clips()):   # edit mode: IN / OUT handles
            a, b, _ = clips()[state["edit"]]
            for t_, dx in ((a, 1), (b, -1)):
                x = x_of(t_, w)
                seek.create_line(x, 0, x, px(20), fill=AMBER, width=px(3))
                seek.create_polygon(x, 0, x + dx * px(7), 0, x, px(7), fill=AMBER, outline="")
        for k_ in zoom_keys():                                    # ClearZoom key frames: small blue marks
            xk = x_of(k_[0], w)
            seek.create_polygon(xk - px(4), 0, xk + px(4), 0, xk, px(5), fill=ZOOMC, outline="")
        if mix["res"] and mix["res"].get("has_persons"):          # Per-person speaker timeline along bottom edge
            mres = mix["res"]
            mt0 = float(mres.get("t0", 0.0))
            any_solo = any(mix["solos"])
            for ci, ch_ in enumerate(mres["channels"]):
                segs = ch_.get("segments")
                if not segs:
                    continue
                aud = (not mix["bypass"]) and ((mix["solos"][ci] and not mix["mutes"][ci]) if any_solo else (not mix["mutes"][ci]))
                col_s = ch_["color"] if aud else "#3a3a3a"
                for sa, sb in segs:
                    xa = x_of(max(0.0, mt0 + sa), w)
                    xb = max(xa + 2, x_of(min(d, mt0 + sb), w))
                    seek.create_rectangle(xa, px(16), xb, px(19), fill=col_s, width=0)
        p = state["drag"] if state["drag"] is not None else state["pos"]
        if p is not None:
            seek.create_rectangle(px(4), y0, x_of(p, w), y1, fill=RED, width=0)
        if state["in"] is not None:
            x = x_of(state["in"], w)
            seek.create_line(x, px(1), x, px(19), fill=AMBER, width=px(2))
            if p is not None and p > state["in"]:
                seek.create_rectangle(x, cy - px(4), x_of(p, w), cy + px(4), outline=AMBER, width=1)
        if p is not None:
            xp = x_of(p, w)
            r = px(7) if hover_seek[0] or state["drag"] is not None else px(5)
            img = dot_img(2 * r + 1, RED)
            if img:
                seek.create_image(xp, cy, image=img)
            else:
                seek.create_oval(xp - r, cy - r, xp + r, cy + r, fill=RED, outline="")

    def seek_time(event):
        d = state["dur"]
        w = max(seek.winfo_width(), 50)
        if not d:
            return None
        return max(0.0, min(d, (event.x - px(4)) / (w - px(8)) * d))

    def clip_edge_at(x):
        """0 (IN) / 1 (OUT) handle of the clip being edited under x on the seek bar, or None."""
        i = state["edit"]
        if i is None or i >= len(clips()):
            return None
        w = max(seek.winfo_width(), 50)
        a, b, _ = clips()[i]
        da, db = abs(x_of(a, w) - x), abs(x_of(b, w) - x)
        if min(da, db) > px(8):
            return None
        return 0 if da < db else 1

    def drag_edge(e):
        t = seek_time(e)
        if t is None or state["edit"] is None:
            return
        set_edge(state["edge"], t, final=False)
        a, b, _ = clips()[state["edit"]]
        abs_seek(a if state["edge"] == 0 else b)                 # show the frame at the handle

    def seek_press(e):
        if state.get("edge") is not None:
            return drag_edge(e)
        t = seek_time(e)
        if t is not None:
            state["drag"] = t
            draw_seek()

    def seek_click(e):
        side = clip_edge_at(e.x)
        if side is not None:                                      # grab the IN / OUT handle
            state["edge"] = side
            return drag_edge(e)
        seek_press(e)

    def seek_release(e):
        if state.get("edge") is not None:
            side, state["edge"] = state["edge"], None
            if state["edit"] is not None:
                a, b, _ = clips()[state["edit"]]
                set_edge(side, a if side == 0 else b)
            return
        t = seek_time(e)
        state["drag"] = None
        if t is not None:
            abs_seek(t)
            state["pos"] = t
            draw_seek()

    def seek_hover(on):
        hover_seek[0] = on
        draw_seek()

    def seek_motion(e):
        seek.configure(cursor="sb_h_double_arrow" if clip_edge_at(e.x) is not None else "hand2")

    seek.bind("<Button-1>", seek_click)
    seek.bind("<B1-Motion>", seek_press)
    seek.bind("<ButtonRelease-1>", seek_release)
    seek.bind("<Motion>", seek_motion)
    seek.bind("<Enter>", lambda e: seek_hover(True))
    seek.bind("<Leave>", lambda e: seek_hover(False))
    seek.bind("<Configure>", lambda e: draw_seek())

    def draw_vol():
        vol.delete("all")
        v = 0 if getp("mute") else vol_val[0]
        x0, x1, y = px(7), px(83), px(22)
        xv = x0 + (x1 - x0) * min(v, 100) / 100
        vol.create_rectangle(x0, y - px(1.5), x1, y + px(1.5), fill="#5a5a5a", width=0)
        vol.create_rectangle(x0, y - px(1.5), xv, y + px(1.5), fill="white", width=0)
        img = dot_img(px(12) + 1, "white")
        if img:
            vol.create_image(xv, y, image=img)
        else:
            vol.create_oval(xv - px(6), y - px(6), xv + px(6), y + px(6), fill="white", outline="")

    last_volume = [None]

    def volume_tick():
        active = state.get("ready") and bool(clips())
        pos = getp("time_pos") if active else None
        preview_volume(pos)
        for draw_cursor in volume_graphs.values():
            draw_cursor(pos)
        root.after(30 if active else 100, volume_tick)

    def preview_volume(pos=None):
        if pos is None:
            pos = state["pos"]
        level = 100
        if pos is not None and state.get("ready"):
            for i, (a, b, gain) in enumerate(clips()):
                if a <= pos < b:
                    level = volume_at(gain, pos)
                    if i == state["sel"] or state["sel"] is None:
                        break
        # mpv uses a cubic volume scale. Clip percentages are linear amplitude.
        volume = vol_val[0] * (level / 100) ** (1 / 3)
        if volume != last_volume[0]:
            setp("volume", volume)
            last_volume[0] = volume

    def vol_set(e):
        vol_val[0] = max(0.0, min(100.0, (e.x - px(7)) / px(76) * 100))
        preview_volume()
        setp("mute", False)
        draw_vol()
    vol.bind("<Button-1>", vol_set)
    vol.bind("<B1-Motion>", vol_set)
    vol.bind("<ButtonRelease-1>", lambda e: persist())

    # =========================================================== search + results
    def looks_like_url(s: str) -> bool:
        s = s.strip()
        return "://" in s or s.startswith(("www.", "youtu.be/", "youtube.com/")) or \
            (len(s) == 11 and " " not in s and any(c.isdigit() for c in s) and any(c.isupper() for c in s)) or \
            os.path.isfile(s.strip('"'))

    def go_search(*_):
        text = query_var.get().strip()
        if not text:
            return
        if looks_like_url(text):
            u = text if ("://" in text or os.path.isfile(text.strip('"')) or len(text) == 11) else "https://" + text
            play(u)
            return
        if not yc:
            search_status.set("ytubecatcher.py not found next to this file - search unavailable")
            return
        search_gen[0] += 1
        gen = search_gen[0]
        view["tab"] = "results"
        add_search(text)
        paint_tabs()
        render_history()
        res_title.set("Searching...")
        search_status.set(f"Looking for '{text}' on YouTube...")
        ck = cookie_settings()

        def work():
            try:
                res, err = yc.youtube_search(text, 30, **ck), None
            except Exception as ex:  # noqa: BLE001
                res, err = [], yc.explain_cookie_error(str(ex).replace("ERROR: ", ""))[-300:]
            q.put(("results", (gen, text, res, err)))
        threading.Thread(target=work, daemon=True).start()
        persist()

    view = {"tab": "results", "search": None}          # search = (text, err) of the last search
    recent: list[dict] = [r_ for r_ in (st.get("recent") or []) if isinstance(r_, dict) and r_.get("url")]
    searches: list[str] = [q_ for q_ in (st.get("searches") or []) if isinstance(q_, str) and q_.strip()]

    def add_search(text):
        searches[:] = [text] + [q_ for q_ in searches if q_.lower() != text.lower()][:14]

    def remove_search(text):
        searches[:] = [q_ for q_ in searches if q_ != text]
        persist()
        render_history()

    def run_search(text):
        query_var.set(text)
        go_search()

    def render_history():
        """Recent searches as chips (click = search again, right-click = remove)."""
        for w in hist_box.winfo_children():
            w.destroy()
        if view["tab"] != "results" or not searches:
            hist_box.pack_forget()                 # an emptied frame would keep its old height
            return
        hist_box.pack(fill="x", pady=(0, px(8)), before=lst)
        head = tk.Frame(hist_box, bg=BG)
        head.pack(fill="x", pady=(0, px(4)))
        tk.Label(head, text="Recent searches", bg=BG, fg=SUB, font=F(9)).pack(side="left")
        cl_ = tk.Label(head, text="Clear", bg=BG, fg=SUB, font=F(9), cursor="hand2")
        cl_.pack(side="right")
        cl_.bind("<Button-1>", lambda e: (searches.clear(), persist(), render_history()))
        width = max(side.winfo_width(), px(380))
        h_ = px(28)
        line, used = None, width
        for q_ in searches[:10]:
            label = q_ if len(q_) <= 28 else q_[:27] + "…"
            w_ = int(F(9).measure(label) + round(h_ * 0.5) + h_ * 0.95 + px(8)) + px(6)   # pill width + gap
            if line is None or used + w_ > width:
                line = tk.Frame(hist_box, bg=BG)
                line.pack(fill="x", pady=px(2))
                used = 0
            chip = pill_button(line, label, lambda e, t=q_: run_search(t), icon="search", parent_bg=BG,
                               height=28, font_size=9, bold=False,
                               tip=f"Search '{q_}' again  (right-click: remove)")
            chip.pack(side="left", padx=(0, px(6)))
            chip.bind("<Button-3>", lambda e, t=q_: remove_search(t))
            used += w_
    thumb_png: dict[str, bytes] = {}                      # video id -> PNG, so switching tabs doesn't refetch

    def show_results(gen, text, res, err):
        if gen != search_gen[0]:
            return
        results.clear()
        results.extend(res)
        view.update(tab="results", search=(text, err))
        res_title.set("Search results")
        render_list()

    def paint_tabs():
        for k_, (tl, bar_) in tabs.items():
            on = view["tab"] == k_
            tl.configure(fg=TXT if on else SUB)
            bar_.configure(bg=TXT if on else BG)
        if view["tab"] == "recent" and recent:
            clear_recent_lbl.pack(side="right", pady=(0, px(6)))
        else:
            clear_recent_lbl.pack_forget()

    def show_tab(k):
        view["tab"] = k
        render_list()

    def render_list():
        """Fill the sidebar with the search results or the recently played videos."""
        search_gen[0] += 1
        gen = search_gen[0]
        thumbs.clear()
        for w in inner.winfo_children():
            w.destroy()
        rows.clear()
        lst.yview_moveto(0)
        paint_tabs()
        render_history()
        if view["tab"] == "results":
            items = list(results)
            if view["search"] is None:
                search_status.set("Search above, or paste a YouTube link.")
            else:
                text, err = view["search"]
                note = yc.COOKIE_NOTE["text"] if yc else ""
                search_status.set(err if err else f"{len(items)} videos for '{text}' - click one to play"
                                  + ("   (signed out: browser cookies unreadable - use Sign in at the top right)"
                                     if note else ""))
        elif view["tab"] == "upnext":
            items = list(upnext["items"])
            search_status.set(upnext["status"])
        else:
            items = list(recent)
            search_status.set(f"{len(items)} recently played - click one to play it again" if items
                              else "Videos you play show up here.")
        for i, r in enumerate(items):
            build_row(i, r, recent_row=view["tab"] == "recent")
        threading.Thread(target=load_thumbs, args=(gen, list(enumerate(items))), daemon=True).start()
        highlight_result()

    def add_recent(url, title):
        """Remember a video that just started playing (newest first, one entry per video)."""
        key = video_key(url)
        old = next((r_ for r_ in recent if video_key(r_["url"]) == key), {})
        meta = state.get("meta") or {}
        vid = key[3:] if key.startswith("yt:") else None
        local = not url.lower().startswith(("http://", "https://"))
        entry = {"url": url, "id": vid, "title": title or old.get("title") or os.path.basename(url),
                 "channel": meta.get("channel") or old.get("channel")
                 or (f"Local file  ·  {os.path.basename(os.path.dirname(url)) or os.path.dirname(url)}" if local else ""),
                 "duration": meta.get("duration") or old.get("duration") or "",
                 "views": meta.get("views") or old.get("views") or 0, "t": time.time()}
        recent[:] = [entry] + [r_ for r_ in recent if video_key(r_["url"]) != key][:59]
        persist()
        if view["tab"] == "recent":
            render_list()

    def recent_set_duration(dur):
        key = video_key(state["url"])
        for r_ in recent:
            if video_key(r_["url"]) == key and not r_.get("duration") and dur:
                r_["duration"] = fmt_time(dur).split(".")[0]
                persist()
                return

    def remove_recent(url):
        recent[:] = [r_ for r_ in recent if video_key(r_["url"]) != video_key(url)]
        persist()
        render_list()

    def clear_recent():
        if recent and messagebox.askyesno(APP_NAME, "Clear the recently played list?\n\n(Your clips are kept.)"):
            recent.clear()
            persist()
            render_list()

    TW, TH = px(168), px(94)
    rows: list = []

    def build_row(i, r, recent_row=False):
        row = tk.Frame(inner, bg=BG, cursor="hand2")
        row.pack(fill="x", pady=px(4))
        th = tk.Canvas(row, width=TW, height=TH, bg=BG, highlightthickness=0)
        th.pack(side="left")
        ph = aa_image(("thumbph", TW, TH), TW, TH, lambda k: _rrect(k, 0, 0, TW, TH, px(8), fill="#262626"))
        if ph:
            th.create_image(0, 0, image=ph, anchor="nw")
        else:
            th.create_rectangle(0, 0, TW, TH, fill="#262626", width=0)
        if r.get("duration"):
            f = F(8, True)
            tw, bh, m = f.measure(r["duration"]) + px(10), px(17), px(5)
            badge = aa_image(("badge", tw, bh), tw, bh, lambda k: _rrect(k, 0, 0, tw, bh, px(4), fill="#000000"))
            if badge:
                th.create_image(TW - m - tw, TH - m - bh, image=badge, anchor="nw", tags="badge")
            else:
                th.create_rectangle(TW - m - tw, TH - m - bh, TW - m, TH - m, fill="#000000", width=0, tags="badge")
            th.create_text(TW - m - tw / 2, TH - m - bh / 2, text=r["duration"], fill="white", font=f, tags="badge")
        txt = tk.Frame(row, bg=BG)
        txt.pack(side="left", fill="both", expand=True, padx=(px(10), px(26) if recent_row else 0))
        t = tk.Label(txt, text=r["title"], bg=BG, fg=TXT, font=F(10, True, r["title"]), anchor="nw",
                     justify="left", wraplength=px(215))
        t.pack(fill="x")
        # wrap titles to the space the sidebar really has (a fixed wraplength cut long titles off)
        txt.bind("<Configure>", lambda e, t=t: t.configure(wraplength=max(px(80), e.width - px(4)))
                 if abs(int(t.cget("wraplength")) - (e.width - px(4))) > 2 else None)
        ch_ = r.get("channel") or ""
        c = tk.Label(txt, text=ch_, bg=BG, fg=SUB, font=F(9, False, ch_), anchor="w")
        c.pack(fill="x", pady=(px(4), 0))
        if recent_row:
            n_clips = len(clips_by_url.get(video_key(r["url"])) or [])
            bits = [f"{n_clips} clip{'s' if n_clips != 1 else ''}" if n_clips else "", fmt_ago(r.get("t"))]
            info = "  •  ".join(b_ for b_ in bits if b_)
        else:
            info = fmt_views(r.get("views")) or r.get("info") or ""
        v = tk.Label(txt, text=info, bg=BG, fg=CLIP if recent_row and "clip" in info else SUB, font=F(9), anchor="w")
        v.pack(fill="x")
        widgets = (row, th, txt, t, c, v)
        if recent_row:
            rm = icon_button(row, "close", lambda u=r["url"]: remove_recent(u), size=26, bg=BG, fg=SUB,
                             hover="#3a3a3a", tip="Remove from Recent", icon_size=12)
            rm.place(relx=1.0, x=-px(2), y=px(2), anchor="ne")

        def paint(bg):
            for w in (row, txt, t, c, v, th):
                w.configure(bg=bg)
            if recent_row:
                rm.configure(bg=bg)
        for w in widgets:
            w.bind("<Enter>", lambda e: paint(SURF2) if state.get("hl") != i else None)
            w.bind("<Leave>", lambda e: paint(BG) if state.get("hl") != i else None)
            w.bind("<Button-1>", lambda e, r=r: play(r["url"], meta_info=r))
        rows.append((i, r, paint, th))

    def highlight_result():
        state["hl"] = None
        for i, r, paint, _ in rows:
            on = bool(state["url"]) and (r["url"] == state["url"] or (r.get("id") and r["id"] in state["url"]))
            paint("#263850" if on else BG)
            if on:
                state["hl"] = i

    def load_thumbs(gen, items):
        from concurrent.futures import ThreadPoolExecutor

        def one(it):
            i, r = it
            if gen != search_gen[0]:
                return
            key_ = r.get("id") or r.get("url")
            if not key_:
                return
            png = thumb_png.get(key_)
            if not png:
                png = fetch_thumb_png(r["id"], TW, TH) if r.get("id") else local_thumb_png(r["url"], TW, TH)
            if png:
                thumb_png[key_] = png
                q.put(("thumb", (gen, i, png)))
        with ThreadPoolExecutor(6) as ex:
            list(ex.map(one, items))

    def put_thumb(gen, i, png):
        if gen != search_gen[0]:
            return
        for j, _, _, th in rows:
            if j == i:
                try:
                    img = tk.PhotoImage(data=base64.b64encode(png).decode("ascii"))
                except tk.TclError:
                    return
                thumbs[i] = img
                th.delete("thumbimg")
                th.create_image(0, 0, image=img, anchor="nw", tags="thumbimg")
                th.tag_raise("badge")
                return

    # =========================================================== suggestions: Up next + Home
    upnext = {"items": [], "status": "Videos like the one you're watching show up here.", "for": None, "gen": 0}

    def load_upnext(url):
        """Fill the Up next tab with the watch page's related videos (YouTube videos only)."""
        key = video_key(url)
        if not key.startswith("yt:") or key == upnext["for"]:
            return
        upnext.update(items=[], status="Finding videos like this one...", **{"for": key})
        upnext["gen"] += 1
        gen, ck = upnext["gen"], cookie_settings()
        if view["tab"] == "upnext":
            render_list()

        def work():
            try:
                items, err = youtube_feed("related", ck, key[3:]), None
            except Exception as ex:  # noqa: BLE001
                items, err = [], str(ex).replace("ERROR: ", "")[-200:]

            def done():
                if gen != upnext["gen"]:
                    return
                upnext["items"] = items
                upnext["status"] = (f"Could not get suggestions: {err}" if err else
                                    f"{len(items)} videos like this one - click one to play" if items
                                    else "YouTube had no suggestions for this video.")
                if view["tab"] == "upnext":
                    render_list()
            q.put(("call", done))
        threading.Thread(target=work, daemon=True).start()

    GW, GGAP = px(300), px(16)
    GH = GW * 9 // 16
    hv = {"items": [], "cards": [], "cols": 0, "gen": 0, "loaded": False, "imgs": {}}
    home_png: dict[str, bytes] = {}

    def show_home():
        if state["fs"]:
            return
        if not state.get("home"):
            state["home"] = True
            for w in (pbox, meta, card):
                w.pack_forget()
            home.pack(fill="both", expand=True, before=status_lbl)
            if state["url"] and not getp("pause"):
                setp("pause", True)
                state["home_paused"] = True
        if state["url"]:
            back_chip.pack(side="right", padx=(px(8), 0))
        else:
            back_chip.pack_forget()
        root.title(APP_NAME)
        load_home()

    def hide_home():
        if not state.get("home"):
            return
        state["home"] = False
        home.pack_forget()
        pbox.pack(fill="both", expand=True, before=status_lbl)
        meta.pack(fill="x", pady=(px(12), 0), before=status_lbl)
        card.pack(fill="x", pady=(px(12), 0), before=status_lbl)
        if state["title"]:
            root.title(f"{state['title']} - {APP_NAME}")
        if state.pop("home_paused", False):
            setp("pause", False)

    def load_home(force=False):
        if hv["loaded"] and not force:
            return
        hv["loaded"] = True
        hv["gen"] += 1
        gen, ck = hv["gen"], cookie_settings()
        home_sub.set("Loading your recommendations...")
        last = next((r_ for r_ in recent if video_key(r_["url"]).startswith("yt:")), None)

        def work():
            note, err, items = "", None, []
            try:
                items = youtube_feed("home", ck)
                if len(items) < 4 and last:           # signed out: YouTube's home page is empty
                    items = youtube_feed("related", ck, video_key(last["url"])[3:])
                    note = f"Videos like “{last.get('title') or 'your last video'}”"
                elif len(items) >= 4:
                    note = "Recommended for you" if any(ck.values()) else "Recommended"
            except Exception as ex:  # noqa: BLE001
                err = str(ex).replace("ERROR: ", "")[-200:]

            def done():
                if gen != hv["gen"]:
                    return
                if err:
                    hv["loaded"] = False                  # try again next time
                    home_sub.set("Could not load recommendations: " + err)
                elif not items:
                    home_sub.set("Sign in (top right) to see your YouTube recommendations - or search above.")
                else:
                    home_sub.set(note + ("   ·   sign in (top right) for your own recommendations"
                                         if not any(ck.values()) else ""))
                render_home(items)
            q.put(("call", done))
        threading.Thread(target=work, daemon=True).start()

    def render_home(items):
        for w in hin.winfo_children():
            w.destroy()
        hv["items"], hv["cards"], hv["cols"], hv["imgs"] = list(items), [], 0, {}
        hc.yview_moveto(0)
        for r in items:
            hv["cards"].append(build_card(r))
        layout_home()
        gen = hv["gen"]
        threading.Thread(target=load_home_thumbs, args=(gen, list(enumerate(items))), daemon=True).start()

    def build_card(r):
        cd = tk.Frame(hin, bg=BG, cursor="hand2")
        th = tk.Canvas(cd, width=GW, height=GH, bg=BG, highlightthickness=0)
        th.pack(anchor="w")
        ph = aa_image(("thumbph", GW, GH), GW, GH, lambda k: _rrect(k, 0, 0, GW, GH, px(12), fill="#262626"))
        if ph:
            th.create_image(0, 0, image=ph, anchor="nw")
        else:
            th.create_rectangle(0, 0, GW, GH, fill="#262626", width=0)
        if r.get("duration"):
            f = F(9, True)
            tw, bh, m = f.measure(r["duration"]) + px(10), px(19), px(7)
            bcol = "#cc0000" if r["duration"] == "LIVE" else "#000000"
            badge = aa_image(("badge", tw, bh, bcol), tw, bh, lambda k: _rrect(k, 0, 0, tw, bh, px(4), fill=bcol))
            if badge:
                th.create_image(GW - m - tw, GH - m - bh, image=badge, anchor="nw", tags="badge")
            else:
                th.create_rectangle(GW - m - tw, GH - m - bh, GW - m, GH - m, fill=bcol, width=0, tags="badge")
            th.create_text(GW - m - tw / 2, GH - m - bh / 2, text=r["duration"], fill="white", font=f, tags="badge")
        tf_ = F(11, True, r["title"])
        t = tk.Label(cd, text=clamp_lines(r["title"], tf_, GW - px(8)), bg=BG, fg=TXT, font=tf_,
                     anchor="nw", justify="left")
        t.pack(fill="x", pady=(px(10), 0))
        ch_ = r.get("channel") or ""
        c = tk.Label(cd, text=ch_, bg=BG, fg=SUB, font=F(10, False, ch_), anchor="w")
        c.pack(fill="x", pady=(px(4), 0))
        v = tk.Label(cd, text=r.get("info") or "", bg=BG, fg=SUB, font=F(10), anchor="w")
        v.pack(fill="x")
        ws = (cd, th, t, c, v)

        def paint(bg):
            for w in ws:
                w.configure(bg=bg)
        for w in ws:
            w.bind("<Enter>", lambda e: paint(SURF))
            w.bind("<Leave>", lambda e: paint(BG))
            w.bind("<Button-1>", lambda e, r=r: open_suggested(r))
        Tooltip(t, r["title"])
        cd.thumb = th
        return cd

    def layout_home(width=None):
        width = width or hc.winfo_width()
        cols = max(1, (width + GGAP) // (GW + GGAP))
        if cols == hv["cols"] and hv["cards"] and hv["cards"][0].winfo_manager():
            return
        hv["cols"] = cols
        for i, cd in enumerate(hv["cards"]):
            cd.grid(row=i // cols, column=i % cols, sticky="nw", padx=(0, GGAP if i % cols < cols - 1 else 0),
                    pady=(0, px(22)))

    def hc_configure(e):
        used = min(e.width, max(1, (e.width + GGAP) // (GW + GGAP)) * (GW + GGAP) - GGAP)
        hc.coords(hin_win, max(0, (e.width - used) // 2), 0)       # centre the grid
        layout_home(e.width)
    hc.bind("<Configure>", hc_configure)

    def open_suggested(r):
        view["tab"] = "upnext"                       # like YouTube: the watch page lists what's next
        state.pop("home_paused", None)
        play(r["url"], meta_info=r)
        render_list()

    def load_home_thumbs(gen, items):
        from concurrent.futures import ThreadPoolExecutor

        def one(it):
            i, r = it
            if gen != hv["gen"]:
                return
            png = home_png.get(r["id"]) or fetch_thumb_png(r["id"], GW, GH)
            if png:
                home_png[r["id"]] = png
                q.put(("call", lambda: put_home_thumb(gen, i, png)))
        with ThreadPoolExecutor(6) as ex_:
            list(ex_.map(one, items))

    def put_home_thumb(gen, i, png):
        if gen != hv["gen"] or i >= len(hv["cards"]):
            return
        th = hv["cards"][i].thumb
        try:
            img = tk.PhotoImage(data=base64.b64encode(png).decode("ascii"))
        except tk.TclError:
            return
        hv["imgs"][i] = img
        th.delete("thumbimg")
        th.create_image(0, 0, image=img, anchor="nw", tags="thumbimg")
        th.tag_raise("badge")

    q_entry.bind("<Return>", go_search)

    # =========================================================== keys (not while typing)
    def arrow(direction: int, shift: bool):
        """Frame mode: one frame (Shift: 10 frames). Otherwise: paused -> one frame, playing -> 5 s
        (Shift: 1 s)."""
        if not (player and getp("duration")):
            return
        if state.get("frames"):
            if not getp("pause"):
                setp("pause", True)
            if shift:
                fps = getp("container_fps") or getp("estimated_vf_fps") or 30.0
                try:
                    player.seek(direction * 10.0 / float(fps), reference="relative", precision="exact")
                except Exception:
                    pass
            else:
                cmd("frame_step" if direction > 0 else "frame_back_step")
        elif not shift and getp("pause"):
            cmd("frame_step" if direction > 0 else "frame_back_step")
        else:
            rel_seek(direction * (1 if shift else 5))

    def toggle_frames():
        state["frames"] = not state.get("frames")
        frames_btn.set_active(state["frames"])
        if state["frames"]:
            setp("pause", True)
            status_var.set("Frame-by-frame mode: ← → one frame, Shift+← → 10 frames, I / O mark on the exact frame"
                           "  (E to leave)")
        else:
            status_var.set("Frame-by-frame mode off")
        refresh_clips()

    def key(e):
        if isinstance(e.widget, tk.Entry):
            return
        k, shift = e.keysym.lower(), bool(e.state & 0x1)
        if zed["on"]:
            if k in ("z", "escape", "return"):
                zoom_edit(False)
                return "break"
            if k in ("delete", "backspace"):
                zoom_del_key()
                return "break"
        if k in ("bracketleft", "bracketright"):
            zoom_jump(-1 if k == "bracketleft" else 1)
            return "break"
        acts = {"space": toggle, "k": toggle, "m": toggle_mute, "comma": lambda: cmd("frame_back_step"),
                "period": lambda: cmd("frame_step"), "i": mark_in, "o": mark_out, "l": loop_toggle,
                "delete": del_clip, "f": toggle_fullscreen, "z": zoom_edit, "c": toggle_mixer,
                "e": toggle_frames, "s": take_screenshot,
                "left": lambda: arrow(-1, shift), "right": lambda: arrow(1, shift),
                "j": lambda: rel_seek(-10)}
        if state["edit"] is not None and k in ("escape", "return"):
            edit_clip(state["edit"])
            return "break"
        if k == "escape" and state["fs"]:
            toggle_fullscreen()
            return "break"
        if k in acts:
            acts[k]()
            return "break"
    root.bind_all("<KeyPress>", key)
    root.bind_all("<Control-o>", lambda e: (open_file(), "break")[1])
    root.bind_all("<Control-O>", lambda e: (open_file(), "break")[1])
    # Click toggles pause immediately (like YouTube); a double click undoes that toggle so it
    # only switches fullscreen.
    video.bind("<Button-1>", lambda e: (root.focus_set(), toggle()))
    video.bind("<Double-Button-1>", lambda e: (toggle(), toggle_fullscreen()))
    zs_lbl.bind("<Button-1>", lambda e: (root.focus_set(), toggle()))
    zs_lbl.bind("<Double-Button-1>", lambda e: (toggle(), toggle_fullscreen()))

    # =========================================================== loop
    def persist():
        keep = {u: c for u, c in clips_by_url.items() if c}
        save_json(VIEWER_SETTINGS, {"geometry": root.geometry() if not state["fs"] else st.get("geometry"),
                                    "geometry_scale": UI["scale"],
                                    "query": query_var.get(), "quality": qual_var.get(), "source": src_var.get(),
                                    "cache_ahead": cache_on[0], "rtx_upscale": rtx_on[0],
                                    "volume": vol_val[0], "clips": keep,
                                    "zooms": {u: z for u, z in zooms_by_url.items() if z}, "extract": ex, "recent": recent, "searches": searches,
                                    "last_dir": st.get("last_dir"),
                                    **({"account": st["account"]} if st.get("account") else {})})

    tick_n = [0]
    last_pause = [None]

    def tick():
        try:
            while True:
                kind, val = q.get_nowait()
                if kind == "results":
                    show_results(*val)
                elif kind == "xlog":
                    status_var.set(str(val)[-240:])
                elif kind == "xprog":
                    draw_prog((val[0] or 0) / 100.0)
                    t_, room = str(val[1]), max(px(80), prog_lbl.winfo_width() - px(6))
                    while len(t_) > 4 and F(9).measure(t_) > room:       # trim to the pixels there are
                        t_ = t_[:-2].rstrip() + "…" if not t_.endswith("…") else t_[:-3].rstrip() + "…"
                    prog_var.set(t_)
                elif kind == "xdone":
                    extract_finished(files=val)
                elif kind == "xerr":
                    extract_finished(err=val)
                elif kind == "call":
                    val()
                elif kind == "thumb":
                    put_thumb(*val)
                elif kind == "status":
                    status_var.set(val[-240:])
                elif kind == "resolved":
                    load_stream(*val)
                elif kind == "resolve_err":
                    if val[0] == load_gen[0]:
                        if val[2]:
                            signin_retry_gen[0] = val[0]
                        show_msg("Could not get the video stream:\n\n" + val[1])
                        title_var.set("")
                        status_var.set(val[1].splitlines()[0][:240])
                elif kind == "error":
                    show_msg("Playback failed:\n" + val + "\n\n(the stream link may have expired - play it again)")
                elif kind == "loaded":
                    show_msg("")
                    if rtx_on[0]:
                        apply_rtx()                  # on or off by this video's resolution
                    setp("pause", False)
                    state["ready"] = True
        except queue.Empty:
            pass
        if player:
            state["pos"] = getp("time_pos")
            state["dur"] = getp("duration")
            if state["dur"] and state.get("ready") and not state.get("dur_saved"):
                state["dur_saved"] = True
                recent_set_duration(state["dur"])
            buf = "   buffering..." if getp("paused_for_cache") else ""
            if tick_n[0] % 2 == 0:
                ahead, buffered[:] = cache_ranges()
                update_cache_chip(ahead if state.get("ready") else None)
            if state.get("frames"):
                fr = getp("estimated_frame_number")
                time_var.set(f"{fmt_precise(state['pos'] or 0)} / {fmt_time(state['dur'] or 0).split('.')[0]}"
                             + (f"   ·   frame {fr}" if fr is not None else "") + buf)
            else:
                time_var.set(f"{fmt_time(state['pos'] or 0).split('.')[0]} / "
                             f"{fmt_time(state['dur'] or 0).split('.')[0]}{buf}")
            pz = bool(getp("pause")) or not state["dur"]
            if pz != last_pause[0]:
                play_btn.set_icon("play" if pz else "pause")
                last_pause[0] = pz
            draw_seek()
            if zed["on"]:
                if not getp("pause"):
                    zoom_edit(False)                 # playing again: leave the editor
                elif state["pos"] is not None and (zed["t"] is None or abs(state["pos"] - zed["t"]) > 1e-4):
                    zoom_grab()                      # stepped / seeked: show the new frame
            zsharp_tick()
            sync_mixer_range()
            if tick_n[0] % 4 == 0:
                vol_btn.set_icon("mute" if getp("mute") or vol_val[0] == 0 else "volume")
                draw_vol()
        tick_n[0] += 1
        if tick_n[0] % 60 == 0:
            update_account()
        root.after(150, tick)

    def on_close():
        persist()
        zsharp_stop()
        cleanup_bgm()
        reset_mixer(cleanup=True)
        try:
            if player:
                player.terminate()
        except Exception:
            pass
        root.destroy()
    root.protocol("WM_DELETE_WINDOW", on_close)

    # =========================================================== start
    if mpvmod:
        try:
            make_player()
            show_msg("Search above or paste a YouTube link.\n\n"
                     "Space play/pause   ·   ← → seek   ·   , . frame step\n"
                     "I / O mark a clip   ·   L loop it   ·   C channel mixer   ·   F full screen")
        except Exception as err_:  # noqa: BLE001
            mpv_err = f"mpv failed to start: {err_}"
            player = None
    if not player:
        apply_cache()                           # chip look only
        show_msg(mpv_err + "\n\nClick 'Install player' (downloads libmpv, ~30 MB), then restart the viewer.")

        def do_install(_e=None):
            def work():
                try:
                    if import_mpv()[0] is None and "python-mpv" in mpv_err:
                        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "mpv"], **_no_window())
                    msg = install_libmpv(log=lambda m: q.put(("status", m)))
                    q.put(("status", msg + " - restart the viewer"))
                except Exception as ex:  # noqa: BLE001
                    q.put(("status", "install failed: " + str(ex)))
            threading.Thread(target=work, daemon=True).start()
        pill_button(video, "Install player", do_install, bg=RED, hover="#cc0029", fg="white",
                    parent_bg="black").place(relx=0.5, rely=0.72, anchor="center")
    def ensure_deno():
        if not yc or yc.js_runtime_available():
            return

        def work():
            try:
                q.put(("status", yc.install_deno(log=lambda m: q.put(("status", m)))))
            except Exception as ex_:  # noqa: BLE001
                q.put(("status", f"Could not set up Deno ({ex_}) - signed-in playback may fail; "
                                 "install it with: winget install DenoLand.Deno"))
        threading.Thread(target=work, daemon=True).start()
    root.after(1500, ensure_deno)
    render_list()
    update_account()
    refresh_extract()
    refresh_clips()
    draw_vol()
    tick()
    volume_tick()
    root.after(5000, lambda: update_ytdlp(lambda m: q.put(("status", m))))
    if not initial_url:
        show_home()
    if initial_url:
        root.after(300, lambda: play(initial_url))
    elif query_var.get().strip() and not looks_like_url(query_var.get()):
        root.after(300, go_search)
    root.mainloop()


def main():
    import argparse
    ap = argparse.ArgumentParser(description="YtubeCatcher - YouTube player + clip extractor")
    ap.add_argument("url", nargs="?", help="video to open")
    ap.add_argument("--install-libmpv", action="store_true", help="download libmpv-2.dll next to this file")
    ap.add_argument("--install-deno", action="store_true", help="download deno.exe (JS runtime for yt-dlp)")
    a = ap.parse_args()
    if a.install_deno:
        yc = catcher()
        print(yc.install_deno() if yc and not yc.js_runtime_available() else "Deno already available")
        return
    if a.install_libmpv:
        print(install_libmpv())
        return
    run_gui(a.url)


if __name__ == "__main__":
    main()
