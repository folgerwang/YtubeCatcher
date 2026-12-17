"""ClearZoom: zoom into a moving rectangle of a video and upscale it back to full size with Real-ESRGAN.

The rectangle is given as key frames (time, x, y, w), all fractions of the source frame: (x, y) is the
top-left corner, w the width; the height is the same fraction of the frame height, so the rectangle keeps
the video's aspect ratio. Between key frames it moves and resizes linearly; before the first and after
the last key it holds still.

Used by ytubeviewer.py (Extract > Video with ClearZoom on), which runs it as a child process:
    python clearzoom.py --src in.mp4 --dst out.mp4 --keys "[[t, x, y, w], ...]" [--t0 s] [--t1 s] [--model video]
Progress goes to stdout as lines "P <fraction> <text>". Needs PyTorch (install_clearzoom.bat).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import queue
import re
import subprocess
import sys
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "models")
_REL = "https://github.com/xinntao/Real-ESRGAN/releases/download/"
MODELS = {   # key: (label, file, url, architecture)
    "video": ("RealBasicVSR (video, sharpest)", "RealBasicVSR_x4.pth",
              "https://download.openmmlab.com/mmediting/restorers/real_basicvsr/"
              "realbasicvsr_c64b20_1x30x8_lr5e-5_150k_reds_20211104-52f77c2c.pth", "vsr"),
    "clear": ("RealESRNet x4 (clear, natural)", "RealESRNet_x4plus.pth", _REL + "v0.1.1/RealESRNet_x4plus.pth",
              "rrdb23"),
    "fast": ("Real-ESRGAN general (fast)", "realesr-general-x4v3.pth", _REL + "v0.2.5.0/realesr-general-x4v3.pth",
             "srvgg"),
    "best": ("Real-ESRGAN x4plus (best, slow)", "RealESRGAN_x4plus.pth", _REL + "v0.1.0/RealESRGAN_x4plus.pth",
             "rrdb23"),
    "anime": ("Real-ESRGAN anime", "RealESRGAN_x4plus_anime_6B.pth",
              _REL + "v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth", "rrdb6"),
}
# the general model alone denoises hard and smears fine detail (grass, hair, text); blending its weights
# with the "weak denoise" twin, like Real-ESRGAN's own --denoise_strength, keeps the picture crisp
WDN = ("realesr-general-wdn-x4v3.pth", _REL + "v0.2.5.0/realesr-general-wdn-x4v3.pth")
DENOISE = 0.5                     # 1 = the plain general model (strong denoise), 0 = weak denoise only
# "clear" is Real-ESRGAN's fidelity-trained twin (no GAN): it sharpens edges and removes compression mush
# without painting over grass, hair or shirt numbers. A little plain bicubic mixed in keeps the texture
# natural. Picked by a test loop on real footage (shrink the zoom box by the zoom factor, upscale it back,
# score against the real pixels): it beat the GAN models and bicubic on SSIM and edge similarity.
# "video" (the default) is RealBasicVSR, a video model: it lines up neighbouring frames and pools their
# detail, so it recovers real sharpness (player outlines, shirt numbers) from compressed footage where the
# single-frame models can only stretch ("clear") or smear ("fast", "best").
BLEND = {"clear": 0.3}            # share of plain bicubic mixed into the network's output
MIN_W = 0.05                      # smallest rectangle: 5% of the frame (20x zoom)


# --------------------------------------------------------------------------- key frames
def clamp_rect(x: float, y: float, w: float) -> tuple[float, float, float]:
    w = max(MIN_W, min(1.0, w))
    return max(0.0, min(1.0 - w, x)), max(0.0, min(1.0 - w, y)), w


def rect_at(keys: list, t: float) -> tuple[float, float, float] | None:
    """(x, y, w) at time t, interpolated between the sorted key frames; None when there are no keys."""
    if not keys:
        return None
    if t <= keys[0][0]:
        return tuple(keys[0][1:4])
    if t >= keys[-1][0]:
        return tuple(keys[-1][1:4])
    for (ta, *a), (tb, *b) in zip(keys, keys[1:]):
        if ta <= t <= tb:
            f = (t - ta) / (tb - ta) if tb > ta else 1.0
            return tuple(a[i] + (b[i] - a[i]) * f for i in range(3))
    return tuple(keys[-1][1:4])


# --------------------------------------------------------------------------- networks (Real-ESRGAN)
def _build(arch: str):
    import torch
    from torch import nn
    from torch.nn import functional as F

    class SRVGGNetCompact(nn.Module):
        def __init__(self, num_feat=64, num_conv=32, upscale=4):
            super().__init__()
            self.upscale = upscale
            self.body = nn.ModuleList([nn.Conv2d(3, num_feat, 3, 1, 1), nn.PReLU(num_parameters=num_feat)])
            for _ in range(num_conv):
                self.body.append(nn.Conv2d(num_feat, num_feat, 3, 1, 1))
                self.body.append(nn.PReLU(num_parameters=num_feat))
            self.body.append(nn.Conv2d(num_feat, 3 * upscale * upscale, 3, 1, 1))
            self.upsampler = nn.PixelShuffle(upscale)

        def forward(self, x):
            out = x
            for m in self.body:
                out = m(out)
            return self.upsampler(out) + F.interpolate(x, scale_factor=self.upscale, mode="nearest")

    class RDB(nn.Module):
        def __init__(self, nf=64, gc=32):
            super().__init__()
            self.conv1 = nn.Conv2d(nf, gc, 3, 1, 1)
            self.conv2 = nn.Conv2d(nf + gc, gc, 3, 1, 1)
            self.conv3 = nn.Conv2d(nf + 2 * gc, gc, 3, 1, 1)
            self.conv4 = nn.Conv2d(nf + 3 * gc, gc, 3, 1, 1)
            self.conv5 = nn.Conv2d(nf + 4 * gc, nf, 3, 1, 1)
            self.lrelu = nn.LeakyReLU(0.2, inplace=True)

        def forward(self, x):
            x1 = self.lrelu(self.conv1(x))
            x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
            x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
            x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
            return self.conv5(torch.cat((x, x1, x2, x3, x4), 1)) * 0.2 + x

    class RRDB(nn.Module):
        def __init__(self, nf=64, gc=32):
            super().__init__()
            self.rdb1, self.rdb2, self.rdb3 = RDB(nf, gc), RDB(nf, gc), RDB(nf, gc)

        def forward(self, x):
            return self.rdb3(self.rdb2(self.rdb1(x))) * 0.2 + x

    class RRDBNet(nn.Module):
        def __init__(self, num_block=23, nf=64, gc=32):
            super().__init__()
            self.conv_first = nn.Conv2d(3, nf, 3, 1, 1)
            self.body = nn.Sequential(*[RRDB(nf, gc) for _ in range(num_block)])
            self.conv_body = nn.Conv2d(nf, nf, 3, 1, 1)
            self.conv_up1 = nn.Conv2d(nf, nf, 3, 1, 1)
            self.conv_up2 = nn.Conv2d(nf, nf, 3, 1, 1)
            self.conv_hr = nn.Conv2d(nf, nf, 3, 1, 1)
            self.conv_last = nn.Conv2d(nf, 3, 3, 1, 1)
            self.lrelu = nn.LeakyReLU(0.2, inplace=True)

        def forward(self, x):
            feat = self.conv_first(x)
            feat = feat + self.conv_body(self.body(feat))
            feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode="nearest")))
            feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode="nearest")))
            return self.conv_last(self.lrelu(self.conv_hr(feat)))

    if arch == "srvgg":
        return SRVGGNetCompact()
    return RRDBNet(num_block=23 if arch == "rrdb23" else 6)


def _download(url: str, dst: str, log):
    import urllib.request
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    log(f"downloading {os.path.basename(dst)} (one time)...")
    tmp = dst + ".part"
    with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b)
    os.replace(tmp, dst)


def _weights(path: str) -> dict:
    import torch
    sd = torch.load(path, map_location="cpu", weights_only=True)
    return sd.get("params_ema") or sd.get("params") or sd


class Upscaler:
    """Real-ESRGAN x4 on the GPU (fp16) when CUDA is there, else on the CPU (slow)."""

    def __init__(self, model: str = "video", log=print):
        import torch
        label, fname, url, arch = MODELS.get(model, MODELS["video"])
        path = os.path.join(MODEL_DIR, fname)
        if not os.path.isfile(path):
            _download(url, path, log)
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.dev.type == "cuda" else torch.float32
        self.label = label + ("" if self.dev.type == "cuda" else " on CPU - slow")
        self.blend = BLEND.get(model, 0.0)
        self.vsr = arch == "vsr"
        if self.vsr:
            if HERE not in sys.path:
                sys.path.insert(0, HERE)
            import realbasicvsr
            self.net = realbasicvsr.load(path, self.dev, self.dtype)
            return
        net = _build(arch)
        sd = _weights(path)
        if arch == "srvgg" and DENOISE < 1:
            wdn = os.path.join(MODEL_DIR, WDN[0])
            try:
                if not os.path.isfile(wdn):
                    _download(WDN[1], wdn, log)
                sd2 = _weights(wdn)
                sd = {k: DENOISE * v + (1 - DENOISE) * sd2[k] for k, v in sd.items()}
            except Exception as e:  # noqa: BLE001  (offline: the plain model still works)
                log(f"weak-denoise model unavailable ({e}); using the plain model")
        net.load_state_dict(sd, strict=True)
        self.net = net.eval().to(self.dev, self.dtype)
        if self.dev.type == "cuda":
            self.net = self.net.to(memory_format=torch.channels_last)    # ~1.5x faster convolutions
        self.tile = 0 if arch == "srvgg" else 400          # the big model does 400 px tiles to bound VRAM

    def __call__(self, x):
        """x: 1x3xHxW float in [0, 1] on self.dev -> 1x3x4Hx4W."""
        import torch
        from torch.nn import functional as F
        out = self.video(x)[0] if self.vsr else self._run(x)
        if self.blend:
            with torch.inference_mode():
                out = out.mul_(1 - self.blend).add_(F.interpolate(x.float(), scale_factor=4, mode="bicubic")
                                                    .clamp_(0, 1).mul_(self.blend))
        return out

    def video(self, xs, emit=None):
        """Video model: xs = T x 3 x H x W in [0, 1] (one crop of consecutive frames) -> the 4x frames,
        passed to emit(i, frame) in order when given (else returned as a list)."""
        import torch
        from torch.nn import functional as F
        _, _, h, w = xs.shape
        ph, pw = max(0, 64 - h), max(0, 64 - w)             # the flow network needs 64 px
        outs = []
        if emit is None:
            emit = lambda i, o: outs.append(o)  # noqa: E731
        with torch.inference_mode():
            xs = xs.to(self.dev, self.dtype)
            if ph or pw:
                xs = F.pad(xs, (0, pw, 0, ph), mode="replicate")
            self.net(xs, lambda i, o: emit(i, o[:, :, :h * 4, :w * 4].float().clamp_(0, 1)))
        return outs

    def _run(self, x):
        import torch
        with torch.inference_mode():
            x = x.to(self.dtype)
            _, _, h, w = x.shape
            t = self.tile
            if not t or (h <= t and w <= t):
                return self.net(x).float().clamp_(0, 1)
            pad, s = 16, 4
            out = torch.empty((1, 3, h * s, w * s), device=x.device, dtype=torch.float32)
            for y0 in range(0, h, t):
                for x0 in range(0, w, t):
                    y1, x1 = min(y0 + t, h), min(x0 + t, w)
                    py0, px0, py1, px1 = max(0, y0 - pad), max(0, x0 - pad), min(h, y1 + pad), min(w, x1 + pad)
                    o = self.net(x[:, :, py0:py1, px0:px1]).float()
                    out[:, :, y0 * s:y1 * s, x0 * s:x1 * s] = o[:, :, (y0 - py0) * s:(y0 - py0 + y1 - y0) * s,
                                                                 (x0 - px0) * s:(x0 - px0 + x1 - x0) * s]
            return out.clamp_(0, 1)


def zoom_frame(up: Upscaler, frame, rect, out_w: int, out_h: int, enhance: bool = False):
    """frame: HxWx3 uint8 numpy -> out_h x out_w x 3 uint8 numpy of the rectangle (x, y, w fractions).
    enhance: run the model even where the rectangle is the whole frame (else that is passed through)."""
    H, W = frame.shape[:2]
    fx, fy, fw = rect
    return zoom_pixels(up, frame, fx * W, fy * H, fw * W, fw * H, out_w, out_h, whole=fw >= 0.999 and not enhance)


def zoom_pixels(up: Upscaler, frame, x: float, y: float, w: float, h: float, out_w: int, out_h: int,
                whole: bool = False):
    """Like zoom_frame, with the rectangle in (sub-pixel) source pixels."""
    import torch
    from torch.nn import functional as F
    H, W = frame.shape[:2]
    s = out_w / w                                          # output pixels per source pixel
    t = torch.from_numpy(frame).to(up.dev)
    if s <= 1.01 and whole:                                # no zoom here: pass the frame through
        if (W, H) == (out_w, out_h):
            return frame
        img = t.permute(2, 0, 1)[None].float() / 255
        return (F.interpolate(img, size=(out_h, out_w), mode="bicubic", antialias=True)
                .clamp_(0, 1)[0].permute(1, 2, 0).mul_(255).round_().byte().cpu().numpy())
    m = 4                                                  # margin so edge pixels get real context
    bx0, by0 = max(0, int(math.floor(x)) - m), max(0, int(math.floor(y)) - m)
    bx1, by1 = min(W, int(math.ceil(x + w)) + m), min(H, int(math.ceil(y + h)) + m)
    box = t[by0:by1, bx0:bx1].permute(2, 0, 1)[None].float() / 255
    return _sample(up(box), bx0, by0, x, y, w, h, out_w, out_h)


def _sample(sr, bx0: int, by0: int, x: float, y: float, w: float, h: float, out_w: int, out_h: int):
    """sr: the 4x upscale of the source box starting at (bx0, by0) -> the rectangle (x, y, w, h source
    pixels) as an out_h x out_w x 3 uint8 numpy frame."""
    import torch
    from torch.nn import functional as F
    s = out_w / w                                          # output pixels per source pixel
    bh, bw = sr.shape[2] // 4, sr.shape[3] // 4
    if s < 4:                                              # less than 4x needed: shrink with anti-aliasing
        sr = F.interpolate(sr, size=(max(1, round(bh * s)), max(1, round(bw * s))), mode="bicubic",
                           antialias=True)
    # sample the exact (sub-pixel) rectangle out of the upscaled box
    gw, gh = sr.shape[3], sr.shape[2]
    xs = ((x - bx0) + (torch.arange(out_w, device=sr.device) + 0.5) * (w / out_w)) * (gw / bw)
    ys = ((y - by0) + (torch.arange(out_h, device=sr.device) + 0.5) * (h / out_h)) * (gh / bh)
    gx = xs / gw * 2 - 1
    gy = ys / gh * 2 - 1
    grid = torch.stack(torch.meshgrid(gy, gx, indexing="ij")[::-1], dim=-1)[None]
    out = F.grid_sample(sr, grid.to(sr.dtype), mode="bicubic", padding_mode="border", align_corners=False)
    return out.clamp_(0, 1)[0].permute(1, 2, 0).mul_(255).round_().byte().cpu().numpy()


# --------------------------------------------------------------------------- video
def _probe(ffmpeg: str, src: str):
    r = subprocess.run([ffmpeg, "-hide_banner", "-i", src], capture_output=True, stdin=subprocess.DEVNULL,
                       **_no_window())
    err = r.stderr.decode("utf-8", "replace")
    m = re.search(r"Video:.*?\s(\d{2,5})x(\d{2,5})", err)
    if not m:
        raise RuntimeError("no video stream in " + src)
    fm = re.search(r"Video:.*?([\d.]+) fps", err) or re.search(r"Video:.*?([\d.]+) tbr", err)
    fps = float(fm.group(1)) if fm else 30.0
    for num, den in ((24000, 1001), (30000, 1001), (60000, 1001)):     # NTSC rates as exact fractions
        if abs(fps - num / den) < 0.01:
            return int(m.group(1)), int(m.group(2)), f"{num}/{den}", num / den
    return int(m.group(1)), int(m.group(2)), f"{fps:g}", fps


def _no_window() -> dict:
    return {"creationflags": 0x08000000} if os.name == "nt" else {}


def render(src: str, dst: str, keys: list, t0: float | None = None, t1: float | None = None,
           model: str = "video", ffmpeg: str | None = None, log=print, progress=lambda f, text: None,
           enhance: bool = False, volume: int | list = 100,
           deblur: bool = False, deblur_model: str = "reds",
           speed: float = 1.0, rife: bool = True, mute_audio: bool = False) -> str:
    """Write dst = src[t0:t1] with optional AI motion deblur, ClearZoom/Enhance, and AI slow-motion (RIFE).

    Pipeline order (all single-pass in memory, no intermediate re-encode):
      1. AI Motion Deblur (NAFNet) on source frames — strips shutter/action blur before tracking/slow-mo.
      2. ClearZoom / Enhance (RealBasicVSR / Real-ESRGAN) if keys or enhance are enabled.
      3. Slow-Motion (RIFE v4.26 AI frame interpolation or nearest-frame) when speed < 1.0.
    """
    import numpy as np
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    if ffmpeg is None:
        import ytubecatcher as yc
        ffmpeg = yc.find_ffmpeg()
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found")
    keys = sorted([float(k[0]), *clamp_rect(float(k[1]), float(k[2]), float(k[3]))] for k in keys)
    speed = max(0.05, min(1.0, float(speed or 1.0)))
    use_upscaler = bool(keys) or bool(enhance)
    use_deblur = bool(deblur)
    use_slowmo = speed < 0.999
    use_rife = use_slowmo and bool(rife)
    W, H, fps_s, fps = _probe(ffmpeg, src)
    out_w, out_h = W - W % 2, H - H % 2
    start = float(t0 or 0.0)
    trim = (["-ss", f"{start:.3f}"] if t0 else []) + (["-to", f"{t1:.3f}"] if t1 is not None else [])
    if t1 is not None:
        total = max(1, int((t1 - start) * fps))
    else:
        r = subprocess.run([ffmpeg, "-hide_banner", "-i", src], capture_output=True, **_no_window())
        dm = re.search(rb"Duration: (\d+):(\d+):([\d.]+)", r.stderr)
        total = max(1, int(((int(dm.group(1)) * 3600 + int(dm.group(2)) * 60 + float(dm.group(3))) - start) * fps)
                    if dm else 1)
    out_total = max(1, int(round(total / speed))) if use_slowmo else total

    vm = None
    deblurrer = None
    interp = None
    if use_deblur or use_slowmo:
        import videomotion as vm
    if use_deblur:
        progress(0.01, "Loading AI motion deblur model...")
        deblurrer = vm.Deblurrer(deblur_model, log)
    up = None
    if use_upscaler:
        progress(0.02, "Loading ClearZoom model...")
        up = Upscaler(model, log)
    if use_rife:
        progress(0.03, "Loading RIFE slow-motion model...")
        interp = vm.Interpolator(log)

    parts_desc = []
    if use_slowmo:
        parts_desc.append(f"Slow-Mo {speed:g}x" + (f" ({interp.label})" if interp else " (step)"))
    if deblurrer:
        parts_desc.append(f"Deblur ({deblurrer.label})")
    if up:
        parts_desc.append(f"ClearZoom ({up.label})" + (" + Enhance" if enhance else ""))
    stage_name = (" + ".join(
        (["Slow-Mo"] if use_slowmo else [])
        + (["Deblur"] if deblurrer else [])
        + (["ClearZoom"] if keys else (["Enhance"] if enhance else []))
    )) or "Video"
    log(f"{stage_name}: {W}x{H} @ {fps:.3f} fps — " + ", ".join(parts_desc))

    dec = subprocess.Popen([ffmpeg, "-v", "error", *trim, "-i", src, "-map", "0:v:0", "-vf", f"fps={fps_s}",
                            "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                           stdout=subprocess.PIPE, stdin=subprocess.DEVNULL, **_no_window())
    from ytubecatcher import volume_args
    vol_a = volume_args(volume, t0)
    if vm is not None:
        audio_opts = vm.combine_audio_args(vol_a, speed=speed, mute=mute_audio)
    else:
        audio_opts = ["-an"] if mute_audio else vol_a
    if audio_opts == ["-an"]:
        enc_cmd = [ffmpeg, "-v", "error", "-y",
                   "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{out_w}x{out_h}", "-r", fps_s, "-i", "-",
                   "-map", "0:v:0", "-an",
                   "-c:v", "libx264", "-preset", "veryfast", "-crf", "16", "-pix_fmt", "yuv420p",
                   "-movflags", "+faststart", dst]
    else:
        enc_cmd = [ffmpeg, "-v", "error", "-y",
                   "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{out_w}x{out_h}", "-r", fps_s, "-i", "-",
                   *trim, "-i", src, "-map", "0:v:0", "-map", "1:a:0?",
                   "-c:v", "libx264", "-preset", "veryfast", "-crf", "16", "-pix_fmt", "yuv420p",
                   *audio_opts, "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "-shortest", dst]
    enc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE, **_no_window())
    enc_err = []
    threading.Thread(target=lambda: enc_err.append(enc.stderr.read()), daemon=True).start()
    frames: queue.Queue = queue.Queue(maxsize=8)

    def reader():                                     # decode ahead while the GPU works
        n = W * H * 3
        while True:
            b = dec.stdout.read(n)
            if len(b) < n:
                frames.put(None)
                return
            frames.put(np.frombuffer(bytearray(b), np.uint8).reshape(H, W, 3))
    threading.Thread(target=reader, daemon=True).start()
    k = 0
    try:
        stream = _until_none(frames)
        if deblurrer is not None:
            stream = (deblurrer.deblur_frame(fr) for fr in stream)
        if up is not None:
            rect = lambda i: rect_at(keys, start + i / fps) or (0.0, 0.0, 1.0)  # noqa: E731
            stream = (_video_frames(up, stream, rect, W, H, out_w, out_h, enhance=enhance) if up.vsr else
                      (zoom_frame(up, fr, rect(i), out_w, out_h, enhance) for i, fr in enumerate(stream)))
        elif (W, H) != (out_w, out_h):
            stream = (fr[:out_h, :out_w] for fr in stream)
        if use_slowmo and vm is not None:
            stream = vm.slowmo_stream(stream, speed=speed, interp=interp)
        step_prog = 1 if (deblurrer is not None or up is not None) else 5
        for out in stream:
            enc.stdin.write(np.ascontiguousarray(out).tobytes())
            k += 1
            if k == 1 or k % step_prog == 0:
                progress(min(0.99, k / out_total), f"{stage_name} frame {k}/{out_total}")
        enc.stdin.close()
        if enc.wait() != 0:
            raise RuntimeError("encoder failed: " + (enc_err[0] if enc_err else b"").decode("utf-8", "replace")[-400:])
    except BaseException:
        for p in (dec, enc):
            try:
                p.kill()
            except Exception:
                pass
        try:
            os.remove(dst)
        except OSError:
            pass
        raise
    finally:
        dec.wait()
    progress(1.0, f"{stage_name} done - {k} frames")
    return dst


def _until_none(q: queue.Queue):
    while (fr := q.get()) is not None:
        yield fr


def _video_frames(up: Upscaler, src, rect, W: int, H: int, out_w: int, out_h: int, overlap: int = 5,
                  enhance: bool = False):
    """Video model over a stream of frames, in chunks. Each chunk is cropped to one box holding every
    frame's rectangle, and sees `overlap` extra frames on both sides so detail still flows across the
    chunk edges. Yields the output frames in order."""
    import torch
    buf: dict = {}                                    # frame index -> HxWx3 uint8
    n = 0                                             # frames read so far
    done = False

    def fill(upto):
        nonlocal n, done
        while not done and n < upto:
            fr = next(src, None)
            if fr is None:
                done = True
            else:
                buf[n] = fr
                n += 1

    budget = 1.5e9
    if up.dev.type == "cuda":                         # ~35% of the free VRAM, at most 8 GB (a 4090: ~29 whole
        budget = max(budget, min(8e9, 0.35 * torch.cuda.mem_get_info(up.dev)[0]))     # 1080p frames)
    a = 0
    while True:
        fill(a + 6)
        if a >= n:
            return
        # chunk length from the box size: the 64-channel fp16 features of every frame stay on the GPU
        fw_ = max(rect(i)[2] for i in range(a, n))
        core = max(6, min(30, int(budget / (64 * 2 * (fw_ * W + 16) * (fw_ * H + 16))) - 2 * overlap))
        fill(a + core + overlap)
        lo, hi, core_hi = max(0, a - overlap), n, min(n, a + core)
        rs = {i: rect(i) for i in range(lo, hi)}
        if not enhance and all(rs[i][2] >= 0.999 for i in range(a, core_hi)):
            for i in range(a, core_hi):               # no zoom here: pass the frames through
                yield zoom_frame(up, buf[i], rs[i], out_w, out_h)
        else:
            m = 8                                     # margin so edge pixels get real context
            bx0 = max(0, int(min(r[0] * W for r in rs.values())) - m)
            by0 = max(0, int(min(r[1] * H for r in rs.values())) - m)
            bx1 = min(W, int(math.ceil(max((r[0] + r[2]) * W for r in rs.values()))) + m)
            by1 = min(H, int(math.ceil(max((r[1] + r[2]) * H for r in rs.values()))) + m)
            xs = torch.stack([torch.from_numpy(buf[i][by0:by1, bx0:bx1]).permute(2, 0, 1)
                              for i in range(lo, hi)]).to(up.dev).float().div_(255)
            ready = []

            def emit(j, o):
                i = lo + j
                if a <= i < core_hi:
                    x, y, w = rs[i]
                    ready.append(_sample(o, bx0, by0, x * W, y * H, w * W, w * H, out_w, out_h))
            up.video(xs, emit)
            del xs
            if up.dev.type == "cuda":
                torch.cuda.empty_cache()              # chunk boxes differ in size: don't let the cache grow
            yield from ready
        for i in [i for i in buf if i < core_hi - overlap]:
            del buf[i]
        a = core_hi


def serve(model: str):
    """The viewer's paused-frame preview: one JSON request per stdin line
    {"src": image, "dst": image, "box": [x, y, w, h] (pixels of src), "w": out_w, "h": out_h};
    answers "OK" or "ERR <text>" per line. The model stays loaded between frames."""
    import numpy as np
    from PIL import Image
    up = Upscaler(model, log=lambda m: print("L " + m, flush=True))
    print("READY " + up.label, flush=True)
    for line in sys.stdin:
        try:
            r = json.loads(line)
            fr = np.array(Image.open(r["src"]).convert("RGB"))
            out = zoom_pixels(up, fr, *map(float, r["box"]), int(r["w"]), int(r["h"]))
            Image.fromarray(out).save(r["dst"])
            print("OK", flush=True)
        except Exception as e:  # noqa: BLE001
            print("ERR " + str(e).replace("\n", " "), flush=True)


def main():
    ap = argparse.ArgumentParser(description="ClearZoom / AI Motion Deblur / AI Slow-Motion video renderer")
    ap.add_argument("--src")
    ap.add_argument("--dst")
    ap.add_argument("--keys", help='JSON [[t, x, y, w], ...] (fractions of the frame)')
    ap.add_argument("--t0", type=float)
    ap.add_argument("--t1", type=float)
    ap.add_argument("--volume", type=json.loads, default=100)
    ap.add_argument("--model", default="video", choices=sorted(MODELS))
    ap.add_argument("--enhance", action="store_true", help="also restore frames that are not zoomed")
    ap.add_argument("--deblur", action="store_true", help="reduce motion blur with AI (NAFNet)")
    ap.add_argument("--deblur-model", default="reds", choices=["reds", "gopro", "fast"])
    ap.add_argument("--speed", type=float, default=1.0, help="slow-motion speed factor (< 1.0 slows down)")
    ap.add_argument("--no-rife", action="store_true", help="disable RIFE AI frame interpolation for slow motion")
    ap.add_argument("--mute-audio", action="store_true", help="mute audio track in exported video")
    ap.add_argument("--serve", action="store_true", help="preview server for the viewer (see serve())")
    a = ap.parse_args()
    if a.serve:
        serve(a.model)
        return
    keys = json.loads(a.keys or "[]")
    if not (a.src and a.dst and (keys or a.enhance or a.deblur or a.speed < 0.999)):
        ap.error("--src, --dst and at least one of --keys, --enhance, --deblur, or --speed < 1 are required")
    render(a.src, a.dst, keys, a.t0, a.t1, a.model,
           log=lambda m: print("L " + m, flush=True),
           progress=lambda f, text: print(f"P {f:.4f} {text}", flush=True),
           enhance=a.enhance, volume=a.volume,
           deblur=a.deblur, deblur_model=a.deblur_model,
           speed=a.speed, rife=(not a.no_rife), mute_audio=a.mute_audio)


if __name__ == "__main__":
    main()
