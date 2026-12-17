"""AI Motion Deblurring (NAFNet) and Smooth Slow-Motion Frame Interpolation (RIFE v4.26) in plain PyTorch.

No basicsr / mmediting / OpenCV dependencies: loads official pretrained weights directly into
lightweight PyTorch modules so clips exported in slow motion (or already-recorded slow-motion
footage) come out sharp, blur-free, and smooth at full frame rate.

Models (downloaded on first use into models/):
  - NAFNet-REDS-width64.pth  : real-world dynamic video motion blur + compression (default)
  - NAFNet-GoPro-width64.pth : strong fast-action / sports / handheld motion blur
  - NAFNet-GoPro-width32.pth : lighter, ~2.5x faster motion deblurring
  - rife_v4.26.safetensors   : RIFE v4.26 arbitrary-timestep AI frame interpolation (22.7 MB)
"""
from __future__ import annotations

import math
import os
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "models")

_HF_NAFNET = "https://huggingface.co/nyanko7/nafnet-models/resolve/main/"
DEBLUR_MODELS = {
    # key: (label, filename, url, width)
    "reds": ("NAFNet-REDS (video, best)", "NAFNet-REDS-width64.pth",
             _HF_NAFNET + "NAFNet-REDS-width64.pth", 64),
    "gopro": ("NAFNet-GoPro (strong action blur)", "NAFNet-GoPro-width64.pth",
              _HF_NAFNET + "NAFNet-GoPro-width64.pth", 64),
    "fast": ("NAFNet-GoPro Fast (lighter)", "NAFNet-GoPro-width32.pth",
             _HF_NAFNET + "NAFNet-GoPro-width32.pth", 32),
}

SLOWMO_SPEEDS = (0.5, 0.25, 0.2, 0.1)

RIFE_MODEL = (
    "RIFE v4.26",
    "rife_v4.26.safetensors",
    "https://huggingface.co/Comfy-Org/Frame-Interpolation/resolve/main/frame_interpolation/rife_v4.26.safetensors",
)


def _download(url: str, dst: str, log=print) -> str:
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    log(f"downloading {os.path.basename(dst)} (one time)...")
    tmp = dst + ".part"
    req = urllib.request.Request(url, headers={"User-Agent": "YtubeCatcher/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
            while True:
                b = r.read(1 << 20)
                if not b:
                    break
                f.write(b)
        os.replace(tmp, dst)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise
    return dst


def slowmo_atempo_filters(speed: float) -> list[str]:
    """Return a chain of ffmpeg atempo filters matching `speed` (each clamped inside [0.5, 2.0])."""
    if abs(speed - 1.0) < 1e-4:
        return []
    s = max(0.05, min(10.0, float(speed)))
    parts = []
    while s < 0.5:
        parts.append("atempo=0.5")
        s /= 0.5
    while s > 2.0:
        parts.append("atempo=2.0")
        s /= 2.0
    if abs(s - 1.0) > 1e-4:
        parts.append(f"atempo={s:.6f}")
    return parts


def combine_audio_args(vol_args: list[str], speed: float = 1.0, mute: bool = False) -> list[str]:
    """Combine volume_args + slow-motion atempo (or mute) into clean ffmpeg audio flags."""
    if mute:
        return ["-an"]
    chain = []
    if len(vol_args) == 2 and vol_args[0] == "-af":
        chain.append(vol_args[1])
    chain.extend(slowmo_atempo_filters(speed))
    return ["-af", ",".join(chain)] if chain else []


# --------------------------------------------------------------------------- NAFNet (Motion Deblur)
def _build_nafnet(width: int = 64, enc_blk_nums=(1, 1, 1, 28), middle_blk_num: int = 1,
                  dec_blk_nums=(1, 1, 1, 1)):
    import torch
    from torch import nn
    from torch.nn import functional as F

    class LayerNorm2d(nn.Module):
        def __init__(self, channels: int, eps: float = 1e-6):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(channels))
            self.bias = nn.Parameter(torch.zeros(channels))
            self.eps = eps

        def forward(self, x):
            u = x.mean(1, keepdim=True)
            s = (x - u).pow(2).mean(1, keepdim=True)
            x = (x - u) / torch.sqrt(s + self.eps)
            return self.weight.view(1, -1, 1, 1) * x + self.bias.view(1, -1, 1, 1)

    class SimpleGate(nn.Module):
        def forward(self, x):
            x1, x2 = x.chunk(2, dim=1)
            return x1 * x2

    class NAFBlock(nn.Module):
        def __init__(self, c: int, dw_expand: int = 2, ffn_expand: int = 2):
            super().__init__()
            dw_c = c * dw_expand
            self.conv1 = nn.Conv2d(c, dw_c, 1, 1, 0, bias=True)
            self.conv2 = nn.Conv2d(dw_c, dw_c, 3, 1, 1, groups=dw_c, bias=True)
            self.conv3 = nn.Conv2d(dw_c // 2, c, 1, 1, 0, bias=True)
            self.sca = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(dw_c // 2, dw_c // 2, 1, 1, 0, bias=True))
            self.sg = SimpleGate()
            ffn_c = c * ffn_expand
            self.conv4 = nn.Conv2d(c, ffn_c, 1, 1, 0, bias=True)
            self.conv5 = nn.Conv2d(ffn_c // 2, c, 1, 1, 0, bias=True)
            self.norm1 = LayerNorm2d(c)
            self.norm2 = LayerNorm2d(c)
            self.beta = nn.Parameter(torch.zeros((1, c, 1, 1)))
            self.gamma = nn.Parameter(torch.zeros((1, c, 1, 1)))

        def forward(self, inp):
            x = self.norm1(inp)
            x = self.conv1(x)
            x = self.conv2(x)
            x = self.sg(x)
            x = x * self.sca(x)
            x = self.conv3(x)
            y = inp + x * self.beta
            x = self.conv4(self.norm2(y))
            x = self.sg(x)
            x = self.conv5(x)
            return y + x * self.gamma

    class NAFNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.intro = nn.Conv2d(3, width, 3, 1, 1, bias=True)
            self.ending = nn.Conv2d(width, 3, 3, 1, 1, bias=True)
            self.encoders = nn.ModuleList()
            self.decoders = nn.ModuleList()
            self.ups = nn.ModuleList()
            self.downs = nn.ModuleList()
            chan = width
            for num in enc_blk_nums:
                self.encoders.append(nn.Sequential(*[NAFBlock(chan) for _ in range(num)]))
                self.downs.append(nn.Conv2d(chan, 2 * chan, 2, 2))
                chan *= 2
            self.middle_blks = nn.Sequential(*[NAFBlock(chan) for _ in range(middle_blk_num)])
            for num in dec_blk_nums:
                self.ups.append(nn.Sequential(nn.Conv2d(chan, chan * 2, 1, bias=False), nn.PixelShuffle(2)))
                chan //= 2
                self.decoders.append(nn.Sequential(*[NAFBlock(chan) for _ in range(num)]))
            self.padder_size = 2 ** len(self.encoders)

        def forward(self, inp):
            _, _, h, w = inp.shape
            mod = self.padder_size
            ph = (mod - h % mod) % mod
            pw = (mod - w % mod) % mod
            base = F.pad(inp, (0, pw, 0, ph), mode="reflect") if (ph or pw) else inp
            x = self.intro(base)
            encs = []
            for enc, down in zip(self.encoders, self.downs):
                x = enc(x)
                encs.append(x)
                x = down(x)
            x = self.middle_blks(x)
            for dec, up, skip in zip(self.decoders, self.ups, encs[::-1]):
                x = up(x)
                x = x + skip
                x = dec(x)
            x = self.ending(x) + base
            return x[:, :, :h, :w]

    return NAFNet()


class Deblurrer:
    """AI motion-blur reducer powered by NAFNet (CUDA bfloat16 when supported, else fp32)."""

    def __init__(self, model: str = "reds", log=print):
        import torch
        label, fname, url, width = DEBLUR_MODELS.get(model, DEBLUR_MODELS["reds"])
        path = os.path.join(MODEL_DIR, fname)
        if not os.path.isfile(path):
            _download(url, path, log)
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # NAFNet's SimpleGate multiplies channels and overflows fp16; bfloat16 matches fp32 range at ~2.4x speed
        bf16_ok = self.dev.type == "cuda" and getattr(torch.cuda, "is_bf16_supported", lambda: False)()
        self.dtype = torch.bfloat16 if bf16_ok else torch.float32
        self.label = label + ("" if self.dev.type == "cuda" else " on CPU - slow")
        net = _build_nafnet(width=width)
        sd = torch.load(path, map_location="cpu", weights_only=True)
        sd = sd.get("params") or sd.get("params_ema") or sd
        net.load_state_dict(sd, strict=True)
        self.net = net.eval().to(self.dev, self.dtype)
        if self.dev.type == "cuda":
            self.net = self.net.to(memory_format=torch.channels_last)
            free_gb = torch.cuda.mem_get_info(self.dev)[0] / 1e9
            # Full-frame up to 4K on >= 12 GB GPUs; otherwise smoothly feathered 1024 px tiles
            self.full_max_px = 8_600_000 if free_gb >= 12.0 else (2_300_000 if free_gb >= 6.0 else 1_100_000)
            self.tile = 1024
        else:
            self.full_max_px = 300_000
            self.tile = 512
        self.overlap = 64

    def _forward_patch(self, p):
        import torch
        if self.dev.type == "cuda":
            p = p.to(self.dtype, memory_format=torch.channels_last)
        else:
            p = p.to(self.dtype)
        return self.net(p).float().clamp_(0.0, 1.0)

    def _run_tiled(self, x):
        import torch
        _, _, h, w = x.shape
        t = self.tile
        ov = self.overlap
        step = max(128, t - ov)
        out = torch.zeros((1, 3, h, w), device=x.device, dtype=torch.float32)
        wmap = torch.zeros((1, 1, h, w), device=x.device, dtype=torch.float32)
        ys = list(range(0, max(1, h - t + 1), step))
        if ys[-1] + t < h:
            ys.append(max(0, h - t))
        xs = list(range(0, max(1, w - t + 1), step))
        if xs[-1] + t < w:
            xs.append(max(0, w - t))
        for y0 in ys:
            y1 = min(h, y0 + t)
            th = y1 - y0
            wy = torch.ones(th, device=x.device, dtype=torch.float32)
            if y0 > 0:
                r = min(ov, th // 2)
                wy[:r] = torch.linspace(0.05, 1.0, r, device=x.device)
            if y1 < h:
                r = min(ov, th // 2)
                wy[-r:] = torch.linspace(1.0, 0.05, r, device=x.device)
            for x0 in xs:
                x1 = min(w, x0 + t)
                tw = x1 - x0
                wx = torch.ones(tw, device=x.device, dtype=torch.float32)
                if x0 > 0:
                    r = min(ov, tw // 2)
                    wx[:r] = torch.linspace(0.05, 1.0, r, device=x.device)
                if x1 < w:
                    r = min(ov, tw // 2)
                    wx[-r:] = torch.linspace(1.0, 0.05, r, device=x.device)
                wt = (wy[:, None] * wx[None, :]).view(1, 1, th, tw)
                patch = self._forward_patch(x[:, :, y0:y1, x0:x1])
                out[:, :, y0:y1, x0:x1] += patch * wt
                wmap[:, :, y0:y1, x0:x1] += wt
        return (out / wmap.clamp_min_(1e-6)).clamp_(0.0, 1.0)

    def _run_tensor(self, x):
        """x: 1x3xHxW float32 in [0, 1] on self.dev -> 1x3xHxW float32 in [0, 1]."""
        import torch
        _, _, h, w = x.shape
        if h * w <= self.full_max_px:
            try:
                return self._forward_patch(x)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                self.full_max_px = 0
        return self._run_tiled(x)

    def deblur_frame(self, frame, strength: float = 1.0):
        """frame: HxWx3 uint8 RGB numpy -> HxWx3 uint8 RGB numpy."""
        import torch
        with torch.inference_mode():
            t = torch.from_numpy(frame).to(self.dev).permute(2, 0, 1)[None].float().div_(255.0)
            out = self._run_tensor(t)
            if strength < 0.999:
                s = max(0.0, min(1.0, float(strength)))
                out = t.mul_(1.0 - s).add_(out.mul_(s))
            return out[0].permute(1, 2, 0).mul_(255.0).round_().clamp_(0, 255).byte().cpu().numpy()


# --------------------------------------------------------------------------- RIFE v4.26 (Smooth Slow-Mo)
def _build_rife_v426():
    import torch
    from torch import nn
    from torch.nn import functional as F

    _grid_cache: dict = {}

    def warp(img, flow):
        key = (img.device, img.dtype, flow.shape[2], flow.shape[3])
        grid = _grid_cache.get(key)
        if grid is None:
            h, w = flow.shape[2], flow.shape[3]
            gx = torch.linspace(-1.0, 1.0, w, device=img.device, dtype=img.dtype).view(1, 1, 1, w).expand(1, 1, h, w)
            gy = torch.linspace(-1.0, 1.0, h, device=img.device, dtype=img.dtype).view(1, 1, h, 1).expand(1, 1, h, w)
            grid = torch.cat((gx, gy), 1)
            if len(_grid_cache) > 8:
                _grid_cache.clear()
            _grid_cache[key] = grid
        f = torch.cat((
            flow[:, 0:1] / ((img.shape[3] - 1.0) / 2.0),
            flow[:, 1:2] / ((img.shape[2] - 1.0) / 2.0),
        ), 1)
        g = (grid + f).permute(0, 2, 3, 1)
        return F.grid_sample(img, g, mode="bilinear", padding_mode="border", align_corners=True)

    def conv(cin, cout, k=3, s=1, p=1):
        return nn.Sequential(nn.Conv2d(cin, cout, k, s, p, bias=True), nn.LeakyReLU(0.2, True))

    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.cnn0 = nn.Conv2d(3, 16, 3, 2, 1)
            self.cnn1 = nn.Conv2d(16, 16, 3, 1, 1)
            self.cnn2 = nn.Conv2d(16, 16, 3, 1, 1)
            self.cnn3 = nn.ConvTranspose2d(16, 4, 4, 2, 1)
            self.relu = nn.LeakyReLU(0.2, True)

        def forward(self, x):
            x = self.relu(self.cnn0(x))
            x = self.relu(self.cnn1(x))
            x = self.relu(self.cnn2(x))
            return self.cnn3(x)

    class ResConv(nn.Module):
        def __init__(self, c: int):
            super().__init__()
            self.conv = nn.Conv2d(c, c, 3, 1, 1)
            self.beta = nn.Parameter(torch.ones((1, c, 1, 1)))
            self.relu = nn.LeakyReLU(0.2, True)

        def forward(self, x):
            return self.relu(self.conv(x) * self.beta + x)

    class IFBlock(nn.Module):
        def __init__(self, in_planes: int, c: int = 64):
            super().__init__()
            self.conv0 = nn.Sequential(conv(in_planes, c // 2, 3, 2, 1), conv(c // 2, c, 3, 2, 1))
            self.convblock = nn.Sequential(*[ResConv(c) for _ in range(8)])
            self.lastconv = nn.Sequential(nn.ConvTranspose2d(c, 52, 4, 2, 1), nn.PixelShuffle(2))

        def forward(self, x, flow=None, scale: float = 1.0):
            if scale != 1.0:
                x = F.interpolate(x, scale_factor=1.0 / scale, mode="bilinear", align_corners=False)
            if flow is not None:
                if scale != 1.0:
                    flow = F.interpolate(flow, scale_factor=1.0 / scale, mode="bilinear", align_corners=False) * (1.0 / scale)
                x = torch.cat((x, flow), 1)
            feat = self.convblock(self.conv0(x))
            tmp = self.lastconv(feat)
            if scale != 1.0:
                tmp = F.interpolate(tmp, scale_factor=scale, mode="bilinear", align_corners=False)
            return tmp[:, :4] * scale, tmp[:, 4:5], tmp[:, 5:]

    class IFNetV426(nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = nn.ModuleList([
                IFBlock(15, c=192),
                IFBlock(28, c=128),
                IFBlock(28, c=96),
                IFBlock(28, c=64),
                IFBlock(28, c=32),
            ])
            self.encode = Head()

        def forward_encoded(self, img0, img1, f0, f1, timestep: float = 0.5, scale: float = 1.0):
            ts = img0.new_full((img0.shape[0], 1, img0.shape[2], img0.shape[3]), float(timestep))
            scale_list = [16.0 / scale, 8.0 / scale, 4.0 / scale, 2.0 / scale, 1.0 / scale]
            warped0, warped1 = img0, img1
            flow = None
            mask = None
            feat = None
            for blk, sc in zip(self.blocks, scale_list):
                if flow is None:
                    flow, mask, feat = blk(torch.cat((img0, img1, f0, f1, ts), 1), None, scale=sc)
                else:
                    wf0 = warp(f0, flow[:, :2])
                    wf1 = warp(f1, flow[:, 2:4])
                    fd, mask, feat = blk(torch.cat((warped0, warped1, wf0, wf1, ts, mask, feat), 1), flow, scale=sc)
                    flow = flow + fd
                warped0 = warp(img0, flow[:, :2])
                warped1 = warp(img1, flow[:, 2:4])
            m = torch.sigmoid(mask)
            return (warped0 * m + warped1 * (1.0 - m)).clamp_(0.0, 1.0)

        def forward(self, img0, img1, timestep: float = 0.5, scale: float = 1.0):
            return self.forward_encoded(img0, img1, self.encode(img0), self.encode(img1), timestep, scale)

    return IFNetV426()


class Interpolator:
    """RIFE v4.26 arbitrary-timestep AI frame interpolator with scene-cut guard & pair caching."""

    def __init__(self, log=print):
        import torch
        from safetensors.torch import load_file
        label, fname, url = RIFE_MODEL
        path = os.path.join(MODEL_DIR, fname)
        if not os.path.isfile(path):
            _download(url, path, log)
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.dev.type == "cuda" else torch.float32
        self.label = label + ("" if self.dev.type == "cuda" else " on CPU - slow")
        net = _build_rife_v426()
        sd = load_file(path, device="cpu")
        net.load_state_dict(sd, strict=True)
        self.net = net.eval().to(self.dev, self.dtype)
        self._pair_cache = None

    @staticmethod
    def is_scene_cut(f0, f1, threshold: float = 0.28) -> bool:
        """Fast downsampled MAD scene-cut check so hard cuts snap cleanly instead of morphing."""
        a = f0[::8, ::8].astype("float32")
        b = f1[::8, ::8].astype("float32")
        return float(abs(a - b).mean() / 255.0) > threshold

    def _prepare_pair(self, f0, f1):
        import torch
        from torch.nn import functional as F
        key = (id(f0), id(f1))
        if self._pair_cache is not None and self._pair_cache[0] == key:
            return self._pair_cache[1]
        h, w = f0.shape[:2]
        scale = 0.5 if max(h, w) > 2000 else 1.0
        mod = int(round(64 / scale))
        ph = (mod - h % mod) % mod
        pw = (mod - w % mod) % mod
        t0 = torch.from_numpy(f0).to(self.dev).permute(2, 0, 1)[None].to(self.dtype).div_(255.0)
        t1 = torch.from_numpy(f1).to(self.dev).permute(2, 0, 1)[None].to(self.dtype).div_(255.0)
        if ph or pw:
            t0 = F.pad(t0, (0, pw, 0, ph), mode="replicate")
            t1 = F.pad(t1, (0, pw, 0, ph), mode="replicate")
        feat0 = self.net.encode(t0)
        feat1 = self.net.encode(t1)
        val = (t0, t1, feat0, feat1, h, w, scale, self.is_scene_cut(f0, f1))
        self._pair_cache = (key, val)
        return val

    def interpolate(self, f0, f1, timestep: float = 0.5):
        """f0, f1: HxWx3 uint8 RGB numpy, timestep in (0, 1) -> HxWx3 uint8 RGB numpy."""
        import torch
        if timestep <= 1e-4:
            return f0
        if timestep >= 1.0 - 1e-4:
            return f1
        with torch.inference_mode():
            t0, t1, feat0, feat1, h, w, scale, cut = self._prepare_pair(f0, f1)
            if cut:
                return f0 if timestep < 0.5 else f1
            mid = self.net.forward_encoded(t0, t1, feat0, feat1, timestep=timestep, scale=scale)[:, :, :h, :w]
            return mid.float()[0].permute(1, 2, 0).mul_(255.0).round_().clamp_(0, 255).byte().cpu().numpy()


def slowmo_stream(frames, speed: float = 1.0, interp: Interpolator | None = None):
    """Yield slow-motion frames from a frame iterator at `speed` (< 1.0 slows down).

    Uses exact continuous timestamp resampling: output frame k samples source time u = k * speed.
    Source frames falling on exact integers are emitted directly; fractional positions use RIFE
    interpolation when `interp` is given (else nearest frame).
    """
    if speed >= 0.999:
        yield from frames
        return
    it = iter(frames)
    f0 = next(it, None)
    if f0 is None:
        return
    idx = 0
    f1 = next(it, None)
    if f1 is None:
        yield f0
        return
    k = 0
    while True:
        u = k * speed
        i = int(math.floor(u))
        t = u - i
        while idx < i and f1 is not None:
            f0 = f1
            idx += 1
            f1 = next(it, None)
        if f1 is None:
            if i == idx and t < 1e-4:
                yield f0
            return
        if t < 1e-4:
            yield f0
        elif t > 1.0 - 1e-4:
            yield f1
        elif interp is not None:
            yield interp.interpolate(f0, f1, timestep=t)
        else:
            yield f0 if t < 0.5 else f1
        k += 1
