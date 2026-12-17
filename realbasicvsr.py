"""RealBasicVSR (Chan et al., CVPR 2022) in plain PyTorch, for ClearZoom.

A video super-resolution network: it aligns neighbouring frames with optical flow (SPyNet) and carries
detail forwards and backwards through the clip, so it recovers more than a single-frame upscaler and
stays steady from frame to frame. The layer names match mmediting's, so its released checkpoint loads
as-is (generator_ema weights)."""
import torch
from torch import nn
from torch.nn import functional as F


def flow_warp(x, flow, padding_mode="zeros"):
    _, _, h, w = x.shape
    gy, gx = torch.meshgrid(torch.arange(h, device=x.device, dtype=x.dtype),
                            torch.arange(w, device=x.device, dtype=x.dtype), indexing="ij")
    g = torch.stack((gx, gy), 2) + flow                      # n, h, w, 2
    g = torch.stack((2.0 * g[..., 0] / max(w - 1, 1) - 1.0, 2.0 * g[..., 1] / max(h - 1, 1) - 1.0), dim=3)
    return F.grid_sample(x, g, mode="bilinear", padding_mode=padding_mode, align_corners=True)


class ResidualBlockNoBN(nn.Module):
    def __init__(self, c=64):
        super().__init__()
        self.conv1 = nn.Conv2d(c, c, 3, 1, 1)
        self.conv2 = nn.Conv2d(c, c, 3, 1, 1)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return x + self.conv2(self.relu(self.conv1(x)))


class ResidualBlocksWithInputConv(nn.Module):
    def __init__(self, cin, c, n):
        super().__init__()
        self.main = nn.Sequential(nn.Conv2d(cin, c, 3, 1, 1), nn.LeakyReLU(0.1, inplace=True),
                                  nn.Sequential(*[ResidualBlockNoBN(c) for _ in range(n)]))

    def forward(self, x):
        return self.main(x)


class _Conv(nn.Module):
    def __init__(self, cin, cout, act=True):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 7, 1, 3)
        self.act = act

    def forward(self, x):
        x = self.conv(x)
        return F.relu(x, inplace=True) if self.act else x


class SPyNetBasicModule(nn.Module):
    def __init__(self):
        super().__init__()
        self.basic_module = nn.Sequential(_Conv(8, 32), _Conv(32, 64), _Conv(64, 32), _Conv(32, 16),
                                          _Conv(16, 2, act=False))

    def forward(self, x):
        return self.basic_module(x)


class SPyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.basic_module = nn.ModuleList([SPyNetBasicModule() for _ in range(6)])
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def compute_flow(self, ref, supp):
        n, _, h, w = ref.shape
        ref = [(ref - self.mean) / self.std]
        supp = [(supp - self.mean) / self.std]
        for _ in range(5):
            ref.append(F.avg_pool2d(ref[-1], 2, 2, count_include_pad=False))
            supp.append(F.avg_pool2d(supp[-1], 2, 2, count_include_pad=False))
        ref, supp = ref[::-1], supp[::-1]
        flow = ref[0].new_zeros(n, 2, h // 32, w // 32)
        for lv in range(len(ref)):
            up = flow if lv == 0 else F.interpolate(flow, scale_factor=2, mode="bilinear", align_corners=True) * 2.0
            flow = up + self.basic_module[lv](torch.cat(
                [ref[lv], flow_warp(supp[lv], up.permute(0, 2, 3, 1), padding_mode="border"), up], 1))
        return flow

    def forward(self, ref, supp):
        h, w = ref.shape[2:]
        hu, wu = -(-h // 32) * 32, -(-w // 32) * 32
        ref = F.interpolate(ref, size=(hu, wu), mode="bilinear", align_corners=False)
        supp = F.interpolate(supp, size=(hu, wu), mode="bilinear", align_corners=False)
        flow = F.interpolate(self.compute_flow(ref, supp), size=(h, w), mode="bilinear", align_corners=False)
        return torch.stack((flow[:, 0] * (w / wu), flow[:, 1] * (h / hu)), 1)


class PixelShufflePack(nn.Module):
    def __init__(self, cin, cout, s):
        super().__init__()
        self.s = s
        self.upsample_conv = nn.Conv2d(cin, cout * s * s, 3, 1, 1)

    def forward(self, x):
        return F.pixel_shuffle(self.upsample_conv(x), self.s)


class BasicVSRNet(nn.Module):
    def __init__(self, c=64, n=20):
        super().__init__()
        self.spynet = SPyNet()
        self.backward_resblocks = ResidualBlocksWithInputConv(c + 3, c, n)
        self.forward_resblocks = ResidualBlocksWithInputConv(c + 3, c, n)
        self.fusion = nn.Conv2d(c * 2, c, 1, 1, 0)
        self.upsample1 = PixelShufflePack(c, c, 2)
        self.upsample2 = PixelShufflePack(c, 64, 2)
        self.conv_hr = nn.Conv2d(64, 64, 3, 1, 1)
        self.conv_last = nn.Conv2d(64, 3, 3, 1, 1)
        self.c = c

    def flows(self, lrs):
        """lrs: t x 3 x h x w -> (forward, backward) flows, each (t-1) x 2 x h x w. SPyNet runs in fp32."""
        a, b = lrs[:-1].float(), lrs[1:].float()
        if not len(a):                                       # a single frame (paused preview): no motion
            return a, a
        with torch.autocast("cuda", enabled=False):
            sp = self.spynet.float()
            k = batch(a)
            bw = torch.cat([sp(a[i:i + k], b[i:i + k]) for i in range(0, len(a), k)])
            fw = torch.cat([sp(b[i:i + k], a[i:i + k]) for i in range(0, len(a), k)])
        return fw, bw

    def forward(self, lrs, emit):
        """lrs: t x 3 x h x w (one clip). emit(i, out_i) is called with each 1 x 3 x 4h x 4w frame in order,
        so the 4x frames never all sit in memory at once."""
        t, _, h, w = lrs.shape
        fw, bw = self.flows(lrs)
        dt = lrs.dtype
        back = [None] * t
        feat = lrs.new_zeros(1, self.c, h, w)
        for i in range(t - 1, -1, -1):
            if i < t - 1:
                feat = flow_warp(feat, bw[i:i + 1].permute(0, 2, 3, 1).to(dt))
            feat = self.backward_resblocks(torch.cat([lrs[i:i + 1], feat], 1))
            back[i] = feat
        feat = torch.zeros_like(feat)
        lrelu = lambda x: F.leaky_relu(x, 0.1, inplace=True)  # noqa: E731
        for i in range(t):
            cur = lrs[i:i + 1]
            if i > 0:
                feat = flow_warp(feat, fw[i - 1:i].permute(0, 2, 3, 1).to(dt))
            feat = self.forward_resblocks(torch.cat([cur, feat], 1))
            o = lrelu(self.fusion(torch.cat([back[i], feat], 1)))
            back[i] = None
            emit(i, self.head(o) + F.interpolate(cur, scale_factor=4, mode="bilinear", align_corners=False))

    def _head(self, o):
        lrelu = lambda x: F.leaky_relu(x, 0.1, inplace=True)
        o = lrelu(self.upsample1(o))
        o = lrelu(self.upsample2(o))
        return self.conv_last(lrelu(self.conv_hr(o)))

    def head(self, o, tile=256, pad=4):
        """The 4x upsampling layers, in tiles: at 4x they would need ~9 GB for a full 1080p frame."""
        _, _, h, w = o.shape
        if h <= tile and w <= tile:
            return self._head(o)
        out = o.new_empty(1, 3, h * 4, w * 4)
        for y0 in range(0, h, tile):
            for x0 in range(0, w, tile):
                y1, x1 = min(y0 + tile, h), min(x0 + tile, w)
                py0, px0, py1, px1 = max(0, y0 - pad), max(0, x0 - pad), min(h, y1 + pad), min(w, x1 + pad)
                r = self._head(o[:, :, py0:py1, px0:px1])
                out[:, :, y0 * 4:y1 * 4, x0 * 4:x1 * 4] = r[:, :, (y0 - py0) * 4:(y1 - py0) * 4,
                                                            (x0 - px0) * 4:(x1 - px0) * 4]
        return out


def batch(x) -> int:
    """Frames per batch for the cleaning / flow passes: ~5 megapixels, so full 1080p frames go two at a
    time. Bigger batches overflow a 24 GB card at 1080p, and on Windows the driver then spills into system
    RAM and everything runs ~5x slower."""
    return max(1, min(8, int(5e6 / (x.shape[-1] * x.shape[-2]))))


class RealBasicVSRNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.image_cleaning = nn.Sequential(ResidualBlocksWithInputConv(3, 64, 20), nn.Conv2d(64, 3, 3, 1, 1))
        self.basicvsr = BasicVSRNet(64, 20)

    def forward(self, lrs, emit):
        """lrs: t x 3 x h x w in [0, 1]; one cleaning pass (dynamic_refine_thres 255 -> always one)."""
        k = batch(lrs)
        clean = torch.cat([lrs[i:i + k] + self.image_cleaning(lrs[i:i + k]) for i in range(0, len(lrs), k)])
        self.basicvsr(clean, emit)


def load(path, device="cuda", dtype=torch.float16):
    sd = torch.load(path, map_location="cpu", weights_only=False)
    sd = sd.get("state_dict", sd)
    pre = "generator_ema." if any(k.startswith("generator_ema.") for k in sd) else "generator."
    sd = {k[len(pre):]: v for k, v in sd.items() if k.startswith(pre)} or sd
    net = RealBasicVSRNet()
    net.load_state_dict(sd, strict=True)
    net = net.eval().to(device, dtype)
    net.basicvsr.spynet.float()
    return net
