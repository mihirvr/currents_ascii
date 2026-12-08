"""currents.py - a moving ASCII recreation of the Currents cover art.

The picture is typed out in coloured ASCII characters: every cell gets the
printable character whose shape best matches the art under it, so the flow
lines come out as / \\ | ( ) and the ball as shaded @ % # * + = - : .
The art itself is generated in code: the ridged purple current in
perspective, the chrome ball sunk into it, the red dye stripe and the
turbulent wake. Only the wake (and the wavy stripe in it) moves; the
laminar flow upstream stays still. The video loops seamlessly.

    python currents.py                          # all formats: mp4 + png
    python currents.py --format square --still  # one still, quick look
    python currents.py --opacity 0.7 --grain 0.4
    python currents.py --style pixels           # smooth picture, no ASCII

Formats (the scene is extended to fill each one, never stretched):
    square  1080 x 1080   the cover
    wide    1920 x 1080   16:9 desktop wallpaper
    phone   1080 x 2340   Galaxy S23 FE (19.5:9)

Runs on the GPU through PyTorch (CUDA) when it can, else on the CPU with
numpy. Needs Pillow, plus ffmpeg (on PATH or via imageio-ffmpeg) or OpenCV.
"""
import argparse
import os
import shutil
import subprocess
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))

# -- geometry, in cover units (the cover is 450 x 450) ----------------------
VP = (-269.6, -311.7)               # every flow line is a ray from here
TH0 = 7.42                          # angle (deg) of the horizon ray
K = 104.7                           # line number = K * ln(angle - TH0)
BALL = (244.0, 305.0)               # chrome ball: centre and radius
BALL_R = 54.0
WATER = (244.0, 325.0, 60.0, 16.0)  # waterline ellipse: centre, half-width, half-depth
WATER_BACK = 70.0                   # how far the parted flow reaches behind it
SINK = (244.0, 322.0, 64.0, 16.0, 22.0)  # the ball is hidden below this arc (it sits in the flow)
LIP = 6.5                           # how far the lines lap over the ball's bottom
PITCH = np.radians(35)              # we look down at the surface this steeply
FOG_AT = (175.0, 0.0)               # the far surface fades to black past here
FOG_DIR = (-0.366, 0.931)           # ...across this direction

# -- look ---------------------------------------------------------------------
HW = 0.27                           # ridge half-width, fraction of an undisturbed line
TAIL_HW = 4.6                       # half-width of the wavy tail, cover units
LIGHT = np.array([-0.50, -0.62, 0.60]) / np.linalg.norm([-0.50, -0.62, 0.60])
PALETTE = {
    "GAP": (13, 4, 20), "RIDGE_DARK": (92, 62, 118), "RIDGE_LIT": (226, 210, 236),
    "FAR_DARK": (52, 32, 92), "FAR_LIT": (150, 118, 196), "SHINE": (255, 246, 255),
    "HAZE": (92, 62, 150)}
STRIPE = [  # colour of the dye stripe by distance downstream of the ball
    (-400, (228, 36, 46)), (-90, (232, 44, 70)), (-30, (242, 74, 140)),
    (25, (240, 70, 130)), (70, (236, 58, 96)), (110, (226, 44, 54)),
    (140, (238, 120, 34)), (165, (246, 190, 46)), (600, (246, 196, 50))]
TEXT_COLOUR = (243, 192, 46)

# -- ASCII ----------------------------------------------------------------------
CHARSET = "".join(chr(c) for c in range(32, 127))   # every printable ASCII character
RAMP = " .'`:,;!i+*vxzoaO0#%&@"          # smooth areas: light to heavy ink, no stripes
SMOOTH = 0.16                       # cells flatter than this use the ramp
GAIN = 1.00                         # how much ink a fully bright cell gets
FILL = 0.35                         # faint cell background in the cell's colour (0 = none)
LUMA = (0.30, 0.59, 0.11)

# -- motion -------------------------------------------------------------------
LOOP = 8.0                          # seconds; the wake pattern repeats exactly
WAKE_AMP = 12.0                     # how far the wake throws the lines
WAVES = [  # wavelength, direction (deg off downstream), weight, cycles per loop
    (74, 0, 1.00, 1), (50, 10, 0.70, 1), (35, -16, 0.45, 2), (26, 24, 0.20, 2),
    (58, 72, 0.45, 1), (37, -66, 0.28, 1)]          # last two: lines bunch / spread
CURLS = [(90, 60, 1.0, 1), (55, -55, 0.7, 1),     # twists at odd angles: hand-drawn,
         (41, 112, 0.6, 2), (67, -103, 0.5, 1), (33, 147, 0.35, 3)]  # less regular folds
PATCH = 135                         # size of calm / wild patches in the wake
FOLDS = [(30, 6, 0.60, 3), (22, -24, 0.45, 3), (38, 35, 0.40, 2)]  # tight folds by the ball
FOLD_REACH = 75                     # how far from the ball the tight folds reach
DROPS = 16                          # glossy droplets riding the wake

FORMATS = {   # pixel size, and the cover-unit point at the top-left corner
    "square": ((1080, 1080), (0.0, 0.0)),
    "wide": ((1920, 1080), (-175.0, 0.0)),
    "phone": ((1080, 2340), (0.0, -300.0)),
}


# -- array backend: the same maths on numpy (CPU) or torch (GPU) ----------------
class NumpyOps:
    name = "cpu (numpy)"
    sin, cos, exp, log, sqrt = np.sin, np.cos, np.exp, np.log, np.sqrt
    atan2, floor, abs, hypot = np.arctan2, np.floor, np.abs, np.hypot

    def arr(self, a):
        return np.asarray(a, np.float32)

    def clip(self, a, lo=None, hi=None):
        return np.clip(a, lo, hi)

    def where(self, c, a, b):
        return np.where(c, a, b)

    def grad(self, a, h):
        return np.gradient(a, h, h)                     # d/drow, d/dcol

    def mean(self, a, dims):
        return a.mean(axis=dims)

    def permute(self, a, dims):
        return a.transpose(dims)

    def zeros(self, shape):
        return np.zeros(shape, np.float32)

    def noise(self, shape, seed):
        return np.random.default_rng(seed).standard_normal(shape).astype(np.float32)

    def to_uint8(self, a):
        return np.uint8(np.clip(a, 0, 1) * 255 + 0.5)


class TorchOps:
    def __init__(self, device):
        import torch
        self.t, self.dev = torch, device
        self.name = f"gpu ({torch.cuda.get_device_name(device)})"
        for f in ("sin", "cos", "exp", "log", "sqrt", "floor", "abs", "hypot"):
            setattr(self, f, getattr(torch, f))
        self.atan2 = torch.atan2

    def arr(self, a):
        return self.t.as_tensor(np.asarray(a, np.float32), device=self.dev)

    def clip(self, a, lo=None, hi=None):
        return self.t.clamp(a, lo, hi)

    def where(self, c, a, b):
        return self.t.where(c, a, b)

    def grad(self, a, h):
        return self.t.gradient(a, spacing=h)

    def mean(self, a, dims):
        return a.mean(dim=dims)

    def permute(self, a, dims):
        return a.permute(dims)

    def zeros(self, shape):
        return self.t.zeros(shape, device=self.dev)

    def noise(self, shape, seed):
        g = self.t.Generator(device=self.dev).manual_seed(int(seed))
        return self.t.randn(shape, generator=g, device=self.dev)

    def to_uint8(self, a):
        return (a.clamp(0, 1) * 255 + 0.5).to(self.t.uint8).cpu().numpy()


def backend(device="auto"):
    if device in ("auto", "cuda"):
        try:
            import torch
            if torch.cuda.is_available():
                return TorchOps("cuda")
        except ImportError:
            pass
        if device == "cuda":
            sys.exit("--device cuda: no CUDA GPU found through PyTorch")
    return NumpyOps()


# -- the scene ------------------------------------------------------------------
def base_lines(o, x, y):
    """Line number of the undisturbed flow: whole numbers sit on ridges."""
    th = o.atan2(y - VP[1], x - VP[0]) * (180 / np.pi)
    return K * o.log(o.clip(th - TH0, 0.05))


def _np_lines(x, y):
    return base_lines(NumpyOps(), np.float64(x), np.float64(y))


def _vec(p):
    e = 1e-3
    return np.array([(_np_lines(p[0] + e, p[1]) - _np_lines(p[0] - e, p[1])) / (2 * e),
                     (_np_lines(p[0], p[1] + e) - _np_lines(p[0], p[1] - e)) / (2 * e)])


_g = _vec(BALL)
ACROSS = tuple(_g / np.linalg.norm(_g))         # across the flow, to higher line numbers
FLOW = (ACROSS[1], -ACROSS[0])                  # downstream, away from the vanishing point
if FLOW[0] * (BALL[0] - VP[0]) + FLOW[1] * (BALL[1] - VP[1]) < 0:
    FLOW = (-FLOW[0], -FLOW[1])
GW = tuple(_vec(WATER[:2]))                     # line gradient at the waterline centre
L_BALL = float(_np_lines(*BALL))
L_TOP = float(_np_lines(4.0, 0.0))              # where the stripe enters at the top
L_END = float(_np_lines(350.0, 450.0))          # where the yellow tail leaves


def smooth(o, a, b, v):
    u = o.clip((v - a) / (b - a), 0, 1)
    return u * u * (3 - 2 * u)


def along_across(x, y, cx, cy):
    ex, ey = x - cx, y - cy
    return ex * FLOW[0] + ey * FLOW[1], ex * ACROSS[0] + ey * ACROSS[1]


def stripe_colour(o, s):
    """Piecewise-linear colour ramp of the dye stripe."""
    col = o.arr(STRIPE[0][1]) / 255 + 0 * s[..., None]
    for (p0, c0), (p1, c1) in zip(STRIPE, STRIPE[1:]):
        step = o.arr(np.subtract(c1, c0)) / 255
        col = col + step * o.clip((s - p0) / (p1 - p0), 0, 1)[..., None]
    return col


def wake(o, x, y):
    """How turbulent the flow is here: 0 upstream / far away, 1 in the wake.

    The disturbance starts where the stream first meets the ball (its top,
    upstream face) and widens downstream from there.
    """
    s, lat = along_across(x, y, *BALL)
    width = 48 + 1.3 * o.clip(s + 50, 0)
    lat = lat - 0.6 * o.clip(s, 0)                      # the wake spreads to the lower left
    rx = x - BALL[0] - FLOW[0] * BALL_R
    ry = y - BALL[1] - FLOW[1] * BALL_R
    calm = 1 - 0.85 * o.exp(-(rx * rx + ry * ry) / 26 ** 2)  # tail leaves cleanly
    stripe = o.abs(base_lines(o, x, y) - L_BALL - (L_TOP - L_BALL) * o.clip(s / -382.0, 0))
    calm = calm * (1 - (1 - smooth(o, -20, 10, s)) * o.exp(-(stripe / 7.0) ** 2))  # stripe runs straight in
    lane = (1 - smooth(o, -10, 20, s)) * o.exp(-(lat / (0.9 * BALL_R)) ** 4)
    calm = calm * (1 - lane)                            # smooth straight upstream of the ball
    return smooth(o, -90, -30, s) * o.exp(-(lat / width) ** 2) * calm


def _direction(deg):
    a = np.radians(deg)
    return (FLOW[0] * np.cos(a) + ACROSS[0] * np.sin(a),
            FLOW[1] * np.cos(a) + ACROSS[1] * np.sin(a))


def warp(o, x, y, t, amp):
    """Throw sample points sideways in the wake. Periodic in t over LOOP."""
    ph = 2 * np.pi * t / LOOP
    s, lat = along_across(x, y, 0.0, 0.0)
    patch = 0.5 + 0.5 * o.sin(2 * np.pi * (s - 0.35 * lat) / PATCH - ph + 1.0)
    amp = amp * (0.25 + 1.05 * patch * patch)           # calm and wild patches
    qx, qy = x, y
    for k, (lam, deg, w, m) in enumerate(CURLS):        # curl the waves first
        dx, dy = (v * 2 * np.pi / lam for v in _direction(deg))
        a = o.sin(x * dx + y * dy - m * ph + 1.7 * k)
        c = o.cos(x * dy - y * dx + m * ph + 0.9 * k)
        qx = qx + 0.55 * amp * w * (a * ACROSS[0] + 0.6 * c * FLOW[0])
        qy = qy + 0.55 * amp * w * (a * ACROSS[1] + 0.6 * c * FLOW[1])
    side = 0.0
    for k, (lam, deg, w, m) in enumerate(WAVES):        # then meander sideways
        dx, dy = (v * 2 * np.pi / lam for v in _direction(deg))
        side = side + w * o.sin(qx * dx + qy * dy - m * ph + 2.3 * k)
    bx, by = x - BALL[0], y - BALL[1]
    near = o.exp(-(bx * bx + by * by) / FOLD_REACH ** 2)  # tight folds close to the ball
    stripe = o.abs(base_lines(o, x, y) - L_BALL - (L_TOP - L_BALL) * o.clip(
        (bx * FLOW[0] + by * FLOW[1]) / -382.0, 0))
    near = near * (1 - (1 - smooth(o, -20, 10, bx * FLOW[0] + by * FLOW[1]))
                   * o.exp(-(stripe / 7.0) ** 2))      # ...but not on the incoming stripe
    bs, bl = bx * FLOW[0] + by * FLOW[1], bx * ACROSS[0] + by * ACROSS[1]
    near = near * (1 - (1 - smooth(o, -10, 20, bs)) * o.exp(-(bl / (0.9 * BALL_R)) ** 4))
    for k, (lam, deg, w, m) in enumerate(FOLDS):
        dx, dy = (v * 2 * np.pi / lam for v in _direction(deg))
        side = side + 2.4 * near * w * o.sin(qx * dx + qy * dy - m * ph + 0.7 * k)
    return x + amp * side * ACROSS[0], y + amp * side * ACROSS[1]


def surface(o, x, y, t, px, density=1.0, stroke=None, speck=0.137):
    """Colour of the flowing surface at points x, y (cover units).

    t is None for the still, laminar layer; px is cover units per pixel.
    density > 1 draws only every n-th line (ASCII cells are wider than the
    cover's lines); stroke sets the ridge width in pixels; speck is the size of
    the haze grain (cover units; one character cell in ASCII mode).
    """
    P = {k: o.arr(v) / 255 for k, v in PALETTE.items()}
    hsh = o.sin(o.floor(x / speck) * 12.9898 + o.floor(y / (2 * speck)) * 78.233) * 43758.5453
    grain = hsh - o.floor(hsh)                          # fixed speckle, 0..1
    if t is None:
        wx, wy = x, y
    else:
        wx, wy = warp(o, x, y, t, WAKE_AMP * wake(o, x, y))
    L = base_lines(o, wx, wy)

    # part round the ball's waterline: flow round a circle, in the waterline's
    # own squashed frame (deep in front, shallow perspective at the back)
    cx, cy, a, b = WATER
    ex, ey = wx - cx, wy - cy
    bb = o.where(ey > 0, b + 0 * ey, WATER_BACK + 0 * ey)
    r2 = (ex / a) ** 2 + (ey / bb) ** 2
    rr = o.clip(r2, 1)
    lin = GW[0] * ex + GW[1] * ey                       # straight-flow line offset
    part = o.where(r2 >= 1, o.exp(-(rr - 1) / 5) / rr, o.sqrt(o.clip(r2, 0)))
    L = L - lin * part                                  # lines keep going under the ball

    gy, gx = o.grad(L, px)
    gn = o.hypot(gx, gy) + 1e-9                         # lines per cover unit
    fw = o.clip(gn * px, 1e-3)                          # lines per pixel
    r = o.hypot(wx - VP[0], wy - VP[1])
    th = o.atan2(wy - VP[1], wx - VP[0]) * (180 / np.pi) - TH0
    gn0 = K * 180 / np.pi / (o.clip(th, 0.05) * r)      # same, undisturbed
    hw = o.clip(HW * gn / gn0, 0.06, 0.40)              # ridges keep their real width
    Ld, fwd = L / density, fw / density
    if stroke:
        hw = o.clip(stroke / 2 * fwd, 0.02, 0.45)
    v = Ld - o.floor(Ld) - 0.5
    cov = o.clip((hw - o.abs(v)) / fwd + 0.5, 0, 1)     # anti-aliased ridge
    xr = o.clip(v / hw, -1, 1)
    nz = o.sqrt(1 - xr * xr)
    lam = o.clip(xr * (gx / gn * LIGHT[0] + gy / gn * LIGHT[1]) + nz * LIGHT[2], 0, 1)

    f = (x - FOG_AT[0]) * FOG_DIR[0] + (y - FOG_AT[1]) * FOG_DIR[1]
    near = smooth(o, -20, 300, f)[..., None]            # 0 far .. 1 close
    dark = P["FAR_DARK"] + (P["RIDGE_DARK"] - P["FAR_DARK"]) * near
    lit = P["FAR_LIT"] + (P["RIDGE_LIT"] - P["FAR_LIT"]) * near
    gloss = 0.75 * lam ** 36 + 0.06 * lam ** 6                 # wet sheen on the ridge tops
    ridge = (dark + (lit - dark) * lam[..., None]) * (0.55 + 0.45 * nz)[..., None]  # round edges
    ridge = ridge + P["SHINE"] * gloss[..., None]
    col = P["GAP"] + (ridge - P["GAP"]) * cov[..., None]
    mean = P["GAP"] + (dark + lit - 2 * P["GAP"]) * hw[..., None]
    tiny = smooth(o, 0.2, 0.9, fwd)[..., None]          # lines too fine to draw...
    col = col + (mean * (0.15 + 1.4 * grain ** 2)[..., None] - col) * tiny  # ...turn to grain

    d = o.sqrt(((x - cx) / a) ** 2 + ((y - cy) / o.where(y > cy, b + 0 * y, WATER_BACK + 0 * y)) ** 2)
    col = col * (1 - 0.35 * o.exp(-o.clip(d - 1, 0) * 12))[..., None]  # contact shadow

    s, _ = along_across(wx, wy, *BALL)                  # the dye stripe
    hw = 0.62 + 1.5 * o.exp(-((s + 38) / 26) ** 2) + 0.35 * smooth(o, 40, 140, s)
    up = L_BALL + (L_TOP - L_BALL) * o.clip(s / -382.0, 0)
    down = L_BALL + (L_END - L_BALL) * o.clip(s / 185.0, 0)
    dl = o.abs(L - o.where(s < 0, up, down))
    tail = smooth(o, 5, 45, s)                          # in the wake: even width
    dl = dl * (1 - tail) + dl / gn * hw / TAIL_HW * tail
    _, side = along_across(x, y, *BALL)
    hug = smooth(o, -30, -8, s) * (1 - smooth(o, 70, 92, s)) * smooth(o, 16, 28, side)
    hug = hug + smooth(o, -70, -45, s) * (1 - smooth(o, 15, 35, s)) * smooth(o, 8, 20, -side)
    hw = hw * (1 - o.clip(hug, 0, 1))                   # dye: left pool, out lower right
    edge = o.exp(-((dl - hw) / 0.35) ** 2) * (dl > hw)
    col = col * (1 - 0.85 * edge)[..., None]            # dark outline
    scov = o.clip((hw - dl) / fw + 0.5, 0, 1)
    scol = stripe_colour(o, s) * (1 - 0.35 * smooth(o, 0.5, 1.0, dl / o.clip(hw, 1e-3)))[..., None]
    col = col + (scol - col) * scov[..., None]

    vis = smooth(o, -5, 115, f)                         # far edge fades out
    haze = P["HAZE"] * (o.exp(-((f - 18) / 40) ** 2) * (0.35 + 0.9 * grain ** 3))[..., None]
    col = col * (vis ** 1.4)[..., None] + haze * (1 - 0.6 * vis)[..., None]
    return o.clip(col, 0, 1)


def ball(x, y):
    """The chrome ball (numpy, drawn once): RGB and alpha.

    Seen from above, it reflects bright sky and two lights at the top and the
    purple surface below its reflected horizon. Its bottom is hidden below
    the waterline, where it sinks into the flow.
    """
    nx, ny = (x - BALL[0]) / BALL_R, (y - BALL[1]) / BALL_R
    r2 = nx * nx + ny * ny
    nz = np.sqrt(np.clip(1 - r2, 0, 1))
    rx, ry, rz = 2 * nz * nx, 2 * nz * ny, 2 * nz * nz - 1      # reflected view ray
    up = -ry * np.cos(PITCH) + rz * np.sin(PITCH)               # height above horizon
    sky = 0.36 + 0.46 * np.clip(up, 0, 1) - 0.25 * np.clip(rx, 0, 1)
    stripes = 0.5 + 0.5 * np.sin(38 * ry + 8 * rx)                  # reflected ridges: arcs
    ground = (np.array([0.20, 0.17, 0.25]) * (0.88 + 0.25 * stripes)[..., None]
              - 0.08 * np.clip(rx, 0, 1)[..., None])          # the lilac ridges, reflected
    horizon = np.exp(-(up / 0.15) ** 2)
    blend = smooth(NumpyOps(), -0.35, 0.25, up)[..., None]       # ground below, sky above
    col = ground + (np.stack([sky] * 3, -1) - ground) * blend
    col = col * (1 - 0.18 * horizon)[..., None]                  # soft horizon band
    for lx, ly, lz, size, power in ((-0.78, -0.18, 0.59, 0.05, 0.75),
                                    (0.09, -0.76, 0.64, 0.010, 0.70)):
        d2 = (rx - lx) ** 2 + (ry - ly) ** 2 + (rz - lz) ** 2
        col = col + power * np.exp(-d2 / size)[..., None]        # the two lights
    rim = (1 - nz) ** 0.6 * (0.35 + 0.65 * np.clip(0.55 * nx + 0.85 * ny + 0.2, 0, 1))
    col = col * (1 - 0.75 * rim)[..., None]                       # round: dark edges
    pink = np.exp(-((nx + 0.95) / 0.16) ** 2) * (1 - np.clip(ny + 0.1, 0, 1))
    col = col + (np.array([0.92, 0.36, 0.60]) - col) * 0.7 * pink[..., None]  # pool reflected

    alpha = np.clip((1 - np.sqrt(r2)) * BALL_R * 2 + 0.5, 0, 1)
    cx, cy, a, b, tilt = SINK                                    # sunk below a tilted waterline
    c, s = np.cos(np.radians(tilt)), np.sin(np.radians(tilt))
    u, v = (x - cx) * c + (y - cy) * s, (y - cy) * c - (x - cx) * s
    front = b * np.sqrt(np.clip(1 - (u / a) ** 2, 0, 1))
    front = front - LIP * np.clip(np.sin(u / 5.0 + 1.3), 0, 1) ** 2 * (u < 25)  # lines lap over
    alpha = alpha * np.clip((front - v) * 2 + 0.5, 0, 1)
    return np.clip(col, 0, 1).astype(np.float32), alpha.astype(np.float32)


# -- ASCII ----------------------------------------------------------------------
def _font(size, bold=True):
    names = ("consolab.ttf", "consola.ttf") if bold else ("consola.ttf",)
    paths = [f"C:/Windows/Fonts/{n}" for n in names] + [
        "/System/Library/Fonts/Menlo.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"]
    for path in paths:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size=size)


class Ascii:
    """Types a picture out as coloured ASCII: one character per cell.

    Each cell gets the character whose shape and amount of ink best match
    the picture under it, drawn in the cell's colour on black.
    """

    def __init__(self, o, cw, ch):
        self.o, self.cw, self.ch = o, cw, ch
        size = ch
        while size > 4:                                 # biggest font that fits a cell
            font = _font(size)
            asc, desc = font.getmetrics()
            if font.getlength("M") <= cw and asc + desc <= ch * 1.12:
                break
            size -= 1
        glyphs = np.zeros((len(CHARSET), ch, cw), np.float32)
        for k, c in enumerate(CHARSET):
            im = Image.new("L", (cw, ch), 0)
            ImageDraw.Draw(im).text((cw / 2, ch / 2), c, font=font, fill=255, anchor="mm")
            glyphs[k] = np.asarray(im, np.float32) / 255
        ink = glyphs.reshape(len(CHARSET), -1).mean(1)
        ramp = np.array([CHARSET.index(c) for c in RAMP])
        order = np.argsort(ink[ramp])
        self.ramp_idx = o.arr(ramp[order]).long() if hasattr(o, 't') else ramp[order]
        self.ramp_ink = o.arr(ink[ramp][order] / ink[ramp].max())
        self.glyphs = o.arr(glyphs)
        self.feat = self._features(self.glyphs.reshape(len(CHARSET), -1))
        self.norm = (self.feat ** 2).sum(1)
        self.luma = o.arr(LUMA)

    def _features(self, px):
        """Coarse 2x4 block brightness (shape + amount of ink) plus fine detail."""
        n, cw, ch = px.shape[0], self.cw, self.ch
        img = px.reshape(n, ch, cw)[:, :ch // 4 * 4, :cw // 2 * 2]   # any cell size
        blocks = self.o.mean(img.reshape(n, 4, ch // 4, 2, cw // 2), (2, 4)).reshape(n, 8)
        cat = np.concatenate if isinstance(px, np.ndarray) else self.o.t.cat
        return cat([blocks, 0.12 * px], 1)

    def convert(self, img, titles=(), fill=FILL):
        """RGB picture (0..1) -> the same picture typed out in ASCII."""
        o, cw, ch = self.o, self.cw, self.ch
        rows, cols = img.shape[0] // ch, img.shape[1] // cw
        cells = img[:rows * ch, :cols * cw].reshape(rows, ch, cols, cw, 3)
        cells = o.permute(cells, (0, 2, 1, 3, 4)).reshape(rows * cols, ch * cw, 3)
        lum = cells @ self.luma
        w = lum * lum + 1e-6                            # colour of the bright parts
        colour = (cells * w[..., None]).sum(1) / w.sum(1)[:, None]
        colour = o.clip(colour * (0.92 / o.clip(colour @ self.luma, 0.02))[:, None], 0, 1)
        full = o.clip(colour @ self.luma, 0.05)         # brightness of a solid cell
        target = o.clip(lum / full[:, None], 0, 1) * GAIN
        score = 2 * self._features(target) @ self.feat.T - self.norm
        idx = score.argmax(1)                           # best-fitting character
        flat = (target.std(1) if hasattr(target, 'std') else target.std(1)) < SMOOTH
        level = target.mean(1) / GAIN                   # smooth cells: pick by ink
        pick = o.abs(level[:, None] - self.ramp_ink[None]).argmin(1)
        idx = o.where(flat & (level > 0.04), self.ramp_idx[pick], idx).reshape(rows, cols)
        shade = (target.mean(1) * fill).reshape(rows, cols, 1)  # background tint
        colour = colour.reshape(rows, cols, 3)
        for row, col, text, rgb in titles:              # titles are typed as text
            for k, c in enumerate(text):
                if 0 <= row < rows and 0 <= col + k < cols:
                    idx[row, col + k] = CHARSET.index(c)
                    colour[row, col + k] = o.arr(rgb)
                    shade[row, col + k] = 0
        ink = self.glyphs[idx][..., None]
        typed = (ink + (1 - ink) * shade[:, :, None, None, :]) * colour[:, :, None, None, :]
        out = o.zeros(img.shape)
        out[:rows * ch, :cols * cw] = o.permute(typed, (0, 2, 1, 3, 4)).reshape(
            rows * ch, cols * cw, 3)
        return out, idx


# -- whole frames -------------------------------------------------------------
class Scene:
    """One output format: precomputes the still parts, renders frames."""

    def __init__(self, name, o, scale=1.0, text=True, style="ascii", cell=5, density=1.3,
                 speed=2):
        (w, h), (x0, y0) = FORMATS[name]
        self.o, self.speed = o, int(speed)
        self.w, self.h = int(w * scale), int(h * scale)
        self.unit = self.h / 450 if name == "wide" else self.w / 450  # px per cover unit
        self.x0, self.y0, self.px = x0, y0, 1 / self.unit
        self.xs = np.float32(x0 + (np.arange(self.w) + 0.5) * self.px)
        self.ys = np.float32(y0 + (np.arange(self.h) + 0.5) * self.px)
        typed = style == "ascii"
        self.speck = cell * scale * self.px if typed else 0.137   # one character cell
        self.density = density if typed else 1.0
        self.stroke = 5.0 * scale if typed else None

        self.still = self._supersampled(2)
        self.ball_box, self.ball_rgb, self.ball_a = self._ball(3)
        X, Y = np.meshgrid(self.xs, self.ys)
        weight = np.clip((wake(NumpyOps(), X, Y) - 0.004) * 40, 0, 1)  # where frames differ
        rows, cols = np.nonzero(weight > 0)
        self.box = (rows.min(), rows.max() + 1, cols.min(), cols.max() + 1)
        r0, r1, c0, c1 = self.box
        self.weight = o.arr(weight[r0:r1, c0:c1, None])
        self.grid = [o.arr(a) for a in np.meshgrid(self.xs[c0:c1], self.ys[r0:r1])]
        self.ascii = Ascii(o, max(int(cell * scale), 3), max(int(2 * cell * scale), 6)) \
            if typed else None
        self.text = self._text() if text and not typed else None
        self.titles = self._typed_titles() if text and typed else ()
        rng = np.random.default_rng(7)                  # same droplets every run
        s0, l0 = rng.uniform(-10, 170, DROPS), rng.uniform(-110, 70, DROPS)
        self.drops = [(BALL[0] + s0[i] * FLOW[0] + l0[i] * ACROSS[0],
                       BALL[1] + s0[i] * FLOW[1] + l0[i] * ACROSS[1],
                       rng.uniform(2.8, 4.6), rng.uniform(0, 1)) for i in range(DROPS)]

    def _supersampled(self, ss, rows=96):
        o = self.o
        out = o.zeros((self.h, self.w, 3))
        sub = (np.arange(ss) + 0.5) / ss - 0.5
        xs = (self.xs[:, None] + sub[None] * self.px).ravel()
        stroke = self.stroke and self.stroke * ss
        for r in range(0, self.h, rows):
            ys = (self.ys[r:r + rows, None] + sub[None] * self.px).ravel()
            X, Y = (o.arr(a) for a in np.meshgrid(xs, ys))
            img = surface(o, X, Y, None, self.px / ss, self.density, stroke, self.speck)
            n = len(ys) // ss
            out[r:r + n] = o.mean(img.reshape(n, ss, self.w, ss, 3), (1, 3))
        return out

    def _ball(self, ss):
        u = self.unit
        r0 = max(int((BALL[1] - BALL_R - 2 - self.y0) * u), 0)
        r1 = min(int((BALL[1] + BALL_R + 2 - self.y0) * u), self.h)
        c0 = max(int((BALL[0] - BALL_R - 2 - self.x0) * u), 0)
        c1 = min(int((BALL[0] + BALL_R + 2 - self.x0) * u), self.w)
        sub = (np.arange(ss) + 0.5) / ss - 0.5
        X, Y = np.meshgrid((self.xs[c0:c1, None] + sub * self.px).ravel(),
                           (self.ys[r0:r1, None] + sub * self.px).ravel())
        rgb, a = ball(X, Y)
        n, m = r1 - r0, c1 - c0
        rgb = (rgb * a[..., None]).reshape(n, ss, m, ss, 3).sum(axis=(1, 3))
        a = a.reshape(n, ss, m, ss).sum(axis=(1, 3))
        rgb = rgb / np.maximum(a, 1e-6)[..., None]
        return (r0, r1, c0, c1), self.o.arr(rgb), self.o.arr((a / ss ** 2)[..., None])

    def _text(self):
        """The two titles in the cover's corners, as an RGBA layer (pixel style)."""
        layer = Image.new("RGBA", (self.w, self.h), (0, 0, 0, 0))
        font, u = _title_font(), self.unit
        for word, box_w, left in (("TAME IMPALA", 91, True), ("CURRENTS", 73, False)):
            big = Image.new("L", (2400, 300), 0)
            ImageDraw.Draw(big).text((10, 10), word, font=font, fill=255)
            big = big.crop(big.getbbox())
            size = (max(int(box_w * u), 1), max(int(7.2 * u), 1))
            x = int(19 * u) if left else self.w - int(20 * u) - size[0]
            layer.paste(Image.new("RGBA", size, TEXT_COLOUR + (255,)), (x, int(9 * u)),
                        big.resize(size, Image.LANCZOS))
        a = np.asarray(layer, np.float32) / 255
        return self.o.arr(a[..., :3]), self.o.arr(a[..., 3:])

    def _typed_titles(self):
        """Where the two titles go as typed characters (letters spaced out)."""
        u, cw, ch = self.unit, self.ascii.cw, self.ascii.ch
        row = int((9 + 3.6) * u / ch)
        left, right = "T A M E   I M P A L A", "C U R R E N T S"
        rgb = np.array(TEXT_COLOUR, np.float32) / 255
        return [(row, int(19 * u / cw), left, rgb),
                (row, (self.w - int(20 * u)) // cw - len(right), right, rgb)]

    def _droplets(self, img, t):
        """Small glossy beads that drift down the wake, fading in and out (loops)."""
        o = self.o
        r0, r1, c0, c1 = self.box
        X, Y = self.grid
        for x0, y0, rad, phase in self.drops:
            f = (phase + t * self.speed / LOOP) % 1.0
            fade = float(np.sin(np.pi * f)) ** 0.7
            cx, cy = x0 + FLOW[0] * 45 * f, y0 + FLOW[1] * 45 * f
            j0, j1 = int((cy - rad - 1 - self.y0) * self.unit) - r0, int((cy + rad + 1 - self.y0) * self.unit) - r0 + 1
            i0, i1 = int((cx - rad - 1 - self.x0) * self.unit) - c0, int((cx + rad + 1 - self.x0) * self.unit) - c0 + 1
            j0, i0 = max(j0, 0), max(i0, 0)
            if j1 <= j0 or i1 <= i0 or fade < 0.02:
                continue
            nx = (X[j0:j1, i0:i1] - cx) / rad
            ny = (Y[j0:j1, i0:i1] - cy) / rad
            d = o.sqrt(nx * nx + ny * ny)
            a = o.clip((1 - d) * rad * self.unit + 0.5, 0, 1) * fade
            rim = o.clip(0.6 * nx + 0.8 * ny, 0, 1) * o.clip(d, 0, 1) ** 2
            glint = o.exp(-((nx + 0.35) ** 2 + (ny + 0.4) ** 2) / 0.04)
            v = 0.05 + 0.55 * rim
            col = o.zeros(nx.shape + (3,))
            col[..., 0], col[..., 1], col[..., 2] = v * 0.80 + glint, v * 0.66 + glint, v + glint
            area = img[r0 + j0:r0 + j1, c0 + i0:c0 + i1]
            area += (o.clip(col, 0, 1) - area) * a[..., None]

    def frame(self, t, opacity=1.0, grain=0.0, index=0):
        """Frame at time t as uint8 RGB (numpy, on the CPU)."""
        o = self.o
        img = self.still.clone() if hasattr(self.still, "clone") else self.still.copy()
        r0, r1, c0, c1 = self.box
        moving = surface(o, self.grid[0], self.grid[1], t * self.speed, self.px,
                         self.density, self.stroke, self.speck)  # whole-number speed loops
        img[r0:r1, c0:c1] += (moving - img[r0:r1, c0:c1]) * self.weight
        self._droplets(img, t)
        b0, b1, d0, d1 = self.ball_box
        img[b0:b1, d0:d1] += (self.ball_rgb - img[b0:b1, d0:d1]) * self.ball_a
        if self.text is not None:
            rgb, a = self.text
            img += (rgb - img) * a
        if self.ascii is not None:
            img, _ = self.ascii.convert(img, self.titles)
        if opacity < 1:
            img = img * opacity
        if grain > 0:                       # film grain, fixed per frame so it loops
            img = img + grain * 0.12 * o.noise((self.h, self.w, 1), index)
        return o.to_uint8(img)


def _title_font():
    for path in ("C:/Windows/Fonts/swisseb.ttf", "C:/Windows/Fonts/bahnschrift.ttf",
                 "C:/Windows/Fonts/arialbd.ttf",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                 "/System/Library/Fonts/Supplemental/Arial Bold.ttf"):
        if os.path.exists(path):
            return ImageFont.truetype(path, 200)
    return ImageFont.load_default(size=200)


# -- video --------------------------------------------------------------------
class Writer:
    """Pipes RGB frames to ffmpeg: NVIDIA's encoder when asked, else x264.

    Falls back to OpenCV (mp4v) when there is no ffmpeg at all.
    """

    def __init__(self, path, size, fps, gpu=False):
        try:
            import imageio_ffmpeg
            exe = imageio_ffmpeg.get_ffmpeg_exe()
        except ImportError:
            exe = shutil.which("ffmpeg")
        self.proc = self.cv = None
        if exe:
            codec = ["-c:v", "libx264", "-preset", "slow", "-crf", "16"]
            if gpu and "h264_nvenc" in subprocess.run(
                    [exe, "-hide_banner", "-encoders"], capture_output=True, text=True).stdout:
                codec = ["-c:v", "h264_nvenc", "-preset", "p7", "-rc", "vbr",
                         "-cq", "17", "-b:v", "0"]
            cmd = [exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                   "-s", f"{size[0]}x{size[1]}", "-r", str(fps), "-i", "-", *codec,
                   "-pix_fmt", "yuv420p", "-movflags", "+faststart", path]
            self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
            self.codec = codec[1]
        else:
            import cv2
            self.cv = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
            self.codec = "mp4v (OpenCV)"

    def write(self, frame):
        if self.proc:
            self.proc.stdin.write(frame.tobytes())
        else:
            self.cv.write(np.ascontiguousarray(frame[..., ::-1]))

    def close(self):
        if self.proc:
            self.proc.stdin.close()
            if self.proc.wait():
                raise RuntimeError("ffmpeg failed")
        else:
            self.cv.release()


_worker = {}


def _init_worker(name, kw, opts):
    _worker.update(scene=Scene(name, NumpyOps(), **kw), **opts)


def _render(i):
    w = _worker
    return w["scene"].frame(i / w["fps"], w["opacity"], w["grain"], i).tobytes()


def main():
    ap = argparse.ArgumentParser(description="Moving ASCII recreation of the Currents cover.")
    ap.add_argument("--format", choices=list(FORMATS) + ["all"], default="all")
    ap.add_argument("--still", action="store_true", help="only write a PNG of frame 0")
    ap.add_argument("--opacity", type=float, default=1.0,
                    help="0..1, fades the art towards black (default 1 = as is)")
    ap.add_argument("--grain", type=float, default=0.0,
                    help="0..1, film grain on top (default 0 = none)")
    ap.add_argument("--style", choices=("ascii", "pixels"), default="ascii",
                    help="ascii (default): typed characters; pixels: smooth picture")
    ap.add_argument("--cell", type=int, default=5,
                    help="character width in pixels (height is double); smaller = finer")
    ap.add_argument("--speed", type=int, default=2,
                    help="turbulence speed, whole numbers keep the loop seamless (default 2)")
    ap.add_argument("--density", type=float, default=1.3,
                    help="ASCII only: draw every n-th flow line so characters can show them")
    ap.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto",
                    help="auto (default): GPU if PyTorch sees one, else CPU")
    ap.add_argument("--fps", type=int, default=60)
    ap.add_argument("--scale", type=float, default=1.0, help="2 = double resolution")
    ap.add_argument("--no-text", action="store_true", help="leave out the titles")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1),
                    help="CPU only: frames rendered in parallel")
    ap.add_argument("--out", default=HERE, help="output folder")
    args = ap.parse_args()

    o = backend(args.device)
    gpu = not isinstance(o, NumpyOps)
    print(f"rendering on {o.name}", flush=True)
    kw = dict(scale=args.scale, text=not args.no_text, style=args.style,
              cell=args.cell, density=args.density, speed=args.speed)
    opts = dict(opacity=args.opacity, grain=args.grain, fps=args.fps)
    names = list(FORMATS) if args.format == "all" else [args.format]
    for name in names:
        start = time.time()
        scene = Scene(name, o, **kw)
        still = Image.fromarray(scene.frame(0.0, args.opacity, args.grain))
        still.save(os.path.join(args.out, f"currents_{name}.png"))
        print(f"{name}: {scene.w}x{scene.h}, still saved ({time.time() - start:.0f}s)", flush=True)
        if args.still:
            continue
        n = round(LOOP * args.fps)
        path = os.path.join(args.out, f"currents_{name}.mp4")
        writer = Writer(path, (scene.w, scene.h), args.fps, gpu)
        if gpu:
            frames = (scene.frame(i / args.fps, args.opacity, args.grain, i) for i in range(n))
        else:
            from multiprocessing import Pool
            pool = Pool(args.workers, _init_worker, (name, kw, opts))
            frames = (np.frombuffer(b, np.uint8).reshape(scene.h, scene.w, 3)
                      for b in pool.imap(_render, range(n), chunksize=2))
        for i, frame in enumerate(frames):
            writer.write(frame)
            if i % args.fps == 0:
                print(f"  frame {i}/{n}  {time.time() - start:.0f}s", flush=True)
        if not gpu:
            pool.close()
        writer.close()
        print(f"  wrote {path}  ({n} frames, {LOOP:g}s loop, {writer.codec}, "
              f"{time.time() - start:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
