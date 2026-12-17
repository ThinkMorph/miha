"""Point markers of a relative-depth question image (red rings + letter boxes), copied onto a depth map.

EstimateDepth with ADAEVAL_ESTIMATE_DEPTH_MARKERS=1 (Depth 10-20 "marked" protocol, user 2026-10-20) returns the depth
map with the question image's markers on it, so the model can find each point on the map; the training observations of
data/unified/aurora_depth500_sft_1020_marked were made with these same functions. No coordinates are needed: the markers
are found in the image the tool receives, after its JPEG transport (pil_to_base64, quality 75), which blurs the 2 px red
ring through chroma subsampling, so colours are judged in YCbCr:
  rings  : template match of a red-chroma score (Cr high, Cb low) with a 9 px ring: ring annulus red, centre and an
           outer annulus not red; peaks at least 6 px apart
  labels : the letter box sits where the AURORA drawing puts it (aurora500_build_inputs.draw_marked, as HardBLINK): a 9x15
           box at (-1, -26) from the ring centre, else below (-1, +7), right (+7, -7) or left (-16, -7); the first of these
           that is a black box with a white glyph is taken; otherwise white glyphs within 45 px whose surrounding box is
           black (other drawings, e.g. BLINK)
  keep   : a ring with score >= RING_STRONG, or >= RING_WEAK with a letter box in one of the AURORA slots
The ring pixels and the label boxes are copied verbatim from the question image onto the (gray -> RGB) depth map.
Prototype check (2026-10-20, after a JPEG round trip): all rings and
letters exactly found on 324/372 HardBLINK, 457/500 AURORA inputs, 220/248 BLINK images; 3167/3241 points found.
"""
import io

import numpy as np
from PIL import Image
from scipy import ndimage


RING_WEAK, RING_STRONG = 0.20, 0.35


def jpeg(im, q=75):
    b = io.BytesIO()
    im.convert("RGB").save(b, format="JPEG", quality=q)
    return Image.open(io.BytesIO(b.getvalue())).convert("RGB")


def _disk(r0, r1, size=9):
    yy, xx = np.mgrid[-size:size + 1, -size:size + 1]
    d = np.hypot(yy, xx)
    k = ((d >= r0) & (d <= r1)).astype(float)
    return k / k.sum()


RING, INNER, OUTER = _disk(3.0, 5.2), _disk(0, 1.5), _disk(6.8, 8.5)


def _labels_near(Y, cx, cy):
    """letter boxes (y0, x0, y1, x1) within 45 px of (cx, cy)"""
    H, W = Y.shape
    y0w, x0w, y1w, x1w = max(int(cy) - 45, 0), max(int(cx) - 45, 0), min(int(cy) + 46, H), min(int(cx) + 46, W)
    win = Y[y0w:y1w, x0w:x1w]
    lab, _ = ndimage.label(win > 160, structure=np.ones((3, 3)))
    dark = Y < 90
    out = []
    for j, sl in enumerate(ndimage.find_objects(lab), 1):
        h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        if not (5 <= h <= 16 and 2 <= w <= 14):
            continue
        y0, x0, y1, x1 = sl[0].start + y0w, sl[1].start + x0w, sl[0].stop + y0w, sl[1].stop + x0w
        b = Y[max(y0 - 2, 0):y1 + 2, max(x0 - 2, 0):x1 + 2]
        if ((b < 90) | (b > 150)).mean() < 0.85 or (b < 90).mean() < 0.3:
            continue
        for _ in range(5):  # grow the box while its new border is dark (the black label background)
            grown = False
            for dy0, dx0, dy1, dx1 in ((-1, 0, 0, 0), (0, -1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)):
                ny0, nx0, ny1, nx1 = max(y0 + dy0, 0), max(x0 + dx0, 0), min(y1 + dy1, H), min(x1 + dx1, W)
                if (ny0, nx0, ny1, nx1) == (y0, x0, y1, x1):
                    continue
                strip = dark[ny0:ny1, nx0:nx1].copy()
                strip[(y0 - ny0):(y0 - ny0) + (y1 - y0), (x0 - nx0):(x0 - nx0) + (x1 - x0)] = False
                n = (ny1 - ny0) * (nx1 - nx0) - (y1 - y0) * (x1 - x0)
                if n and strip.sum() / n > 0.6:
                    y0, x0, y1, x1, grown = ny0, nx0, ny1, nx1, True
            if not grown:
                break
        out.append((y0, x0, y1, x1))
    return out


LABEL_SLOTS = ((-1, -26), (-1, 7), (7, -7), (-16, -7))   # (dx, dy) of the 9x15 box's top-left from the ring centre


def _label_slot(Y, cx, cy):
    H, W = Y.shape
    for dx, dy in LABEL_SLOTS:
        x0, y0 = int(cx) + dx, int(cy) + dy
        x0c, y0c, x1c, y1c = max(x0, 0), max(y0, 0), min(x0 + 9, W), min(y0 + 15, H)
        if (x1c - x0c) * (y1c - y0c) < 0.6 * 9 * 15:
            continue
        b = Y[y0c:y1c, x0c:x1c]
        dark, bright = (b < 80).mean(), (b > 150).mean()
        frame = np.concatenate([b[0], b[-1], b[1:-1, 0], b[1:-1, -1]])   # the 1 px border of the black box
        if dark >= 0.45 and 0.08 <= bright <= 0.55 and dark + bright >= 0.85 and (frame < 90).mean() >= 0.8 \
                and (b[1:-1, 1:-1] > 150).any():
            return (y0c, x0c, y1c, x1c)
    return None


def find_markers_rings_first(im):
    ycc = np.asarray(im.convert("YCbCr")).astype(float)
    Y, cb, cr = ycc[..., 0], ycc[..., 1], ycc[..., 2]
    s = np.clip((cr - 150) / 50, 0, 1) * np.clip((140 - cb) / 30, 0, 1)   # pure red: Cr 240, Cb 90
    resp = ndimage.correlate(s, RING) - 0.6 * ndimage.correlate(s, INNER) - 0.6 * ndimage.correlate(s, OUTER)
    peak = (resp == ndimage.maximum_filter(resp, size=13)) & (resp > RING_WEAK)
    yy, xx = np.mgrid[0:Y.shape[0], 0:Y.shape[1]]
    rings, labels = [], []
    for cy, cx in zip(*np.nonzero(peak)):
        slot = _label_slot(Y, cx, cy)
        if resp[cy, cx] < RING_STRONG and not slot:
            continue
        near = [slot] if slot else _labels_near(Y, cx, cy)[:1]
        y0, x0, y1, x1 = max(cy - 6, 0), max(cx - 6, 0), min(cy + 7, Y.shape[0]), min(cx + 7, Y.shape[1])
        d = np.hypot(yy[y0:y1, x0:x1] - cy, xx[y0:y1, x0:x1] - cx)
        rings.append({"box": (y0, x0, y1, x1), "mask": (d >= 2.5) & (d <= 5.8) & (s[y0:y1, x0:x1] > 0.1),
                      "cx": float(cx), "cy": float(cy), "score": float(resp[cy, cx])})
        labels += near
    merged = []  # one box per label (several rings can see the same label)
    for bx in sorted(set(labels), key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True):
        if not any(not (bx[3] <= m[1] or m[3] <= bx[1] or bx[2] <= m[0] or m[2] <= bx[0]) for m in merged):
            merged.append(bx)
    return rings, [{"box": b} for b in merged]


GLYPHS = {
    "A": ("....#....", "...##....", "...#.#...", ".....#...", "..####...", "..#...#..", "..#...#..", ".#....#.."),
    "B": ("..####...", "..#...#..", "..#...#..", "..#......", "..#####..", "..#...#..", "..#...#..", "..####..."),
    "C": ("...###...", "..#...#..", ".#....#..", ".#.......", ".#.......", ".#....#..", "..#...#..", "...###..."),
    "D": ("..####...", "..#...#..", "..#....#.", "..#....#.", "..#....#.", "..#....#.", "..#...#..", "..####..."),
    "E": ("..####...", "..#......", "..#......", "..#......", "..####...", "..#......", "..#......", "..#####.."),
}
GLYPH_ROW = 3
MIN_CONTRAST, SURE_CONTRAST, MAX_DARK = 110.0, 160.0, 75.0


def _template(rows):
    m = np.zeros((15, 9), bool)
    for r, line in enumerate(rows):
        m[GLYPH_ROW + r] = [c == "#" for c in line]
    return m


TEMPLATES = {k: _template(v) for k, v in GLYPHS.items()}


def _window_mean(a, mask):
    k = mask.astype(float) / mask.sum()
    return ndimage.correlate(a, k, mode="constant", cval=128.0, origin=(-7, -4))


def find_letters(Y):
    names = sorted(TEMPLATES)
    scores = []
    for letter in names:
        m = TEMPLATES[letter]
        white, black = _window_mean(Y, m), _window_mean(Y, ~m)
        scores.append(np.where(black <= MAX_DARK, white - black, -1.0))
    scores = np.stack(scores)
    best, arg = scores.max(0), scores.argmax(0)
    peak = (best == ndimage.maximum_filter(best, size=(9, 7))) & (best >= MIN_CONTRAST)
    out = {}
    for y0, x0 in zip(*np.nonzero(peak)):
        if y0 + 15 > Y.shape[0] or x0 + 9 > Y.shape[1]:
            continue
        letter = names[arg[y0, x0]]
        if letter not in out or best[y0, x0] > out[letter][2]:
            out[letter] = (int(y0), int(x0), float(best[y0, x0]))
    return out


def _ring_in(resp, x0, x1, y0, y1):
    H, W = resp.shape
    x0, x1, y0, y1 = max(x0, 0), min(x1, W - 1), max(y0, 0), min(y1, H - 1)
    if x0 > x1 or y0 > y1:
        return None
    win = resp[y0:y1 + 1, x0:x1 + 1]
    j = np.unravel_index(np.argmax(win), win.shape)
    return float(win[j]), int(x0 + j[1]), int(y0 + j[0])


def _ring_of_label(resp, lx, ly):
    H, W = resp.shape
    (ax, ay), (bx, by) = LABEL_SLOTS[0], LABEL_SLOTS[1]
    left, right = (lx - ax if lx <= 2 else 2), (W if lx >= W - 11 else 2)
    above = _ring_in(resp, lx - ax - left, lx - ax + right, ly - ay - 2, ly - ay + 2)
    below = _ring_in(resp, lx - bx - left, lx - bx + right, ly - by - 3, ly - by + 2) if ly - by < -ay else None
    side = max((c for c in (_ring_in(resp, lx - dx - 2, lx - dx + 2, ly - dy - 2, ly - dy + 2) for dx, dy in LABEL_SLOTS[2:])
                if c), default=None)
    if below and below[0] >= RING_WEAK and (above is None or below[0] > above[0]):
        return below
    if side and side[0] >= RING_STRONG and (above is None or side[0] >= above[0] + 0.25):
        return side
    if above is None:
        return None
    if above[0] < RING_WEAK:
        return above[0], min(max(lx - ax, 0), W - 1), min(ly - ay, H - 1)
    return above


def find_markers(im):
    ycc = np.asarray(im.convert("YCbCr")).astype(float)
    Y, cb, cr = ycc[..., 0], ycc[..., 1], ycc[..., 2]
    H, W = Y.shape
    s = np.clip((cr - 150) / 50, 0, 1) * np.clip((140 - cb) / 30, 0, 1)
    resp = ndimage.correlate(s, RING) - 0.6 * ndimage.correlate(s, INNER) - 0.6 * ndimage.correlate(s, OUTER)
    yy, xx = np.mgrid[0:H, 0:W]
    keep = []
    for letter, (ly, lx, contrast) in sorted(find_letters(Y).items()):
        ring = _ring_of_label(resp, lx, ly)
        if ring is None or (contrast < SURE_CONTRAST and ring[0] < RING_WEAK):
            continue
        keep.append((letter, ly, lx) + ring)
    if len(keep) < 2:
        return find_markers_rings_first(im)
    rings, labels = [], []
    for letter, ly, lx, score, cx, cy in keep:
        y0, x0, y1, x1 = max(cy - 6, 0), max(cx - 6, 0), min(cy + 7, H), min(cx + 7, W)
        d = np.hypot(yy[y0:y1, x0:x1] - cy, xx[y0:y1, x0:x1] - cx)
        mask = (d >= 2.5) & (d <= 5.8) & (s[y0:y1, x0:x1] > 0.1)
        ay0, ax0, ay1, ax1 = max(cy - 9, 0), max(cx - 9, 0), min(cy + 10, H), min(cx + 10, W)
        da = np.hypot(yy[ay0:ay1, ax0:ax1] - cy, xx[ay0:ay1, ax0:ax1] - cx)
        drawn = score < RING_WEAK and (mask.sum() < 20 or s[ay0:ay1, ax0:ax1][(da >= 6.8) & (da <= 8.5)].mean() > 0.3)
        if drawn:
            mask = (d >= 3.0) & (d <= 5.2)
        rings.append({"box": (y0, x0, y1, x1), "mask": mask, "cx": float(cx), "cy": float(cy), "score": score,
                      "letter": letter, "drawn": bool(drawn)})
        labels.append({"box": (ly, lx, ly + 15, lx + 9), "letter": letter})
    return rings, labels


def overlay(question, depth_gray, rings, labels):
    q = np.asarray(question.convert("RGB"))
    out = np.asarray(depth_gray.convert("L").resize(question.size)).copy()
    out = np.stack([out] * 3, -1)
    for rg in rings:
        y0, x0, y1, x1 = rg["box"]
        m = rg["mask"]
        out[y0:y1, x0:x1][m] = (255, 0, 0) if rg.get("drawn") else q[y0:y1, x0:x1][m]
    for L in labels:
        y0, x0, y1, x1 = L["box"]
        out[y0:y1, x0:x1] = q[y0:y1, x0:x1]
    return Image.fromarray(out)


def overlay_markers(question, depth):
    """The depth map (any mode, resized to the question image) as RGB with the question image's markers on it."""
    rings, labels = find_markers(question)
    return overlay(question, depth, rings, labels)
