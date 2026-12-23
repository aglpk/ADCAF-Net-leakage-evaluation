"""ADCAF-Net, version 2 recipe, final run (extra seeds, ConvNeXtV2 without decoder, crop audit): data audit, patient-grouped split, training, controls, tests, statistics."""
import argparse, hashlib, io, json, math, os, random, re, shutil, sys, time, zipfile
from pathlib import Path
import cv2, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F

CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
DEV = "cuda" if torch.cuda.is_available() else "cpu"

# Training configuration (listed in Table 4 of the paper).
CFG = dict(
    version=2,
    img=256, batch=32, epochs=20,
    lr=3e-4,                   # new layers (fusion, refinement, decoder, head)
    bb_lr=3e-5,                # pretrained ConvNeXtV2 and Swin V2 backbones (v1: 3e-4 for everything)
    warmup=1,                  # epochs of linear warm-up, then cosine decay
    wd=0.05,
    lam_cls=1.0, lam_att=0.05, proj=256,                       # (paper)
    lam_seg=1.0,               # decoder supervision with Figshare tumor masks (training images only)
    smooth=0.1, eps=1e-6,
    patience=6,                # early stopping on validation classification loss
    clahe_clip=2.0, clahe_grid=8,
    crop=True,                 # crop to the head and blank the background (removes border shortcuts)
    flip=0.5, rot=15.0, scale=(0.85, 1.0), bright=0.2, contrast=0.2, noise=0.02,  # augmentation (scale: random crop)
    frem_hidden=64, dropout=0.3, shared_proj=False, clip_grad=1.0,
    tad_residual=True,
    tad_bias=-2.5,             # initial decoder output: sigmoid(-2.5) = 0.08, about the share of a cell covered by tumor         # features x (1 + map) instead of features x map, so a small map cannot erase them
    dedup_sampling=True,       # each copy group counts once per epoch on average
    tta=True,                  # also store predictions averaged with the mirrored image
    cnn="convnextv2_tiny.fcmae_ft_in1k", swin="swinv2_tiny_window8_256.ms_in1k",
    pretrained=True, seeds=[0, 1, 2, 3, 4],
    crop_hull=False,           # fix for close-up images (convex hull of the head). Off: keeps the images of the second run
)
MS = 32                        # stored mask resolution

# name -> fusion, refinement, decoder, attention-loss factor, mask supervision of the decoder
MODELS = {
    "baseline":   ("concat", 0, 0, 1, 0), "dpfrem":     ("raw",    0, 0, 1, 0), "dpfrem_arf": ("arf",    0, 0, 1, 0),
    "wo_tad":     ("arf",    1, 0, 1, 0), "full":       ("arf",    1, 1, 1, 1),
    "wo_dpfrem":  ("equal",  1, 1, 1, 1), "wo_arf":     ("raw",    1, 1, 1, 1), "wo_ref":     ("arf",    0, 1, 1, 1),
    "conv_only":  ("conv",   1, 1, 1, 1), "swin_only":  ("swin",   1, 1, 1, 1),
    "static":     ("static", 1, 1, 1, 1), "capmatch":   ("capmatch", 1, 1, 1, 1), "full_lam0": ("arf", 1, 1, 0, 1),
    "full_nomask": ("arf",   1, 1, 1, 0),
    "conv_notad": ("conv",   1, 0, 1, 0),
}
LABEL = {"baseline": "Baseline (concatenation, no refinement or decoder)", "dpfrem": "+ DP-FREM", "dpfrem_arf": "+ DP-FREM + ARF",
         "wo_tad": "w/o TAD (= + DP-FREM + ARF + Refinement)", "full": "ADCAF-Net",
         "wo_dpfrem": "Equal-weight fusion (= w/o DP-FREM)", "wo_arf": "w/o ARF", "wo_ref": "w/o Feature Refinement",
         "conv_only": "ConvNeXtV2 Tiny alone", "swin_only": "Swin Transformer V2 Tiny alone",
         "static": "Learned static fusion", "capmatch": "Capacity-matched dynamic fusion",
         "full_lam0": "ADCAF-Net, lambda_2 = 0", "full_nomask": "ADCAF-Net, decoder without mask supervision",
         "conv_notad": "ConvNeXtV2 Tiny alone, without decoder"}
# single encoders, static and equal fusion, and the capacity-matched gate share refinement, decoder, and mask supervision
ORDER = ["full", "baseline", "conv_only", "swin_only", "wo_dpfrem", "capmatch", "static", "wo_tad", "full_nomask", "conv_notad"]
KEEP_CKPT = {"full", "conv_only", "swin_only", "full_nomask"}      # other checkpoints are dropped to save disk


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


# =============================================================== data
def find_dataset(root):
    for p in sorted(Path(root).rglob("Training")):
        if p.is_dir() and all((p / c).is_dir() for c in CLASSES) and (p.parent / "Testing").is_dir():
            return p.parent
    raise FileNotFoundError(f"No Training/ and Testing/ folders with {CLASSES} under {root}")


def scan(root):
    rows = []
    for part in ("Training", "Testing"):
        for c in CLASSES:
            for f in sorted((Path(root) / part / c).iterdir()):
                if f.suffix.lower() not in (".jpg", ".jpeg", ".png"): continue
                im = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
                if im is None: print("unreadable, excluded:", f); continue
                ch = 1 if im.ndim == 2 else im.shape[2]
                rows.append(dict(path=f"{part}/{c}/{f.name}", folder=part, cls=c, y=CLASSES.index(c), h=im.shape[0],
                                 w=im.shape[1], ch=ch, bytes=f.stat().st_size, sha256=hashlib.sha256(f.read_bytes()).hexdigest()))
    d = pd.DataFrame(rows); d.insert(0, "id", np.arange(len(d))); return d


def read_gray(root, rel): return cv2.imread(str(Path(root) / rel), cv2.IMREAD_GRAYSCALE)


def head_box(g):
    """Square box around the head (largest bright component, holes filled) and the head mask, or None."""
    h, w = g.shape; s_ = max(h, w) / 256
    b = cv2.GaussianBlur(g, (0, 0), 2 * s_); t, _ = cv2.threshold(b, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = (b > max(.5 * t, 8)).astype(np.uint8); n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n < 2: return None
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])); m = (lab == k).astype(np.uint8)
    if m.sum() < .05 * h * w: return None
    f = np.pad(m, 1); cv2.floodFill(f, None, (0, 0), 2); m = (f[1:-1, 1:-1] != 2).astype(np.uint8)
    if CFG.get("crop_hull"): m = cv2.fillConvexPoly(np.zeros_like(m), cv2.convexHull(cv2.findNonZero(m)), 1)
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(6 * s_) | 1,) * 2))
    x, y, bw, bh = cv2.boundingRect(m); c = max(bw, bh) * 1.04 / 2
    return (x + bw / 2 - c, y + bh / 2 - c, 2 * c), m


def solidity(g):
    """Share of the convex hull of the head mask that the mask fills. A whole head gives about 0.95 or more;
    a crop that cut into the brain (close-up images without background) gives much less. None: no crop was made."""
    hb = head_box(g)
    if hb is None: return None
    m = hb[1]; return float(m.sum() / max(cv2.fillConvexPoly(np.zeros_like(m), cv2.convexHull(cv2.findNonZero(m)), 1).sum(), 1))


def cmd_audit(a):
    W = Path(a.work); d = pd.read_csv(W / "split_manifest.csv", keep_default_na=False); root = find_dataset(a.data); X = np.load(W / "images.npy")
    sol = [solidity(read_gray(root, p)) for p in d.path]; d["solidity"] = [np.nan if v is None else v for v in sol]
    d["crop_suspect"] = (d.solidity < a.solidity).astype(int); d[["id", "path", "cls", "grouped", "solidity", "crop_suspect"]].to_csv(W / "crop_audit.csv", index=False)
    print(f"Damaged-looking crops (solidity < {a.solidity}): {d.crop_suspect.sum()} of {len(d)} images")
    print(pd.crosstab(d.cls, d.grouped, values=d.crop_suspect, aggfunc="sum").fillna(0).astype(int))
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    q = d.sort_values("solidity").head(12)
    fig, ax = plt.subplots(2, len(q), figsize=(1.6 * len(q), 3.6), squeeze=False)
    for k, r in enumerate(q.itertuples()):
        ax[0, k].imshow(read_gray(root, r.path), cmap="gray"); ax[1, k].imshow(X[r.id], cmap="gray"); ax[0, k].set_title(f"{r.solidity:.2f} {'FLAG' if r.crop_suspect else ''}", fontsize=8)
    for z in ax.ravel(): z.axis("off")
    fig.suptitle(f"The 12 lowest solidity values (flagged below {a.solidity}). Top: original, bottom: model input."); fig.savefig(W / "check_crop_suspects.png", dpi=110, bbox_inches="tight"); plt.close(fig)


def _warp(x, box, n, nearest=False):
    x0, y0, sz = box; k = n / sz
    if k < 1 and not nearest: x = cv2.GaussianBlur(x, (0, 0), .45 / k)
    M = np.float32([[k, 0, -k * x0], [0, k, -k * y0]])
    return cv2.warpAffine(x, M, (n, n), flags=cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR, borderValue=0)


def preprocess(g, m=None, mres=MS):
    """CLAHE, crop to the head with background set to zero, resize. With a mask m: also returns it at mres x mres."""
    n = CFG["img"]; hb = head_box(g) if CFG["crop"] else None
    g = cv2.createCLAHE(CFG["clahe_clip"], (CFG["clahe_grid"],) * 2).apply(g)
    if hb is None:
        x = cv2.resize(g, (n, n), interpolation=cv2.INTER_AREA if min(g.shape) > n else cv2.INTER_LINEAR)
        mm = None if m is None else cv2.resize(m.astype(np.float32), (mres, mres), interpolation=cv2.INTER_AREA)
    else:
        box, hm = hb; x = _warp(g * hm, box, n)
        mm = None if m is None else cv2.resize(_warp(m.astype(np.float32), box, 4 * mres), (mres, mres), interpolation=cv2.INTER_AREA)
    return x if m is None else (x, mm)


# --------------------------------------------------------------- Figshare originals (patient IDs and tumor masks)
def get_figshare(work, search):
    """Returns a folder with *.mat files: first from attached inputs, else downloaded from Figshare."""
    for base in search:
        m = [p for p in Path(base).rglob("*.mat") if p.stem.isdigit()] if Path(base).exists() else []
        if len(m) >= 10: print(f"Figshare .mat files found: {len(m)}"); return sorted(m)
    out = Path(work) / "figshare"; out.mkdir(parents=True, exist_ok=True)
    try:
        import requests
        meta = requests.get("https://api.figshare.com/v2/articles/1512427", timeout=60).json()
        for f in meta["files"]:
            if not f["name"].endswith(".zip"): continue
            print("downloading", f["name"], round(f["size"] / 1e6), "MB", flush=True)
            b = requests.get(f["download_url"], timeout=1800); b.raise_for_status()
            with zipfile.ZipFile(io.BytesIO(b.content)) as z:
                for n in z.namelist():
                    if n.endswith(".mat"): (out / Path(n).name).write_bytes(z.read(n))
    except Exception as e:
        print("Figshare download failed:", repr(e)[:200])
    return sorted(p for p in out.glob("*.mat") if p.stem.isdigit())


def load_mat(p):
    import h5py
    with h5py.File(p, "r") as f:
        c = f["cjdata"]; pid = "".join(chr(int(v)) for v in np.array(c["PID"]).ravel())
        im = np.array(c["image"]).T.astype(np.float32); mk = np.array(c["tumorMask"]).T > 0
        lab = {1: "meningioma", 2: "glioma", 3: "pituitary"}[int(np.array(c["label"]).ravel()[0])]
    im = (im - im.min()) / max(float(im.max() - im.min()), 1e-6)
    return (im * 255).astype(np.uint8), mk, lab, pid.strip()


# --------------------------------------------------------------- matching (copies, mirrored, rotated; Kaggle <-> Figshare)
S = 96
_yy, _xx = np.mgrid[:S, :S]; DISC = torch.tensor(((_yy - S / 2 + .5) ** 2 + (_xx - S / 2 + .5) ** 2) < (S / 2 - 1) ** 2).float()


def canonical(g, ret_m=False):
    """Crop by centre of mass and radius of gyration, so the result does not depend on rotation, mirroring, or padding."""
    x = g.astype(np.float32); x /= max(np.percentile(x, 99.5), 1.0); x = np.clip(x, 0, 1)
    m = (cv2.GaussianBlur(x, (0, 0), max(g.shape) / 200) > 0.10).astype(np.float32)
    if m.sum() < 50: m[:] = 1
    yy, xx = np.mgrid[:g.shape[0], :g.shape[1]]; s = m.sum(); cy, cx = (yy * m).sum() / s, (xx * m).sum() / s
    r = 1.55 * math.sqrt((((yy - cy) ** 2 + (xx - cx) ** 2) * m).sum() / s); k = S / (2 * r)
    M = np.array([[k, 0, S / 2 - k * cx], [0, k, S / 2 - k * cy]], np.float32)
    y = cv2.GaussianBlur(x, (0, 0), max(0.01, .5 / k)) if k < 1 else x
    c = cv2.warpAffine(y, M, (S, S), flags=cv2.INTER_LINEAR)
    return (c, M) if ret_m else c


def rot(x, deg, mirror):
    """x: N,1,S,S; deg, mirror: scalars or N-vectors."""
    n = len(x); a = torch.as_tensor(deg, dtype=torch.float32, device=x.device).expand(n) * math.pi / 180
    f = 1 - 2 * torch.as_tensor(mirror, dtype=torch.float32, device=x.device).expand(n); c, s = torch.cos(a), torch.sin(a)
    th = torch.stack([torch.stack([c * f, -s * f, 0 * c], 1), torch.stack([s, c, 0 * c], 1)], 1)
    return F.grid_sample(x, F.affine_grid(th, x.shape, align_corners=False), align_corners=False)


def rot_inv(x, deg, mirror):
    """Inverse of rot() for one transform."""
    a = deg * math.pi / 180; f = 1 - 2 * float(mirror); c, s_ = math.cos(a), math.sin(a)
    Ti = torch.linalg.inv(torch.tensor([[c * f, -s_ * f], [s_, c]], dtype=torch.float32))
    th = torch.cat([Ti, torch.zeros(2, 1)], 1)[None].to(x.device)
    return F.grid_sample(x, F.affine_grid(th, x.shape, align_corners=False), align_corners=False)


def map_mask(fmask, Mf, Mk, angle, mirror, shape):
    """Expert mask of a Figshare slice -> pixel grid of its Kaggle copy (through the canonical frames found by match())."""
    mc = cv2.warpAffine(fmask.astype(np.float32), Mf, (S, S), flags=cv2.INTER_LINEAR)
    mk = rot_inv(torch.tensor(mc)[None, None], angle, mirror)[0, 0].numpy()
    return np.clip(cv2.warpAffine(mk, cv2.invertAffineTransform(Mk), (shape[1], shape[0]), flags=cv2.INTER_LINEAR), 0, 1)


def gblur(x, sg):
    r = int(3 * sg + .5); k = torch.exp(-torch.arange(-r, r + 1, device=x.device).float() ** 2 / (2 * sg * sg)); k /= k.sum()
    return F.conv2d(F.conv2d(x, k[None, None, :, None], padding=(r, 0)), k[None, None, None], padding=(0, r))


def unit(v, m):
    v = (v - (v * m).sum((-1, -2), keepdim=True) / m.sum()) * m
    return v / v.flatten(1).norm(dim=1).clamp_min(1e-6)[:, None, None, None]


@torch.no_grad()
def match(Q, D, same, topk=8, thr=0.75):
    """Best matches of every query image in D over mirroring and rotation. Returns rows (i, j, score, angle, mirror)."""
    Q = torch.tensor(Q, device=DEV)[:, None]; D = torch.tensor(D, device=DEV)[:, None]; disc = DISC.to(DEV)
    d32 = F.interpolate(disc[None, None], size=(32, 32), mode="area")[0, 0]
    low = lambda x: unit(F.interpolate(x, size=(32, 32), mode="area"), d32).flatten(1)
    Dl = low(D); n = len(Q); K = min(topk, len(D) - int(same))
    best = torch.full((n, K), -2., device=DEV); arg = torch.zeros((n, K), dtype=torch.long, device=DEV); tf = arg.clone()
    T = [(a, m) for m in (0, 1) for a in range(0, 360, 10)]
    for t, (a, m) in enumerate(T):                       # coarse search on 32x32 images
        for s in range(0, n, 1024):
            C = low(rot(Q[s:s + 1024], a, m)) @ Dl.T
            if same: r = torch.arange(len(C), device=DEV); C[r, r + s] = -2
            v, j = C.topk(K, 1)
            v = torch.cat([best[s:s + 1024], v], 1); j = torch.cat([arg[s:s + 1024], j], 1)
            tt = torch.cat([tf[s:s + 1024], torch.full_like(v[:, K:], t, dtype=torch.long)], 1)
            o = v.argsort(1, descending=True); v, j, tt = v.gather(1, o), j.gather(1, o), tt.gather(1, o)
            dup = (j[:, :, None] == j[:, None, :]).tril(-1).any(2); v = v.masked_fill(dup, -2)   # one entry per image
            v, o = v.topk(K, 1); best[s:s + 1024], arg[s:s + 1024], tf[s:s + 1024] = v, j.gather(1, o), tt.gather(1, o)
    band = lambda x: unit(gblur(x, 1.) - gblur(x, 6.), disc)
    Df = torch.cat([torch.fft.rfft2(band(D[s:s + 512])) for s in range(0, len(D), 512)])
    qi = torch.arange(n, device=DEV)[:, None].expand(n, K).reshape(-1); dj = arg.reshape(-1); t = tf.reshape(-1)
    ang = torch.tensor([x[0] for x in T], device=DEV).float()[t]; mir = torch.tensor([x[1] for x in T], device=DEV).float()[t]
    sc = torch.full((len(qi),), -1., device=DEV); fa = ang.clone()
    for da in (-5, -2.5, 0, 2.5, 5):                     # fine check on band-passed 96x96 images, small shifts allowed
        for s in range(0, len(qi), 512):
            e = slice(s, s + 512); q = band(rot(Q[qi[e]], ang[e] + da, mir[e]))
            cc = torch.fft.irfft2(torch.fft.rfft2(q).conj() * Df[dj[e]], s=(S, S))
            cc = torch.roll(cc, (5, 5), (-2, -1))[..., :11, :11].amax((1, 2, 3)); up = cc > sc[e]
            sc[e] = torch.where(up, cc, sc[e]); fa[e] = torch.where(up, ang[e] + da, fa[e])
    r = pd.DataFrame(dict(i=qi.cpu(), j=dj.cpu(), score=sc.cpu(), angle=fa.cpu() % 360, mirror=mir.cpu()))
    return r[r.score >= thr].reset_index(drop=True)


class UF:
    def __init__(s, n): s.p = list(range(n))
    def f(s, a):
        while s.p[a] != a: s.p[a] = s.p[s.p[a]]; a = s.p[a]
        return a
    def u(s, a, b): s.p[s.f(a)] = s.f(b)
    def lab(s): return pd.factorize(np.array([s.f(i) for i in range(len(s.p))]))[0]


def montage(pairs, get_a, get_b, out, title):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    if not len(pairs): return
    n = len(pairs); fig, ax = plt.subplots(2, n, figsize=(1.7 * n, 4), squeeze=False)
    for k, p in enumerate(pairs.itertuples()):
        ax[0, k].imshow(get_a(p.i), cmap="gray"); ax[1, k].imshow(get_b(p.j), cmap="gray"); ax[0, k].set_title(f"{p.score:.2f}", fontsize=9)
    for a in ax.ravel(): a.axis("off")
    fig.suptitle(title, fontsize=10); fig.savefig(out, dpi=110, bbox_inches="tight"); plt.close(fig)


def cmd_prepare(a):
    from sklearn.model_selection import StratifiedGroupKFold, train_test_split
    W = Path(a.work); W.mkdir(parents=True, exist_ok=True); root = find_dataset(a.data); d = scan(root)
    print("Dataset:", root); print(pd.crosstab(d.cls, d.folder, margins=True))
    n = len(d); rel = {7200: "version 2 (5,600 + 1,600)", 7023: "older release (5,712 + 1,311)"}.get(n, "unknown release")
    print(f"TOTAL {n} images -> {rel}")
    if n != 7200: print("WARNING: the paper uses the 7,200-image release (version 2); results will differ with other releases.")
    G = [read_gray(root, p) for p in d.path]; CK = [canonical(g, True) for g in G]; can = np.stack([c[0] for c in CK])
    cols = ["dup_group", "figshare_id", "patient", "group", "source", "random", "grouped"]; reuse = None
    if a.reuse and Path(a.reuse).exists():
        v = pd.read_csv(a.reuse, keep_default_na=False)
        if len(v) == n and (v.path.values == d.path.values).all() and (v.sha256.values == d.sha256.values).all():
            reuse = v; print("Reusing the split, copy groups, and patient IDs of", a.reuse)
        else: print("WARNING: the earlier split does not match these files; making a new one")
    if reuse is None:
        print("searching for copies ...", flush=True); m = match(can, can, True, thr=a.dup_thr - .15)
        ok = m[m.score >= a.dup_thr]; uf = UF(n)
        for i, j in zip(ok.i, ok.j): uf.u(i, j)
        for _, g in d.groupby("sha256"):
            for k in g.id[1:]: uf.u(g.id.iloc[0], k)
        d["dup_group"] = uf.lab(); d["figshare_id"] = ""; d["patient"] = ""
    else:
        for c in cols: d[c] = reuse[c].values
    mats = []
    for s_ in a.search: mats = mats or [x for x in ([] if not Path(s_).exists() else Path(s_).rglob("*.mat")) if x.stem.isdigit()]
    mats = sorted(mats) or get_figshare(W, a.search)
    MK = np.zeros((n, MS, MS), np.float16); d["has_mask"] = 0
    if len(mats) >= 10:
        fd = W / "figshare"; fd.mkdir(exist_ok=True)
        for p in mats:
            if p.parent.resolve() != fd.resolve() and not (fd / p.name).exists(): shutil.copy(p, fd / p.name)
        mats = sorted(fd.glob("*.mat"), key=lambda p: int(p.stem)); L = [load_mat(p) for p in mats]
        FK = [canonical(x[0], True) for x in L]; fc = np.stack([c[0] for c in FK]); pid = np.array([x[3] for x in L])
        pd.DataFrame(dict(file=[str(p) for p in mats], cls=[x[2] for x in L], patient=pid)).to_csv(W / "figshare_index.csv", index=False)
        print(f"Figshare: {len(L)} slices, {len(set(pid))} patients. Matching ...", flush=True)
        q = np.where(d.cls.values != "notumor")[0]
        fm = match(can[q], fc, False, topk=4, thr=a.dup_thr - .15); fm["i"] = q[fm.i.values]
        fm = fm.sort_values("score", ascending=False).drop_duplicates("i")
        good = fm[fm.score >= a.dup_thr]
        if reuse is None:
            d.loc[good.i, "figshare_id"] = [mats[j].stem for j in good.j]; d.loc[good.i, "patient"] = pid[good.j]
            for _, g in d[d.patient != ""].groupby("patient"):
                for k in g.id[1:]: uf.u(g.id.iloc[0], k)
            bad = (np.array([x[2] for x in L])[good.j] != d.cls.values[good.i]).sum(); print("class disagreements Kaggle vs Figshare:", bad)
            montage(fm[(fm.score < a.dup_thr + .05)].head(12), lambda i: can[i], lambda j: fc[j], W / "check_figshare_borderline.png", "Weakest accepted / strongest rejected Figshare matches")
        else: good = good[[mats[j].stem == d.figshare_id.values[i] for i, j in zip(good.i, good.j)]]
        for r in good.itertuples():
            mk = map_mask(L[r.j][1], FK[r.j][1], CK[r.i][1], r.angle, r.mirror, G[r.i].shape)
            MK[r.i] = preprocess(G[r.i], mk)[1]; d.loc[r.i, "has_mask"] = 1
        print(f"tumor masks transferred to {int(d.has_mask.sum())} Kaggle images")
    else: print("WARNING: no Figshare .mat files. Patient IDs and tumor masks are missing. Attach the Figshare dataset (see notebook).")
    if reuse is None:
        b = m[(m.score - a.dup_thr).abs() < .04]; b = b[b.i < b.j]
        montage(b.sample(min(12, len(b)), random_state=0).sort_values("score"), lambda i: can[i], lambda j: can[j], W / "check_copies_borderline.png", f"Pairs near the copy threshold {a.dup_thr}")
        d["group"] = uf.lab(); d["source"] = np.where(d.cls == "notumor", "Br35H", np.where(d.patient != "", "Figshare", "SARTAJ/untraced"))
    tr = d.folder == "Training"
    for nm in ("dup_group", "group"):
        k = d[~tr][nm].isin(d[tr][nm]).sum(); print(f"Testing images whose {nm} also occurs in Training: {k} of {(~tr).sum()}")
    if reuse is None:
        vc = d.group.value_counts(); print("largest groups:", vc.head(5).tolist(), "| groups:", len(vc))
        if vc.iloc[0] > .1 * n: print("WARNING: one group holds >10% of the images. Raise --dup-thr and look at the check_*.png files.")
        # protocol 1: random slice split of the training folder. protocol 2: patient- and copy-grouped 70/10/20
        d["random"] = "test"; a1, b1 = train_test_split(d.id[tr], test_size=.2, stratify=d.y[tr], random_state=42); d.loc[a1, "random"] = "train"; d.loc[b1, "random"] = "val"
        te = next(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(d, d.y, d.group))[1]
        d["grouped"] = "train"; d.loc[te, "grouped"] = "test"; r = d[d.grouped == "train"]
        va = r.id.values[next(StratifiedGroupKFold(8, shuffle=True, random_state=42).split(r, r.y, r.group))[1]]; d.loc[va, "grouped"] = "val"
        rep = d.duplicated("dup_group") & d.grouped.isin(["val", "test"]); d.loc[rep, "grouped"] = "excluded_copy"   # one image per copy group in val/test
    assert not (set(d[d.grouped == "test"].group) & set(d[d.grouped.isin(["train", "val"])].group))
    assert not (set(d[d.grouped == "val"].group) & set(d[d.grouped == "train"].group))
    X = np.stack([preprocess(g) for g in G]); np.save(W / "images.npy", X); np.save(W / "masks.npy", MK)
    show_masks(X, MK, d, W / "check_masks.png")
    show_crops(G, X, d, W / "check_crops.png")
    d.to_csv(W / "split_manifest.csv", index=False)
    for c in ("random", "grouped"): print("\nProtocol:", c); print(pd.crosstab([d.cls, d.source], d[c], margins=True))
    print("\nTraining images with a tumor mask:"); print(pd.crosstab(d.cls, d.grouped, values=d.has_mask, aggfunc="sum").fillna(0).astype(int))
    json.dump(dict(cfg=CFG, dup_thr=a.dup_thr, release=rel, n=n, reused_split=str(a.reuse) if reuse is not None else "", torch=torch.__version__), open(W / "config.json", "w"), indent=1)


def show_crops(G, X, d, out):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    q = d.groupby(["cls", "folder"], group_keys=False).apply(lambda e: e.sample(min(2, len(e)), random_state=1)).id.values[:16]
    fig, ax = plt.subplots(2, len(q), figsize=(1.6 * len(q), 3.4), squeeze=False)
    for k, i in enumerate(q):
        ax[0, k].imshow(G[i], cmap="gray"); ax[1, k].imshow(X[i], cmap="gray"); ax[0, k].set_title(d.cls[i], fontsize=8)
    for z in ax.ravel(): z.axis("off")
    fig.suptitle("Top: original. Bottom: model input (head crop, background removed). No part of the head should be cut off."); fig.savefig(out, dpi=110, bbox_inches="tight"); plt.close(fig)


def show_masks(X, MK, d, out):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    q = d[d.has_mask == 1]
    if not len(q): return
    q = q.groupby("cls", group_keys=False).apply(lambda e: e.sample(min(3, len(e)), random_state=0)); fig, ax = plt.subplots(1, len(q), figsize=(1.9 * len(q), 2.3), squeeze=False)
    for k, i in enumerate(q.id):
        ax[0, k].imshow(X[i], cmap="gray"); ax[0, k].contour(cv2.resize(MK[i].astype(np.float32), X.shape[1:]), [.5], colors="cyan", linewidths=1); ax[0, k].set_title(d.cls[i], fontsize=9); ax[0, k].axis("off")
    fig.suptitle("Tumor masks transferred from Figshare: the cyan outline should sit on the tumor"); fig.savefig(out, dpi=110, bbox_inches="tight"); plt.close(fig)


# =============================================================== model
class DPFREM(nn.Module):                                              # Eqs. (9)-(14)
    def __init__(s, c, h): super().__init__(); s.mlp = nn.Sequential(nn.Conv2d(2 * c, h, 1), nn.GELU(), nn.Conv2d(h, c, 1))
    def forward(s, x): return torch.sigmoid(s.mlp(torch.cat([x.mean((2, 3), True), x.amax((2, 3), True)], 1)).float())


class CapMatch(nn.Module):
    """Dynamic gate without cross-branch normalization; same parameter count as two DP-FREM blocks (within 0.1%)."""
    def __init__(s, c, h): super().__init__(); s.mlp = nn.Sequential(nn.Conv2d(4 * c, h, 1), nn.GELU(), nn.Conv2d(h, 2 * c, 1))
    def forward(s, a, b):
        g = torch.cat([a.mean((2, 3), True), a.amax((2, 3), True), b.mean((2, 3), True), b.amax((2, 3), True)], 1)
        return torch.sigmoid(s.mlp(g).float()).chunk(2, 1)


class Refine(nn.Module):                                              # Eqs. (24)-(28)
    def __init__(s, c, r=16):
        super().__init__(); s.fc = nn.Sequential(nn.Conv2d(c, c // r, 1), nn.GELU(), nn.Conv2d(c // r, c, 1)); s.sp = nn.Conv2d(2, 1, 7, padding=3)
        s.res = nn.Sequential(nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.GELU(), nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c))
    def forward(s, x):
        x = x * torch.sigmoid(s.fc(x.mean((2, 3), True)) + s.fc(x.amax((2, 3), True)))
        x = x * torch.sigmoid(s.sp(torch.cat([x.mean(1, True), x.amax(1, True)], 1)))
        return x + s.res(x)


class ADCAF(nn.Module):
    def __init__(s, name, pretrained=None):
        import timm
        super().__init__(); s.name = name; s.fusion, ref, tad, s.att, s.seg = MODELS[name]; c = CFG["proj"]; pt = CFG["pretrained"] if pretrained is None else pretrained
        s.use_c, s.use_t = s.fusion != "swin", s.fusion != "conv"
        P = lambda: nn.Sequential(nn.Conv2d(768, c, 1, bias=False), nn.BatchNorm2d(c), nn.GELU())      # Eq. (7)
        if s.use_c: s.cnn = timm.create_model(CFG["cnn"], pretrained=pt, num_classes=0); s.pc = P()
        if s.use_t:
            s.swin = timm.create_model(CFG["swin"], pretrained=pt, num_classes=0, img_size=CFG["img"], window_size=CFG["img"] // 32)
            s.pt = s.pc if (CFG["shared_proj"] and s.use_c) else P()
        if s.fusion in ("raw", "arf"): s.fc, s.ft = DPFREM(c, CFG["frem_hidden"]), DPFREM(c, CFG["frem_hidden"])
        if s.fusion == "capmatch": s.gate = CapMatch(c, CFG["frem_hidden"])
        if s.fusion == "static": s.w = nn.Parameter(torch.zeros(1, c, 1, 1))
        k = c if s.fusion in ("conv", "swin") else 2 * c
        s.mix = nn.Sequential(nn.Conv2d(k, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.GELU())  # Eqs. (21)-(23)
        s.ref = Refine(c) if ref else nn.Identity()
        s.tad = nn.Sequential(nn.Conv2d(c, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.GELU(), nn.Conv2d(64, 16, 3, padding=1, bias=False),
                              nn.BatchNorm2d(16), nn.GELU(), nn.Conv2d(16, 1, 1)) if tad else None       # Eq. (29)
        s.head = nn.Sequential(nn.Linear(c, 128), nn.BatchNorm1d(128), nn.GELU(), nn.Dropout(CFG["dropout"]), nn.Linear(128, 4))
        if s.tad is not None: nn.init.constant_(s.tad[-1].bias, CFG["tad_bias"])     # start the map near the typical tumor fraction

    def forward(s, x, xt=None, uniform_map=False, full=False):
        o = {}; xt = x if xt is None else xt
        fc = s.pc(s.cnn.forward_features(x)) if s.use_c else None
        ft = s.pt(s.swin.forward_features(xt).permute(0, 3, 1, 2)) if s.use_t else None
        if s.fusion in ("conv", "swin"): z = fc if s.use_c else ft
        else:
            if s.fusion == "concat": wc = wt = 1.
            elif s.fusion == "equal": wc = wt = .5
            elif s.fusion == "static": wc = torch.sigmoid(s.w); wt = 1 - wc
            else:
                rc, rt = (s.fc(fc), s.ft(ft)) if s.fusion in ("raw", "arf") else s.gate(fc, ft); o["rc"], o["rt"] = rc, rt
                if s.fusion == "arf": t = rc + rt + CFG["eps"]; wc, wt = rc / t, rt / t                  # Eqs. (17)-(18), float32
                else: wc, wt = rc, rt
                o["wc"], o["wt"] = wc, wt
            z = torch.cat([fc * wc, ft * wt], 1)
        ff = s.mix(z); fr = s.ref(ff); A = None
        if s.tad is not None:
            al = s.tad(fr).float(); A = torch.sigmoid(al); o["A_logit"] = al; M = A.mean((2, 3), True).expand_as(A) if uniform_map else A
            fa = fr * (1 + M) if CFG["tad_residual"] else fr * M
        else: fa = fr
        v = fa.float().mean((2, 3)); h = s.head[:3](v); o.update(logits=s.head[3:](h), A=A, emb=h)
        if full: o.update(fc=fc, ft=ft, ff=ff, fr=fr)
        return o


MEAN, STD = torch.tensor([.485, .456, .406]).view(1, 3, 1, 1), torch.tensor([.229, .224, .225]).view(1, 3, 1, 1)
def norm(x): return (x.expand(-1, 3, -1, -1) - MEAN.to(x.device)) / STD.to(x.device)      # grayscale replicated to 3 channels


def augment(x, m=None):
    """Same random flip, rotation, and crop for image and mask; intensity changes for the image only."""
    n, dv = len(x), x.device; a = (torch.rand(n, device=dv) * 2 - 1) * CFG["rot"] * math.pi / 180
    f = 1 - 2 * (torch.rand(n, device=dv) < CFG["flip"]).float(); lo, hi = CFG["scale"]; z = lo + (hi - lo) * torch.rand(n, device=dv)
    t = (torch.rand(n, 2, device=dv) * 2 - 1) * (1 - z)[:, None]; c, s_ = torch.cos(a), torch.sin(a)
    th = torch.stack([torch.stack([c * f * z, -s_ * z, t[:, 0]], 1), torch.stack([s_ * f * z, c * z, t[:, 1]], 1)], 1)
    g = lambda v: F.grid_sample(v, F.affine_grid(th, v.shape, align_corners=False), align_corners=False)
    x = g(x); m = None if m is None else g(m); u = lambda r: 1 + (torch.rand(n, 1, 1, 1, device=dv) * 2 - 1) * r
    mu = x.mean((2, 3), True); x = ((x - mu) * u(CFG["contrast"]) + mu) * u(CFG["bright"])
    return (x + torch.randn_like(x) * CFG["noise"]).clamp(0, 1), m


def ls_ce(lg, y):                                                     # Eqs. (34)-(35)
    a = CFG["smooth"]; t = torch.full_like(lg, a / (lg.shape[1] - 1)).scatter_(1, y[:, None], 1 - a)
    return -(t * F.log_softmax(lg.float(), 1)).sum(1).mean()


amp = lambda: torch.autocast("cuda", dtype=torch.float16, enabled=DEV == "cuda")


@torch.no_grad()
def predict(net, X, bs=64, f=None, **k):
    net.eval(); P = []
    for s in range(0, len(X), bs):
        x = X[s:s + bs].to(DEV).float().div(255)[:, None]
        with amp(): o = net(norm(x), **k) if f is None else net(*f(x), **k)
        P.append({q: v.float().cpu() for q, v in o.items() if torch.is_tensor(v)})
    return {q: torch.cat([p[q] for p in P]) for q in P[0]}


def load_work(a, protocol):
    d = pd.read_csv(Path(a.work) / "split_manifest.csv", keep_default_na=False); X = torch.tensor(np.load(Path(a.work) / "images.npy")); return d, X


def load_masks(a, d):
    f = Path(a.work) / "masks.npy"
    return torch.tensor(np.load(f).astype(np.float32))[:, None] if f.exists() else torch.zeros(len(d), 1, MS, MS)


def lr_lambda(warm, total):
    return lambda k: (k + 1) / warm if k < warm else .5 * (1 + math.cos(math.pi * (k - warm) / max(total - warm, 1)))


def train_one(a, name, seed, d, X, MK):
    run = Path(a.work) / "runs" / a.protocol / f"{name}_s{seed}"; E = a.epochs or CFG["epochs"]
    if (run / "pred.npz").exists():
        q = json.load(open(run / "info.json"))
        if (q.get("max_epochs"), q.get("version")) != (E, CFG["version"]): sys.exit(f"{run.name} was trained with {q.get('max_epochs')} epochs (version {q.get('version')}), not {E} (version {CFG['version']}). Use one setting for all models.")
        print("skip (done):", run.name); return
    run.mkdir(parents=True, exist_ok=True); seed_all(seed); sp = d[a.protocol].values; Y = torch.tensor(d.y.values)
    tr, va, te = [np.where(sp == s_)[0] for s_ in ("train", "val", "test")]; net = ADCAF(name).to(DEV)
    npar = sum(p.numel() for p in net.parameters()); B = CFG["batch"]; steps = len(tr) // B
    bb = [p for k, p in net.named_parameters() if k.startswith(("cnn.", "swin."))]; ot = [p for k, p in net.named_parameters() if not k.startswith(("cnn.", "swin."))]
    opt = torch.optim.AdamW([dict(params=bb, lr=CFG["bb_lr"]), dict(params=ot, lr=CFG["lr"])], weight_decay=CFG["wd"])
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(CFG["warmup"] * steps, E * steps))
    sc = torch.amp.GradScaler("cuda", enabled=DEV == "cuda"); best = math.inf; bad = 0; H = []; t0 = time.time(); g = np.random.default_rng(seed)
    w = 1 / d.iloc[tr].groupby("dup_group").id.transform("count").values if CFG["dedup_sampling"] else np.ones(len(tr)); w = w / w.sum()
    hm = torch.tensor(d.has_mask.values.astype(bool)) & bool(net.seg)
    Xd = X.to(DEV); Yd = Y.to(DEV); Md = MK.to(DEV); Hd = hm.to(DEV)
    for ep in range(E):
        net.train(); pm = g.choice(tr, size=steps * B, replace=True, p=w); L = np.zeros(5); N = 0
        for i in range(steps):
            j = torch.tensor(pm[i * B:(i + 1) * B], device=DEV); x, mk = augment(Xd[j].float().div(255)[:, None], Md[j]); y = Yd[j]
            with amp(): o = net(norm(x))
            lc = ls_ce(o["logits"], y); z0 = lc.new_zeros(()); la = o["A"].mean() if o["A"] is not None else z0      # Eq. (36)
            h = Hd[j]; ls = z0
            if o["A"] is not None and h.any():
                tg = F.adaptive_avg_pool2d(mk, o["A_logit"].shape[-2:]).clamp(0, 1); ls = F.binary_cross_entropy_with_logits(o["A_logit"][h], tg[h])
            loss = CFG["lam_cls"] * lc + CFG["lam_att"] * net.att * la + CFG["lam_seg"] * ls                       # Eq. (37) + mask term
            opt.zero_grad(set_to_none=True); sc.scale(loss).backward(); sc.unscale_(opt); nn.utils.clip_grad_norm_(net.parameters(), CFG["clip_grad"])
            sc.step(opt); sc.update(); sch.step()
            L += [loss.item() * len(y), lc.item() * len(y), la.item() * len(y), ls.item() * len(y), (o["logits"].argmax(1) == y).sum().item()]; N += len(y)
        o = predict(net, X[va]); yv = Y[va]; vc = ls_ce(o["logits"], yv).item(); vat = o["A"].mean().item() if "A" in o else 0.; acc = (o["logits"].argmax(1) == yv).float().mean().item()
        H.append(dict(epoch=ep, lr=opt.param_groups[1]["lr"], bb_lr=opt.param_groups[0]["lr"], train_loss=L[0] / N, train_cls=L[1] / N, train_att=L[2] / N, train_seg=L[3] / N, train_acc=L[4] / N,
                      val_loss=vc + CFG["lam_att"] * net.att * vat, val_cls=vc, val_att=vat, val_acc=acc, minutes=(time.time() - t0) / 60))
        if vc < best: best = vc; bad = 0; torch.save(net.state_dict(), run / "best.pt"); be = ep; bacc = acc
        else: bad += 1
        print(f"{a.protocol}/{name} s{seed} ep{ep:02d} loss {L[0]/N:.3f} seg {L[3]/N:.3f} val_acc {acc:.4f} val_loss {vc:.3f} {(time.time()-t0)/60:.1f} min", flush=True)
        if bad >= CFG["patience"]: break
    pd.DataFrame(H).to_csv(run / "history.csv", index=False); net.load_state_dict(torch.load(run / "best.pt", map_location=DEV, weights_only=True)); out = {}
    for nm, ix in (("val", va), ("test", te)):
        o = predict(net, X[ix]); out[nm + "_id"] = ix; out[nm + "_prob"] = torch.softmax(o["logits"], 1).numpy()
        if CFG["tta"]: out[nm + "_prob_tta"] = (out[nm + "_prob"] + torch.softmax(predict(net, X[ix].flip(-1))["logits"], 1).numpy()) / 2
        for q in ("wc", "wt", "rc", "rt"):
            if q in o: out[f"{nm}_{q}"] = o[q][:, :, 0, 0].numpy().astype(np.float32)
        if "A" in o: out[nm + "_A"] = o["A"][:, 0].numpy().astype(np.float32)
    if name in KEEP_CKPT: torch.save({k: (v.half() if v.is_floating_point() else v) for k, v in net.state_dict().items()}, run / "model_fp16.pt")
    (run / "best.pt").unlink()
    json.dump(dict(model=name, seed=seed, version=CFG["version"], max_epochs=E, params=npar, best_epoch=be, best_val_loss=best, best_val_acc=bacc, epochs_run=len(H), minutes=(time.time() - t0) / 60), open(run / "info.json", "w"))
    np.savez_compressed(run / "tmp.npz", **out); os.replace(run / "tmp.npz", run / "pred.npz")
    del net, Xd, Md; torch.cuda.empty_cache()


def cmd_train(a):
    d, X = load_work(a, a.protocol); MK = load_masks(a, d); names = a.models.split(",") if a.models else ORDER; seeds = [int(s) for s in a.seeds.split(",")] if a.seeds else CFG["seeds"]
    if a.subset:
        d = d.copy(); d.loc[d.groupby([a.protocol, "cls"]).cumcount() >= a.subset, a.protocol] = "unused"
    k, n = map(int, a.shard.split("/")); t0 = time.time(); last = 0
    todo = [(s, m) for s in seeds for m in names if not (Path(a.work) / "runs" / a.protocol / f"{m}_s{s}" / "pred.npz").exists()]
    for s, m in [(s, m) for s in seeds for m in names if (s, m) not in todo]: train_one(a, m, s, d, X, MK)   # checks the settings of finished runs
    print(f"runs to do: {len(todo)}, this GPU: {len(todo[k::n])}", flush=True)
    for q, (s, m) in enumerate(todo):
        if q % n != k: continue
        if (time.time() - t0 + last) / 3600 > a.max_hours: print("time budget reached; save the output and resume in a new session"); return
        t1 = time.time(); train_one(a, m, s, d, X, MK); last = max(last, time.time() - t1)
    print("shard finished")


# =============================================================== metrics and statistics
def ece(P, y, bins=15):
    c, ok = P.max(1), P.argmax(1) == y; b = np.minimum((c * bins).astype(int), bins - 1); return sum(abs(c[b == k].mean() - ok[b == k].mean()) * (b == k).mean() for k in range(bins) if (b == k).any())


def metrics(P, y):
    from sklearn.metrics import precision_recall_fscore_support as prf, roc_auc_score, matthews_corrcoef, cohen_kappa_score
    z = P.argmax(1); p, r, f, _ = prf(y, z, average="macro", zero_division=0)
    auc = np.mean([roc_auc_score(y == k, P[:, k]) for k in range(4) if 0 < (y == k).sum() < len(y)]) if len(set(y)) > 1 else np.nan
    m = dict(accuracy=(z == y).mean(), precision=p, recall=r, f1=f, auc=auc, mcc=matthews_corrcoef(y, z), kappa=cohen_kappa_score(y, z) if len(set(y) | set(z)) > 1 else np.nan)
    m = {k: 100 * v for k, v in m.items()}; m["ece"] = 100 * ece(P, y); m["brier"] = ((P - np.eye(4)[y]) ** 2).sum(1).mean(); return m


def gboot(v, g, B=2000, seed=0):
    """95% percentile CI of the mean of v, resampling whole patients / copy groups."""
    _, g = np.unique(g, return_inverse=True); s = np.bincount(g, v); n = np.bincount(g); r = np.random.default_rng(seed); k = len(n)
    i = r.integers(0, k, (B, k)); return np.percentile(s[i].sum(1) / n[i].sum(1), [2.5, 97.5])


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); q = np.empty(len(p)); r = 0
    for i, k in enumerate(o): r = max(r, min(1, (len(p) - i) * p[k])); q[k] = r
    return q


def load_runs(a, prot):
    R = {}
    for f in sorted((Path(a.work) / "runs" / prot).glob("*/pred.npz")):
        i = json.load(open(f.parent / "info.json")); R[i["model"], i["seed"]] = dict(np.load(f), info=i, dir=f.parent)
    return R


def load_net(r):
    n = ADCAF(r["info"]["model"], pretrained=False); n.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in torch.load(r["dir"] / "model_fp16.pt", map_location="cpu", weights_only=True).items()}); return n.to(DEV).eval()


def cmd_report(a):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from scipy import stats
    from sklearn.metrics import confusion_matrix, roc_curve, precision_recall_curve, average_precision_score, roc_auc_score
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 100, "savefig.dpi": 300, "savefig.bbox": "tight"})
    W = Path(a.work); O = W / "results"; O.mkdir(exist_ok=True); d, X = load_work(a, None); md = ["# Results for the paper\n"]; BL, OR, GR = "#1f6fb4", "#d9731a", "#3a8f3a"
    def tab(name, t, title, idx=False): t.to_csv(O / f"{name}.csv", index=idx); md.append(f"\n## {title}\n\n" + t.to_markdown(index=idx, floatfmt=".4g") + "\n"); print("\n" + title); print(t.to_string(index=idx))
    Rg = load_runs(a, "grouped"); Rr = load_runs(a, "random")
    if not Rg and not Rr: print("no finished runs"); return
    # ---- Table 14
    rows = []
    def t14(lbl, R, part, sel=None):
        S_ = [k for k in R if k[0] == "full"]
        if not S_: return
        ix = R[S_[0]][part + "_id"]; q = np.ones(len(ix), bool) if sel is None else sel(d.iloc[ix])
        if q.sum() < 5: return
        y, g = d.y.values[ix][q], d.group.values[ix][q]; M = pd.DataFrame([metrics(R[k][part + "_prob"][q], y) for k in S_]); c = np.mean([R[k][part + "_prob"][q].argmax(1) == y for k in S_], 0); lo, hi = gboot(c, g)
        rows.append({"Evaluation set": lbl, "Images": q.sum(), "Patients or groups": len(set(g)), "Classes": len(set(y)), "Seeds": len(S_), "Accuracy (%)": M.accuracy.mean(), "95% CI (groups)": f"{100*lo:.2f}-{100*hi:.2f}",
                     "Macro F1 (%)": M.f1.mean() if len(set(y)) == 4 else np.nan, "Macro AUC (%)": M.auc.mean() if len(set(y)) == 4 else np.nan, "ECE (%)": M.ece.mean(), "Brier": M.brier.mean()})
    t14("Validation, random slice split", Rr, "val"); t14("Testing folder, random slice split", Rr, "test"); t14("Grouped validation", Rg, "val"); t14("Grouped test", Rg, "test")
    S0 = [k for k in Rg if k[0] == "full"]
    if len(S0) and "test_prob_tta" in Rg[S0[0]]:
        ix = Rg[S0[0]]["test_id"]; y_, g_ = d.y.values[ix], d.group.values[ix]
        for lbl, P in (("Grouped test, flip TTA (mean over seeds)", None), (f"Grouped test, ensemble of {len(S0)} seeds + flip TTA", np.mean([Rg[k]["test_prob_tta"] for k in S0], 0))):
            if P is None: M_ = pd.DataFrame([metrics(Rg[k]["test_prob_tta"], y_) for k in S0]).mean(); c_ = np.mean([Rg[k]["test_prob_tta"].argmax(1) == y_ for k in S0], 0)
            else: M_ = pd.Series(metrics(P, y_)); c_ = (P.argmax(1) == y_).astype(float)
            lo, hi = gboot(c_, g_); rows.append({"Evaluation set": lbl, "Images": len(ix), "Patients or groups": len(set(g_)), "Classes": 4, "Seeds": len(S0), "Accuracy (%)": M_.accuracy, "95% CI (groups)": f"{100*lo:.2f}-{100*hi:.2f}", "Macro F1 (%)": M_.f1, "Macro AUC (%)": M_.auc, "ECE (%)": M_.ece, "Brier": M_.brier})
    for s in ("Figshare", "SARTAJ/untraced", "Br35H"): t14(f"Grouped test, {s}", Rg, "test", lambda e, s=s: (e.source == s).values)
    tab("table14_performance", pd.DataFrame(rows), "Table 14. Validation and held-out performance")
    R = Rg or Rr; prot = "grouped" if Rg else "random"; a.protocol = prot; md.insert(1, f"Protocol for everything below: **{prot}**. Tables 3-12 and 15-16 use the test partition unless stated.\n")
    if not any(k[0] == "full" for k in R): print("model 'full' is not trained yet"); (O / "RESULTS.md").write_text("\n".join(md)); return
    F0 = min(k for k in R if k[0] == "full"); r0 = R[F0]; ix = r0["test_id"]; e = d.iloc[ix]; y, g = e.y.values, e.group.values; P0 = r0["test_prob"]
    seeds = sorted(s for m, s in R if m == "full")
    # ---- Tables 3-7, Figs 2-6
    tab("table3_overall", pd.DataFrame(metrics(P0, y), index=[0]).T.reset_index().set_axis(["Metric", "Value"], axis=1), f"Table 3. ADCAF-Net, seed {F0[1]}, test partition (macro averages; AUC = macro one-vs-rest)")
    C = confusion_matrix(y, P0.argmax(1), labels=range(4)); dg = np.diag(C); pr, rc = dg / np.maximum(C.sum(0), 1), dg / np.maximum(C.sum(1), 1)
    ovr = lambda f: [100 * f(y == k, P0[:, k]) if 0 < (y == k).sum() < len(y) else np.nan for k in range(4)]
    tab("table4_7_classwise", pd.DataFrame({"Class": CLASSES, "Precision": 100 * pr, "Recall": 100 * rc, "F1": 200 * pr * rc / np.maximum(pr + rc, 1e-9), "Support": C.sum(1), "Errors": C.sum(1) - dg, "ROC AUC": ovr(roc_auc_score), "PR AUC": ovr(average_precision_score)}), "Tables 4-7. Class-wise results")
    fig, ax = plt.subplots(figsize=(5, 4.3)); ax.imshow(C, cmap="Blues"); ax.set_xticks(range(4), CLASSES, rotation=20); ax.set_yticks(range(4), CLASSES); ax.set_xlabel("Predicted label"); ax.set_ylabel("True label")
    for i in range(4):
        for j in range(4): ax.text(j, i, C[i, j], ha="center", va="center", color="white" if C[i, j] > C.max() / 2 else "black")
    fig.savefig(O / "fig5_confusion.png"); plt.close(fig)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for k in range(4):
        if not 0 < (y == k).sum() < len(y): continue
        q = roc_curve(y == k, P0[:, k]); ax[0].plot(q[0], q[1], label=CLASSES[k]); q = precision_recall_curve(y == k, P0[:, k]); ax[1].plot(q[1], q[0], label=CLASSES[k])
    ax[0].set(xlabel="False positive rate", ylabel="True positive rate", title="(a) ROC"); ax[1].set(xlabel="Recall", ylabel="Precision", title="(b) Precision-recall"); ax[0].legend(); fig.savefig(O / "fig6_roc_pr.png"); plt.close(fig)
    h = pd.read_csv(r0["dir"] / "history.csv"); fig, ax = plt.subplots(1, 4, figsize=(18, 3.6))
    for q, (k, t) in enumerate([("acc", "Accuracy"), ("loss", "Total loss"), ("cls", "Classification loss"), ("att", "Mean attention (loss)")]):
        ax[q].plot(h.epoch, h["train_" + k], label="Training", color=BL); ax[q].plot(h.epoch, h["val_" + k], label="Validation", color=OR); ax[q].set(title=t, xlabel="Epoch")
    ax[0].legend(); fig.savefig(O / "fig2_3_curves.png"); plt.close(fig)
    # ---- Tables 9-11, S1, 15
    names = [m for m in ORDER if any(k[0] == m for k in R)]; acc = {m: {s: 100 * (R[m, s]["test_prob"].argmax(1) == y).mean() for s in seeds if (m, s) in R} for m in names}
    s1 = pd.DataFrame(acc).T.reindex(columns=seeds); s1.columns = [f"seed {c}" for c in s1.columns]; s1.insert(0, "Model", [LABEL[m] for m in s1.index]); tab("tableS1_seed_accuracy", s1, "Table S1. Test accuracy (%) per seed")
    rows = []; cm = {m: np.mean([R[m, s]["test_prob"].argmax(1) == y for s in acc[m]], 0) for m in names}
    for m in names:
        v = np.array(list(acc[m].values())); n = len(v); sd = v.std(ddof=1) if n > 1 else np.nan; hw = stats.t.ppf(.975, n - 1) * sd / math.sqrt(n) if n > 1 else np.nan
        q = {"key": m, "Model": LABEL[m], "Parameters (M)": R[m, min(acc[m])]["info"]["params"] / 1e6, "Runs": n, "Mean accuracy (%)": v.mean(), "SD": sd, "95% t interval over seeds": f"{v.mean()-hw:.2f}-{v.mean()+hw:.2f}"}
        if m != "full":
            c = [s for s in acc[m] if s in acc["full"]]; D = np.array([acc["full"][s] - acc[m][s] for s in c]); q["ADCAF-Net minus model"] = D.mean()
            if len(c) > 1 and D.std(ddof=1) > 0: t = stats.ttest_1samp(D, 0); q.update({"t": t.statistic, "df": len(c) - 1, "p": t.pvalue})
            dif = np.mean([(R["full", s]["test_prob"].argmax(1) == y).astype(float) - (R[m, s]["test_prob"].argmax(1) == y) for s in c], 0); lo, hi = gboot(dif, g); q["95% CI over patients/groups"] = f"{100*lo:.2f} to {100*hi:.2f}"
        rows.append(q)
    T = pd.DataFrame(rows); fam = {"Tables 9-11": ["baseline", "wo_dpfrem", "wo_arf", "wo_ref", "wo_tad", "full_nomask"], "Table 15": ["conv_only", "conv_notad", "swin_only", "wo_dpfrem", "static", "capmatch"]}
    for f_, (t_, ks) in zip(("table9_11_ablation", "table15_controls"), fam.items()):
        extra = ["dpfrem", "dpfrem_arf"] if f_ == "table9_11_ablation" else []
        u = T[T.key.isin(ks + extra + ["full"])].copy()
        if "p" in u: w = u.key.isin(ks) & u.p.notna(); u.loc[w, "p (Holm)"] = holm(u.p[w]) if w.any() else np.nan
        tab(f_, u.drop(columns="key"), f"{t_}. Test accuracy, paired t-test over seeds, and group bootstrap of the difference")
    rows = []
    for m1, m2, what in (("full", "wo_tad", "Decoder in ADCAF-Net"), ("conv_only", "conv_notad", "Decoder in ConvNeXtV2 alone"), ("full", "full_nomask", "Mask supervision of the decoder")):
        c = [s_ for s_ in acc.get(m1, {}) if s_ in acc.get(m2, {})]
        if len(c) < 2: continue
        D = np.array([acc[m1][s_] - acc[m2][s_] for s_ in c]); t = stats.ttest_1samp(D, 0) if D.std(ddof=1) > 0 else None
        dif = np.mean([(R[m1, s_]["test_prob"].argmax(1) == y).astype(float) - (R[m2, s_]["test_prob"].argmax(1) == y) for s_ in c], 0); lo, hi = gboot(dif, g)
        rows.append({"Effect": what, "With": LABEL[m1], "Without": LABEL[m2], "Seeds": len(c), "Mean with (%)": np.mean([acc[m1][s_] for s_ in c]), "Mean without (%)": np.mean([acc[m2][s_] for s_ in c]),
                     "Difference (points)": D.mean(), "Seeds favouring 'with'": f"{(D > 0).sum()} of {len(c)}", "t": np.nan if t is None else t.statistic, "p": np.nan if t is None else t.pvalue, "95% CI over patients/groups": f"{100*lo:.2f} to {100*hi:.2f}"})
    if rows: tab("decoder_effect", pd.DataFrame(rows), "Decoder effect. Paired over seeds; confidence interval from resampling patients/groups")
    fa = Path(a.work) / "crop_audit.csv"
    if fa.exists():
        sus = pd.read_csv(fa).set_index("id").crop_suspect.reindex(ix).fillna(0).values.astype(bool); rows = []
        for m in names:
            v = [100 * (R[m, s_]["test_prob"].argmax(1) == y)[~sus].mean() for s_ in acc[m]]
            rows.append({"Model": LABEL[m], "All test images (%)": np.mean(list(acc[m].values())), f"Without {sus.sum()} damaged crops (%)": np.mean(v)})
        tab("crop_sensitivity", pd.DataFrame(rows), f"Crop sensitivity. Test accuracy with and without the {sus.sum()} test images whose crop looks damaged")
    if "test_prob_tta" in r0:
        er = []
        for m in names:
            ss = list(acc[m]); P = np.mean([R[m, s_]["test_prob_tta"] for s_ in ss], 0); c_ = (P.argmax(1) == y).astype(float); lo, hi = gboot(c_, g)
            er.append({"Model": LABEL[m], "Seeds": len(ss), "Single model (%)": np.mean(list(acc[m].values())), "With flip TTA (%)": np.mean([100 * (R[m, s_]["test_prob_tta"].argmax(1) == y).mean() for s_ in ss]),
                       "Ensemble of seeds + TTA (%)": 100 * c_.mean(), "95% CI (groups)": f"{100*lo:.2f}-{100*hi:.2f}", "Ensemble macro F1 (%)": metrics(P, y)["f1"]})
        tab("table_ensemble", pd.DataFrame(er), "Ensembles. Test accuracy of single models, flip TTA, and the seed ensemble (compare models only within one column)")
    # ---- gates: Table 8, Figs 7-9
    if "test_wc" in r0:
        wc = np.concatenate([R["full", s]["test_wc"] for s in seeds]); rcg = np.concatenate([R["full", s]["test_rc"] for s in seeds]); rtg = np.concatenate([R["full", s]["test_rt"] for s in seeds]); yy = np.tile(y, len(seeds)); wt = np.concatenate([R["full", s]["test_wt"] for s in seeds])
        tab("table8_gates", pd.DataFrame([{"Class": c, "Raw ConvNeXtV2": rcg[q].mean(), "Raw Swin V2": rtg[q].mean(), "Normalized ConvNeXtV2": wc[q].mean(), "Normalized Swin V2": wt[q].mean(), "Within-class SD of normalized weight": wc[q].std(), "SD of image-level mean": np.mean([R["full", s]["test_wc"][(y == k) if k < 4 else slice(None)].mean(1).std() for s in seeds])}
            for k, (c, q) in enumerate([(c, yy == i) for i, c in enumerate(CLASSES)] + [("all", slice(None))])]), "Table 8. Gates over all test images, channels, and seeds")
        w0 = r0["test_wc"]; tab("gate_variation", pd.DataFrame([{"Between channels (SD of channel means)": w0.mean(0).std(), "Across images within a channel (mean SD)": w0.std(0).mean(), "Image-level mean (SD)": w0.mean(1).std()}]), "Section 4.13. Where the normalized ConvNeXtV2 weight varies")
        fig, ax = plt.subplots(1, 3, figsize=(17, 4)); q = np.random.default_rng(0).permutation(len(w0))[:50]
        for t, (z, c) in enumerate(((w0, "ConvNeXtV2"), (r0["test_wt"], "Swin V2"))): im = ax[t].imshow(z[q], aspect="auto", cmap="viridis"); ax[t].set(title=f"{c}: normalized weight", xlabel="Channel", ylabel="Test image"); fig.colorbar(im, ax=ax[t])
        ax[2].hist(w0.ravel(), 60, alpha=.6, color=BL, label="ConvNeXtV2"); ax[2].hist(r0["test_wt"].ravel(), 60, alpha=.6, color=OR, label="Swin V2"); ax[2].legend(); ax[2].set(title="Distribution", xlabel="Normalized weight"); fig.savefig(O / "fig8_9_gates.png"); plt.close(fig)
    # ---- tests that need the trained networks
    if not a.skip_tests and (r0["dir"] / "model_fp16.pt").exists(): network_tests(a, d, X, R, seeds, O, tab, plt, (BL, OR, GR))
    shortcut_tests(a, d, prot, tab)
    (O / "RESULTS.md").write_text("\n".join(md)); print("\nSaved to", O)


def eigencam(f):
    f = f.float().flatten(2); u, s, v = torch.linalg.svd(f, full_matrices=False); m = v[:, 0]; n = int(round(m.shape[1] ** .5))
    sg = torch.sign((f.mean(1) * m).sum(1, keepdim=True)); m = (m * torch.where(sg == 0, torch.ones_like(sg), sg)).clamp_min(0); return m.reshape(-1, 1, n, n)
up = lambda m: F.interpolate(m.float(), size=(CFG["img"],) * 2, mode="bilinear", align_corners=False)[:, 0]
def center_prior(n): i = torch.arange(CFG["img"]).float() - (CFG["img"] - 1) / 2; s = CFG["img"] / 5; k = torch.exp(-i ** 2 / (2 * s * s)); return (k[:, None] * k)[None].expand(n, -1, -1)


def network_tests(a, d, X, R, seeds, O, tab, plt, col):
    from sklearn.metrics import roc_auc_score
    from sklearn.manifold import TSNE
    BL, OR, GR = col; ix = R["full", seeds[0]]["test_id"]; y = d.y.values[ix]; g = d.group.values[ix]; Xt = X[ix]; yt = torch.tensor(y); acc = lambda o: 100 * (o["logits"].argmax(1).numpy() == y).mean(); T = []; nets = {}
    S_ = [s for s in seeds if (R["full", s]["dir"] / "model_fp16.pt").exists()]
    add = lambda q, t, m, v: T.append({"Question": q, "Test": t, "Measure": m, "Result": v, "Seeds": len(S_)})
    ms = lambda v: f"{np.mean(v):.3f} ± {np.std(v, ddof=1):.3f}" if len(v) > 1 else f"{v[0]:.3f}"
    # 1 gates under controlled degradation of one branch
    def deg(kind, lev, branch):
        def f(x):
            b = {"blur": lambda: gblur(x, lev), "noise": lambda: (x + torch.randn_like(x) * lev).clamp(0, 1), "zero": lambda: x * 0}[kind](); return (norm(b), norm(x)) if branch == "ConvNeXtV2" else (norm(x), norm(b))
        return f
    rows = []
    for s in S_:
        net = load_net(R["full", s]); torch.manual_seed(0); b0 = predict(net, Xt); w0 = b0["wc"].mean((1, 2, 3)).numpy()
        for br in ("ConvNeXtV2", "Swin V2"):
            for kind, lev in (("blur", 1.), ("blur", 2.), ("blur", 4.), ("noise", .05), ("noise", .1), ("noise", .2), ("zero", 1.)):
                o = predict(net, Xt, f=deg(kind, lev, br)); w = o["wc"].mean((1, 2, 3)).numpy(); sh = (w - w0) * (1 if br == "Swin V2" else -1)
                rows.append(dict(seed=s, branch=br, kind=kind, level=lev, shift=sh.mean(), frac=(sh > 0).mean(), dacc=acc(o) - acc(b0)))
        # 2 decoder: trained network with a spatially uniform map of the same mean, amplitude statistics
        A = b0["A"][:, 0]; u = predict(net, Xt, uniform_map=True); rows[-1].update(uni=acc(u) - acc(b0), amin=A.amin((1, 2)).mean().item(), amax=A.amax((1, 2)).mean().item(), amean=A.mean().item(), asd=A.std((1, 2)).mean().item()); del net
    D = pd.DataFrame(rows); t = D.groupby(["branch", "kind", "level"], sort=False)[["shift", "frac", "dacc"]].mean().reset_index()
    tab("gate_degradation", t.rename(columns=dict(branch="Degraded branch", kind="Degradation", level="Level", shift="Weight shift away from it", frac="Images shifting the expected way", dacc="Accuracy change (points)")), "Table 16a. Response of the gates to degradation of one branch")
    add("Do gates follow branch quality?", "Blur, noise, or zero one branch", "Mean weight shift away from that branch (see gate_degradation.csv)", f"{t['shift'].mean():+.4f}; expected direction in {100*t['frac'].mean():.0f}% of images")
    K = D.dropna(subset=["amean"]) if "amean" in D else D.iloc[:0]
    # 3 do gates predict which encoder is right?
    v = []; nd = []
    for s in seeds:
        if ("conv_only", s) in R and ("swin_only", s) in R:
            c = R["conv_only", s]["test_prob"].argmax(1) == y; w = R["swin_only", s]["test_prob"].argmax(1) == y; q = c != w; nd.append(int(q.sum()))
            if len(set(c[q])) == 2: v.append(roc_auc_score(c[q], R["full", s]["test_wc"][q].mean(1)))
    if nd: add("Do gates predict branch error?", "Image-level ConvNeXtV2 weight vs. which single encoder is correct (images where they disagree)", "AUC (0.5 = no information)", (ms(v) if v else "not computable") + f"; disagreeing images per seed {nd}")
    add("Does the decoder help?", "Map replaced by a uniform map of the same mean, no retraining", "Change in accuracy (points)", ms(K.uni.tolist()))
    for m, n in (("wo_tad", "All-ones map, retrained (w/o TAD)"), ("full_lam0", "Decoder trained with lambda_2 = 0")):
        c = [s for s in seeds if (m, s) in R]
        if c: add("Does the decoder help?", n, "Change in accuracy (points)", ms([100 * ((R[m, s]["test_prob"].argmax(1) == y).mean() - (R["full", s]["test_prob"].argmax(1) == y).mean()) for s in c]))
    add("Map amplitude (Section 4.7)", "Decoder map on the test partition", "min / max / mean / spatial SD per image", " / ".join(f"{K[c].mean():.5f}" for c in ("amin", "amax", "amean", "asd")))
    # 4 localization on Figshare slices of TEST patients, with expert masks
    net = load_net(R["full", S_[0]]); fi = Path(a.work) / "figshare_index.csv"
    if fi.exists():
        fx = pd.read_csv(fi, dtype=str, keep_default_na=False); tp = set(d.patient.values[ix]) - {""}; q = fx[fx.patient.isin(tp)]; tr = set(d[d[a.protocol].isin(["train", "val"])].patient); q = q[~q.patient.isin(tr)]
        if len(q) >= 5:
            L = [load_mat(p) for p in q.file]; n = CFG["img"]; PP = [preprocess(l[0], l[1], mres=n) for l in L]; Xi = torch.tensor(np.stack([p[0] for p in PP])); M = torch.tensor(np.stack([p[1] for p in PP])) > .5
            o = predict(net, Xi, full=True); maps = {"TAD map": up(o["A"]), "Eigen-CAM (fused features)": up(eigencam(o["fr"])), "Centered prior": center_prior(len(Xi))}; rows = []; ar = M.flatten(1).sum(1).clamp_min(1)
            for nm, m in maps.items():
                f = m.flatten(1); hit = M.flatten(1)[torch.arange(len(f)), f.argmax(1)].float().numpy(); rk = f.argsort(1, descending=True).argsort(1); dc = (2 * ((rk < ar[:, None]) & M.flatten(1)).sum(1) / (2 * ar)).numpy()
                c1, c2 = gboot(hit, q.patient.values), gboot(dc, q.patient.values); rows.append({"Map": nm, "Slices": len(q), "Patients": q.patient.nunique(), "Pointing-game hit rate": hit.mean(), "95% CI": f"{c1[0]:.3f}-{c1[1]:.3f}", "Dice at true tumor area": dc.mean(), "95% CI ": f"{c2[0]:.3f}-{c2[1]:.3f}"})
            tab("localization", pd.DataFrame(rows), "Table 16b. Localization against expert masks (Figshare slices of held-out patients)"); add("Does the map cover the tumor?", "TAD map vs. expert masks", "Pointing-game hit rate; Dice (comparators in localization.csv)", f"{rows[0]['Pointing-game hit rate']:.3f}; {rows[0]['Dice at true tumor area']:.3f}")
            inside = (maps["TAD map"] * M).flatten(1).sum(1) / maps["TAD map"].flatten(1).sum(1).clamp_min(1e-9); od = inside.argsort(descending=True); nn_ = min(4, len(od) // 2); sel = torch.cat([od[:nn_], od[-nn_:]])
            fig, ax = plt.subplots(3, len(sel), figsize=(2 * len(sel), 6.2), squeeze=False)
            for c, i in enumerate(sel.tolist()):
                for r_, m in enumerate((None, maps["TAD map"][i], maps["Eigen-CAM (fused features)"][i])):
                    ax[r_, c].imshow(Xi[i], cmap="gray"); ax[r_, c].contour(M[i], [.5], colors="cyan", linewidths=.8); ax[r_, c].axis("off")
                    if m is not None: ax[r_, c].imshow(m, cmap="inferno", alpha=.5)
                ax[0, c].set_title(("best " if c < nn_ else "worst ") + f"{inside[i]:.2f}\n{L[i][2]}", fontsize=9)
            fig.suptitle("Rows: image with expert contour, TAD map, Eigen-CAM. Number: share of TAD attention inside the tumor."); fig.savefig(O / "fig_maps_best_worst.png"); plt.close(fig)
    # 5 occlusion
    tum = np.where(y != 2)[0]; o = predict(net, Xt[tum], full=True); p0 = torch.softmax(o["logits"], 1)[torch.arange(len(tum)), yt[tum]]; n = CFG["img"]; k = int(.1 * n * n); r = torch.Generator().manual_seed(0); rows = {}
    blob = up(F.avg_pool2d(torch.rand(len(tum), 1, 7, 7, generator=r), 3, 1, 1))
    fg = (gblur(Xt[tum][:, None].float(), 2.) > 12)[:, 0].float()
    for nm, m in (("high TAD area", up(o["A"])), ("high Eigen-CAM area", up(eigencam(o["fr"]))), ("random head area", blob), ("low TAD area", -up(o["A"]))):
        f = (m - m.amin((1, 2), keepdim=True) + 1e-3) * fg; rk = f.flatten(1).argsort(1, descending=True).argsort(1).reshape(-1, n, n) < k; Z = Xt[tum].clone().float(); mu = (Z * fg).sum((1, 2)) / fg.sum((1, 2)).clamp_min(1); Z = torch.where(rk, mu[:, None, None], Z)
        q = torch.softmax(predict(net, Z.to(torch.uint8))["logits"], 1)[torch.arange(len(tum)), yt[tum]]; dr = (p0 - q).numpy(); c = gboot(dr, g[tum]); rows[nm] = dr.mean(), c
    tab("occlusion", pd.DataFrame([{"Occluded 10% of the image": a_, "Drop in true-class probability": v[0], "95% CI": f"{v[1][0]:.3f} to {v[1][1]:.3f}"} for a_, v in rows.items()]), "Table 16c. Occlusion test on tumor images")
    add("Does the highlighted area matter?", "Occlude high-TAD vs. random area", "Drop in true-class probability", f"{rows['high TAD area'][0]:.3f} vs. {rows['random head area'][0]:.3f}")
    c = [metrics(R["full", s]["test_prob"], y) for s in seeds]; add("Are probabilities calibrated?", "Test partition, 15 bins", "ECE (%); Brier score", ms([m["ece"] for m in c]) + "; " + ms([m["brier"] for m in c]))
    # 6 descriptive features: Figs 12, 15, 16, Table 12
    o = predict(net, Xt, full=True); G = {k: o[q].mean((2, 3)).numpy() for k, q in (("ConvNeXtV2", "fc"), ("Swin V2", "ft"), ("Fusion", "ff"))}
    tab("table12_activation", pd.DataFrame([{"Branch": k, "Mean": o[q].mean().item(), "SD": o[q].std().item()} for k, q in (("ConvNeXtV2", "fc"), ("Swin V2", "ft"), ("Fusion", "ff"))]), "Table 12. Activation after the projection / fusion GELU, all test images, positions, and channels")
    cka = lambda a_, b_: (lambda a_, b_: np.linalg.norm(a_.T @ b_) ** 2 / (np.linalg.norm(a_.T @ a_) * np.linalg.norm(b_.T @ b_)))(a_ - a_.mean(0), b_ - b_.mean(0)); prs = [("ConvNeXtV2", "Swin V2"), ("ConvNeXtV2", "Fusion"), ("Swin V2", "Fusion")]
    tab("fig15_similarity", pd.DataFrame([{"Pair": f"{p} - {q}", "Pearson r (pooled features, channels paired by index)": np.corrcoef(G[p].ravel(), G[q].ravel())[0, 1], "Linear CKA (no pairing needed)": cka(G[p], G[q])} for p, q in prs]), "Section 4.24 / Fig. 15. Feature similarity")
    fig, ax = plt.subplots(figsize=(9, 3.5)); [ax.plot(v.mean(0), label=k, color=c_, lw=1) for (k, v), c_ in zip(G.items(), col)]; ax.legend(); ax.set(xlabel="Channel", ylabel="Mean activation"); fig.savefig(O / "fig12_channels.png"); plt.close(fig)
    emb = o["emb"].numpy(); Es = [("t-SNE", TSNE(2, perplexity=min(30, len(emb) // 4), random_state=0, init="pca").fit_transform(emb))]
    try: import umap; Es.append(("UMAP", umap.UMAP(random_state=0).fit_transform(emb)))
    except Exception as ex: print("UMAP skipped:", repr(ex)[:80])
    fig, ax = plt.subplots(1, len(Es), figsize=(5.5 * len(Es), 4.5), squeeze=False)
    for q, (t_, z) in enumerate(Es):
        for k_, c_ in enumerate(CLASSES): ax[0, q].scatter(*z[y == k_].T, s=6, label=c_)
        ax[0, q].set_title(t_)
    ax[0, 0].legend(); fig.savefig(O / "fig16_embedding.png"); plt.close(fig)
    tab("table16_tests", pd.DataFrame(T), "Table 16. Tests of the gates, decoder, and probabilities")


def shortcut_tests(a, d, prot, tab):
    from sklearn.ensemble import RandomForestClassifier
    X = np.load(Path(a.work) / "images.npy"); tr, te = (d[prot] == "train").values, (d[prot] == "test").values; n = X.shape[1]; b = n // 16
    sm = lambda Z, k: np.stack([cv2.resize(z, (k, k), interpolation=cv2.INTER_AREA).ravel() for z in Z]); t = X.copy(); t[:, b:-b, b:-b] = 0
    sets = {"File properties only (size, aspect ratio, channels)": np.c_[d.h, d.w, d.w / d.h, d.ch], f"Outer border of {b} pixels only": sm(t, 32), "8 x 8 thumbnail": sm(X, 8)}; rows = []
    for k, Z in sets.items():
        q = RandomForestClassifier(300, random_state=0, n_jobs=-1, min_samples_leaf=2).fit(Z[tr], d.y[tr]).predict(Z[te]); y = d.y[te].values
        rows.append({"Input": k, "Four-class accuracy (%)": 100 * (q == y).mean(), "Majority class (%)": 100 * np.bincount(y).max() / len(y), "Tumor vs. no tumor (%)": 100 * ((q == 2) == (y == 2)).mean(), "Majority (%)": 100 * max((y == 2).mean(), (y != 2).mean())})
    tab("shortcuts", pd.DataFrame(rows), "Table 16d. How much can be predicted without looking at the tumor (random forest)")


def main():
    p = argparse.ArgumentParser(); p.add_argument("cmd", choices=["prepare", "train", "report", "audit"]); p.add_argument("--solidity", type=float, default=.85); p.add_argument("--data", default="/kaggle/input"); p.add_argument("--work", default="/kaggle/working/adcaf")
    p.add_argument("--search", nargs="*", default=["/kaggle/input"]); p.add_argument("--dup-thr", type=float, default=.90); p.add_argument("--protocol", default="grouped", choices=["grouped", "random"])
    p.add_argument("--models", default=""); p.add_argument("--seeds", default=""); p.add_argument("--shard", default="0/1"); p.add_argument("--epochs", type=int, default=0); p.add_argument("--subset", type=int, default=0, help="images per class and partition, for a quick test")
    p.add_argument("--batch", type=int, default=0, help="only if the GPU runs out of memory"); p.add_argument("--reuse", default="", help="split_manifest.csv of the first run, to keep the same split"); p.add_argument("--max-hours", type=float, default=11.); p.add_argument("--skip-tests", action="store_true"); p.add_argument("--no-pretrained", action="store_true"); a = p.parse_args()
    if a.no_pretrained: CFG["pretrained"] = False
    if a.batch: CFG["batch"] = a.batch
    {"prepare": cmd_prepare, "train": cmd_train, "report": cmd_report, "audit": cmd_audit}[a.cmd](a)


if __name__ == "__main__": main()
