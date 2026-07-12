import os
import io
import logging
import uuid
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image
import cv2
import torch
from fastapi import FastAPI, File, UploadFile, Form, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse
from upload_safety import safe_image_name

# ---------- MiDaS 로드 ----------
MODEL_TYPE = "DPT_Hybrid"  # DPT_Large | DPT_Hybrid | MiDaS_small
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(10 * 1024 * 1024)))
MAX_IMAGE_PIXELS = int(os.getenv("MAX_IMAGE_PIXELS", "25000000"))
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp"}
logger = logging.getLogger(__name__)
midas = None
midas_transform = None
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

app = FastAPI(title="3D Visualizer")
cors_origins = [origin.strip() for origin in os.getenv("CORS_ORIGINS", "http://localhost:5173").split(",") if origin.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

PUBLIC_DIR = Path(__file__).parent / "public"
OUTPUTS_DIR = PUBLIC_DIR / "outputs"
UPLOADS_DIR = PUBLIC_DIR / "uploads"
for d in [PUBLIC_DIR, OUTPUTS_DIR, UPLOADS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# 정적 파일 서빙: http://localhost:8000/files/...
app.mount("/files", StaticFiles(directory=PUBLIC_DIR), name="files")


def load_midas(model_type: str = MODEL_TYPE):
    global midas, midas_transform
    if midas is not None:
        return midas, midas_transform
    midas = torch.hub.load("intel-isl/MiDaS", model_type)
    midas.to(device).eval()
    transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
    if "DPT" in model_type:
        midas_transform = transforms.dpt_transform
    else:
        midas_transform = transforms.small_transform
    return midas, midas_transform


def estimate_depth(img_rgb: np.ndarray, invert: bool = False) -> np.ndarray:
    model, transform = load_midas()
    img_pil = Image.fromarray(img_rgb)
    inp = transform(img_pil).to(device)
    with torch.no_grad():
        pred = model(inp)
        if pred.ndim == 2:
            pred = pred.unsqueeze(0)
        depth = torch.nn.functional.interpolate(
            pred.unsqueeze(1), size=img_rgb.shape[:2], mode="bicubic", align_corners=False
        ).squeeze().cpu().numpy().astype(np.float32)
    dmin, dmax = float(depth.min()), float(depth.max())
    depth01 = (depth - dmin) / (dmax - dmin + 1e-8)
    if invert:
        depth01 = 1.0 - depth01
    depth01 = cv2.bilateralFilter(depth01, d=0, sigmaColor=0.1, sigmaSpace=7)
    return depth01


def write_obj_mesh(out_prefix: Path, img_rgb: np.ndarray, depth01: np.ndarray, scale=0.7, step=4):
    h, w = depth01.shape
    tex_path = f"{out_prefix.name}_texture.png"
    Image.fromarray(img_rgb).save(out_prefix.with_name(tex_path))

    ys = np.arange(0, h, step)
    xs = np.arange(0, w, step)
    H, W = len(ys), len(xs)
    zz_scale = float(max(h, w)) * float(scale)
    vertices, uvs = [], []
    for j, y in enumerate(ys):
        for i, x in enumerate(xs):
            z = float(depth01[y, x]) * zz_scale
            vx = float(x) - (w / 2.0)
            vy = (float(h) - float(y)) - (h / 2.0)
            vertices.append((vx, vy, -z))
            u = x / max(1, (w - 1))
            v = 1.0 - (y / max(1, (h - 1)))
            uvs.append((u, v))

    def vidx(j, i):
        return j * W + i + 1

    faces = []
    for j in range(H - 1):
        for i in range(W - 1):
            v1, v2, v3, v4 = vidx(j, i), vidx(j, i + 1), vidx(j + 1, i), vidx(j + 1, i + 1)
            faces.append((v1, v2, v3))
            faces.append((v2, v4, v3))

    mtl_path = out_prefix.with_suffix(".mtl")
    with open(mtl_path, "w", encoding="utf-8") as f:
        f.write("newmtl material_0\n")
        f.write("Ka 1.000 1.000 1.000\n")
        f.write("Kd 1.000 1.000 1.000\n")
        f.write("Ks 0.000 0.000 0.000\n")
        f.write(f"map_Kd {tex_path}\n")

    obj_path = out_prefix.with_suffix(".obj")
    with open(obj_path, "w", encoding="utf-8") as f:
        f.write(f"mtllib {mtl_path.name}\n")
        for (vx, vy, vz) in vertices:
            f.write(f"v {vx:.6f} {vy:.6f} {vz:.6f}\n")
        for (u, v) in uvs:
            f.write(f"vt {u:.6f} {v:.6f}\n")
        f.write("usemtl material_0\n")
        for (a, b, c) in faces:
            f.write(f"f {a}/{a} {b}/{b} {c}/{c}\n")
    return obj_path, mtl_path, out_prefix.with_name(tex_path)


def write_ply_pointcloud(out_path: Path, img_rgb: np.ndarray, depth01: np.ndarray, scale=0.7, step=2):
    h, w = depth01.shape
    zz_scale = float(max(h, w)) * float(scale)
    points, colors = [], []
    for y in range(0, h, step):
        for x in range(0, w, step):
            z = float(depth01[y, x]) * zz_scale
            vx = float(x) - (w / 2.0)
            vy = (float(h) - float(y)) - (h / 2.0)
            points.append((vx, vy, -z))
            r, g, b = img_rgb[y, x]
            colors.append((int(r), int(g), int(b)))

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(points)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")
        for (p, c) in zip(points, colors):
            f.write(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {c[0]} {c[1]} {c[2]}\n")
    return out_path


def shaded_image(img_rgb: np.ndarray, depth01: np.ndarray):
    dzdx = cv2.Sobel(depth01, cv2.CV_32F, 1, 0, ksize=3)
    dzdy = cv2.Sobel(depth01, cv2.CV_32F, 0, 1, ksize=3)
    nx = -dzdx * 2.0
    ny = -dzdy * 2.0
    nz = np.ones_like(depth01, dtype=np.float32)
    n = np.stack([nx, ny, nz], axis=-1)
    n /= (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-8)
    L = np.array([0.4, 0.3, 0.85], dtype=np.float32)
    L /= (np.linalg.norm(L) + 1e-8)
    lambert = np.clip((n * L).sum(axis=-1), 0.0, 1.0)
    shade = np.clip(0.35 + 0.75 * lambert, 0.0, 1.0)
    out = (img_rgb.astype(np.float32) * shade[..., None])
    return np.clip(out, 0, 255).astype(np.uint8)


def resize_max_side(img: Image.Image, max_side: int = 1024) -> Image.Image:
    w, h = img.size
    s = max(w, h)
    if s <= max_side:
        return img
    r = max_side / s
    return img.resize((int(w * r), int(h * r)), Image.LANCZOS)


@app.post("/api/convert")
async def convert(request: Request,
                  file: UploadFile = File(...),
                  scale: float = Form(0.8, ge=0.05, le=3.0),
                  downsample: int = Form(4, ge=1, le=32),
                  invert: bool = Form(False)):
    try:
        if file.content_type not in ALLOWED_CONTENT_TYPES:
            raise HTTPException(status_code=415, detail="Only JPEG, PNG, and WebP images are supported.")
        raw = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(raw) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Uploaded image is too large.")
        if not raw:
            raise HTTPException(status_code=400, detail="Uploaded image is empty.")

        job = f"job-{uuid.uuid4().hex}"
        job_dir = OUTPUTS_DIR / job
        job_dir.mkdir(parents=True, exist_ok=True)
        safe_stem = safe_image_name(file.filename)
        up_path = job_dir / f"{safe_stem}.source"
        with open(up_path, "wb") as f:
            f.write(raw)

        img = Image.open(io.BytesIO(raw))
        if img.width * img.height > MAX_IMAGE_PIXELS:
            raise HTTPException(status_code=413, detail="Image dimensions are too large.")
        img = img.convert("RGB")
        img = resize_max_side(img, 1024)
        img_rgb = np.array(img)

        # 깊이 추정 & 결과 생성
        depth01 = estimate_depth(img_rgb, invert=invert)

        # shaded
        shaded = shaded_image(img_rgb, depth01)
        shaded_path = job_dir / f"{safe_stem}_shaded.png"
        Image.fromarray(shaded).save(shaded_path)

        # depth colormap (디버그)
        dvis = (depth01 * 255).astype(np.uint8)
        dvis = cv2.applyColorMap(dvis, cv2.COLORMAP_MAGMA)
        depth_path = job_dir / f"{safe_stem}_depth.png"
        Image.fromarray(dvis[..., ::-1]).save(depth_path)

        # mesh & pointcloud
        obj_prefix = job_dir / safe_stem
        obj_path, mtl_path, tex_path = write_obj_mesh(obj_prefix, img_rgb, depth01, scale=scale, step=downsample)
        ply_path = write_ply_pointcloud(job_dir / f"{safe_stem}.ply", img_rgb, depth01,
                                        scale=scale, step=max(1, downsample // 2))

        # URL 구성
        base = str(request.base_url).rstrip("/") + "/files"
        def url(p: Path):
            rel = p.relative_to(PUBLIC_DIR).as_posix()
            return f"{base}/{rel}"

        return JSONResponse({
            "job": job,
            "shaded_url": url(shaded_path),
            "depth_url": url(depth_path),
            "obj_url": url(obj_path),
            "mtl_url": url(mtl_path),
            "texture_url": url(tex_path),
            "ply_url": url(ply_path)
        })
    except HTTPException:
        raise
    except (Image.UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=400, detail="The upload is not a valid image.") from exc
    except Exception:
        logger.exception("Image conversion failed for job=%s", locals().get("job", "unassigned"))
        return JSONResponse({"error": "Image conversion failed."}, status_code=500)


@app.get("/")
async def root():
    return {"ok": True}


@app.get("/health")
async def health():
    return {"status": "ok", "model_loaded": midas is not None, "device": str(device)}
