from __future__ import annotations

import base64
import hashlib
import io
import uuid
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import streamlit as st
import streamlit.components.v1 as components
import torch
import torch.nn as nn
from PIL import Image, ImageEnhance, ImageOps

APP_NAME = "ChromaLines"
TAGLINE = ""
MODEL_PATH = Path(__file__).parent / "ep26.pth"
MODEL_INPUT_SIZE = 256

def init_state() -> None:
    defaults = {
        "page": "Studio",
        "gallery": [],
        "output_image": None,
        "output_bytes": None,
        "output_meta": None,
        "preprocess_applied": False,
        "preprocessed_image": None,
        "sketch_hash": None,
        "output_size": 512,
        "access_output": None,
        "access_output_remap": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

def apply_theme() -> None:
    css = """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;700&display=swap');

    :root {
        --text-main: #0f172a;
        --text-soft: #475569;
        --brand-a: #8b5cf6;
        --brand-b: #06b6d4;
        --brand-c: #ec4899;
        --glass: rgba(255, 255, 255, 0.68);
        --glass-border: rgba(255, 255, 255, 0.72);
        --surface: rgba(255, 255, 255, 0.62);
        --radius: 18px;
    }

    .stApp {
        background:
            radial-gradient(circle at 10% 10%, rgba(139, 92, 246, 0.20), transparent 40%),
            radial-gradient(circle at 90% 20%, rgba(6, 182, 212, 0.20), transparent 42%),
            radial-gradient(circle at 60% 80%, rgba(236, 72, 153, 0.18), transparent 44%),
            #f8fafc;
        color: var(--text-main);
        font-family: 'Inter', sans-serif;
    }

    [data-testid="stSidebar"] { display: none !important; }
    [data-testid="collapsedControl"] { display: none !important; }
    header[data-testid="stHeader"] { background: transparent; }

    h1, h2, h3, h4 {
        font-family: 'Space Grotesk', sans-serif;
        letter-spacing: -0.02em;
    }

    .brand {
        display: flex;
        align-items: center;
        gap: 0.7rem;
        font-size: 1.5rem;
        font-weight: 800;
        font-family: 'Space Grotesk', sans-serif;
        background: linear-gradient(90deg, var(--brand-c), var(--brand-a), var(--brand-b));
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    .header-wrap {
        background: var(--glass);
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        border: 1px solid var(--glass-border);
        border-radius: 16px;
        box-shadow: 0 12px 28px rgba(15, 23, 42, 0.08);
        padding: 0.75rem 1.1rem;
    }

    /* Sticky header anchored via marker element */
    div[data-testid="stVerticalBlock"] div:has(div.sticky-marker) {
        position: sticky;
        top: 0.8rem;
        z-index: 999;
    }

    .sticky-marker {
        border-bottom: 0;
        margin-bottom: 0;
        height: 0.01px;
    }

    .caption-soft {
        color: var(--text-soft);
        font-size: 0.95rem;
    }

    .panel-card {
        background: var(--surface);
        backdrop-filter: blur(14px);
        -webkit-backdrop-filter: blur(16px);
        border: 1px solid var(--glass-border);
        border-radius: var(--radius);
        padding: 1.5rem;
        box-shadow: 0 10px 28px rgba(30, 41, 59, 0.08);
        margin-bottom: 1.5rem;
    }

    .panel-title {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.1rem;
        margin-bottom: 1rem;
    }

    div[data-testid='stFileUploaderDropzone'] {
        border: 2px dashed rgba(139, 92, 246, 0.45);
        background: rgba(255, 255, 255, 0.55);
        border-radius: 16px;
        transition: all 0.25s ease;
        padding: 2.2rem 1rem;
        backdrop-filter: blur(10px);
    }
    div[data-testid='stFileUploaderDropzone']:hover {
        border-color: var(--brand-c);
        background: rgba(255, 255, 255, 0.78);
    }

    div.stButton > button[kind='primary'] {
        background: linear-gradient(135deg, var(--brand-c), var(--brand-a), var(--brand-b));
        color: white;
        border: none;
        border-radius: 14px;
        padding: 0.72rem 1.2rem;
        font-weight: 700;
        box-shadow: 0 8px 20px rgba(139, 92, 246, 0.32);
    }
    div.stButton > button[kind='primary']:hover {
        transform: translateY(-1px);
        color: white;
    }

    .pill-row { display: flex; gap: 0.6rem; flex-wrap: wrap; margin-top: 0.8rem; }
    .pill {
        background: rgba(255, 255, 255, 0.80);
        color: #4c1d95;
        padding: 0.4rem 0.9rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
        border: 1px solid var(--glass-border);
    }

    .masonry { column-count: 3; column-gap: 1.5rem; }
    .gallery-card {
        background: var(--surface);
        backdrop-filter: blur(12px);
        border: 1px solid var(--glass-border);
        border-radius: var(--radius);
        padding: 1rem;
        margin-bottom: 1.5rem;
        width: 100%;
        box-shadow: 0 10px 22px rgba(30, 41, 59, 0.08);
        display: inline-block;
    }
    .gallery-card img { border-radius: 12px; width: 100%; }
    .gallery-meta {
        font-size: 0.83rem;
        color: var(--text-soft);
        margin-top: 0.65rem;
        text-align: center;
    }

    @media (max-width: 1100px) { .masonry { column-count: 2; } }
    @media (max-width: 720px) { .masonry { column-count: 1; } }
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)

def get_uploaded_image(uploaded_file) -> tuple[Image.Image | None, bytes | None]:
    if uploaded_file is None:
        return None, None
    data = uploaded_file.getvalue()
    try:
        img = Image.open(io.BytesIO(data)).convert("RGB")
        return img, data
    except Exception:
        return None, None


def update_image_state(sketch_bytes: bytes | None) -> None:
    if sketch_bytes is None:
        st.session_state["sketch_hash"] = None
        st.session_state["preprocessed_image"] = None
        st.session_state["preprocess_applied"] = False
        st.session_state["output_image"] = None
        st.session_state["output_meta"] = None
        st.session_state["output_bytes"] = None
        return
    digest = hashlib.md5(sketch_bytes).hexdigest()
    if st.session_state.get("sketch_hash") != digest:
        st.session_state["sketch_hash"] = digest
        st.session_state["preprocessed_image"] = None
        st.session_state["preprocess_applied"] = False
        st.session_state["output_image"] = None
        st.session_state["output_meta"] = None
        st.session_state["output_bytes"] = None


def preprocess_sketch(img: Image.Image) -> Image.Image:
    gray = ImageOps.grayscale(img)
    contrast = ImageEnhance.Contrast(gray).enhance(1.6)
    sharp = ImageEnhance.Sharpness(contrast).enhance(1.1)
    return sharp.convert("RGB")


def pil_to_tensor(img: Image.Image) -> torch.Tensor:
    arr = np.array(img).astype(np.float32) / 255.0
    arr = (arr - 0.5) / 0.5
    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=2)
    return torch.from_numpy(arr).permute(2, 0, 1)


def tensor_to_pil(t: torch.Tensor) -> Image.Image:
    if t.ndim == 4:
        t = t[0]
    arr = t.detach().cpu().clamp(-1, 1)
    arr = (arr * 0.5 + 0.5).permute(1, 2, 0).numpy()
    arr = (arr * 255.0).astype(np.uint8)
    return Image.fromarray(arr)


def resize_for_model(img: Image.Image, size: int = MODEL_INPUT_SIZE) -> Image.Image:
    return img.resize((size, size), Image.BICUBIC)


def compute_psnr(img_a: Image.Image, img_b: Image.Image) -> float:
    a = np.array(img_a).astype(np.float32) / 255.0
    b = np.array(img_b).astype(np.float32) / 255.0
    mse = np.mean((a - b) ** 2)
    if mse == 0:
        return 99.0
    return float(20 * np.log10(1.0 / np.sqrt(mse)))


def compute_ssim(img_a: Image.Image, img_b: Image.Image) -> float:
    a = np.array(img_a).astype(np.float32) / 255.0
    b = np.array(img_b).astype(np.float32) / 255.0
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    ssim_total = 0.0
    for ch in range(3):
        x = a[:, :, ch]
        y = b[:, :, ch]
        mu_x = x.mean()
        mu_y = y.mean()
        sigma_x = x.var()
        sigma_y = y.var()
        sigma_xy = ((x - mu_x) * (y - mu_y)).mean()
        numerator = (2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)
        denominator = (mu_x ** 2 + mu_y ** 2 + c1) * (sigma_x + sigma_y + c2)
        ssim_total += numerator / denominator
    return float(ssim_total / 3.0)


def compute_color_richness(img: Image.Image) -> float:
    sample = img.resize((128, 128), Image.BILINEAR)
    arr = np.array(sample)
    unique = np.unique(arr.reshape(-1, 3), axis=0).shape[0]
    return float(min(unique / 256.0, 1.0))


def prepare_download(img: Image.Image, transparent: bool) -> bytes:
    if transparent:
        rgba = img.convert("RGBA")
        data = np.array(rgba)
        mask = (data[:, :, 0] > 245) & (data[:, :, 1] > 245) & (data[:, :, 2] > 245)
        data[:, :, 3] = np.where(mask, 0, 255)
        rgba = Image.fromarray(data)
        img = rgba
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def render_image_slider(img_left: Image.Image, img_right: Image.Image, height: int = 380) -> None:
    left_b64 = base64.b64encode(prepare_download(img_left, False)).decode("ascii")
    right_b64 = base64.b64encode(prepare_download(img_right, False)).decode("ascii")
    slider_id = f"slider-{uuid.uuid4().hex}"
    html = f"""
    <style>
    .compare-wrap {{
        position: relative;
        width: 100%;
        height: {height}px;
        overflow: hidden;
        border-radius: 12px;
        border: 1px solid #e8e4f0;
    }}
    .compare-wrap img {{
        width: 100%;
        height: 100%;
        object-fit: contain;
        display: block;
    }}
    .compare-overlay {{
        position: absolute;
        top: 0;
        left: 0;
        height: 100%;
        width: 50%;
        overflow: hidden;
    }}
    .compare-slider {{
        position: absolute;
        bottom: 12px;
        left: 12px;
        right: 12px;
        width: calc(100% - 24px);
    }}
    </style>
    <div class="compare-wrap">
        <img src="data:image/png;base64,{right_b64}" alt="right" />
        <div class="compare-overlay" id="{slider_id}">
            <img src="data:image/png;base64,{left_b64}" alt="left" />
        </div>
        <input class="compare-slider" type="range" min="0" max="100" value="50"
            oninput="document.getElementById('{slider_id}').style.width = this.value + '%';" />
    </div>
    """
    components.html(html, height=height + 20)


def build_gallery_zip(entries: list[dict]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for idx, entry in enumerate(entries, start=1):
            stamp = entry["time"].replace(":", "-")
            name = f"chromalines_{idx:03d}_{stamp}.png"
            zf.writestr(name, entry["image"])
    return buf.getvalue()

def apply_color_matrix(img: Image.Image, matrix: np.ndarray) -> Image.Image:
    arr = np.array(img).astype(np.float32) / 255.0
    flat = arr.reshape(-1, 3)
    transformed = np.clip(flat @ matrix.T, 0, 1)
    out = (transformed.reshape(arr.shape) * 255).astype(np.uint8)
    return Image.fromarray(out)


def rgb_to_hsv_np(arr: np.ndarray) -> np.ndarray:
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    maxc = np.maximum(np.maximum(r, g), b)
    minc = np.minimum(np.minimum(r, g), b)
    v = maxc
    delta = maxc - minc
    s = np.where(maxc == 0, 0, delta / (maxc + 1e-8))
    h = np.zeros_like(maxc)
    mask = delta != 0
    rc = ((maxc - r) / (delta + 1e-8))
    gc = ((maxc - g) / (delta + 1e-8))
    bc = ((maxc - b) / (delta + 1e-8))
    h = np.where((r == maxc) & mask, bc - gc, h)
    h = np.where((g == maxc) & mask, 2.0 + rc - bc, h)
    h = np.where((b == maxc) & mask, 4.0 + gc - rc, h)
    h = (h / 6.0) % 1.0
    return np.stack([h, s, v], axis=-1)


def hsv_to_rgb_np(arr: np.ndarray) -> np.ndarray:
    h, s, v = arr[..., 0], arr[..., 1], arr[..., 2]
    i = np.floor(h * 6.0).astype(np.int32)
    f = (h * 6.0) - i
    p = v * (1.0 - s)
    q = v * (1.0 - f * s)
    t = v * (1.0 - (1.0 - f) * s)
    i = i % 6
    rgb = np.zeros_like(arr)
    conditions = [
        (i == 0, np.stack([v, t, p], axis=-1)),
        (i == 1, np.stack([q, v, p], axis=-1)),
        (i == 2, np.stack([p, v, t], axis=-1)),
        (i == 3, np.stack([p, q, v], axis=-1)),
        (i == 4, np.stack([t, p, v], axis=-1)),
        (i == 5, np.stack([v, p, q], axis=-1)),
    ]
    for cond, val in conditions:
        rgb = np.where(cond[..., None], val, rgb)
    return rgb


def remap_for_deficiency(img: Image.Image, deficiency: str) -> Image.Image:
    arr = np.array(img).astype(np.float32) / 255.0
    hsv = rgb_to_hsv_np(arr)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    if deficiency == "deuteranopia":
        mask = (h > 0.25) & (h < 0.45)
        h = np.where(mask, (h + 0.2) % 1.0, h)
        s = np.where(mask, s * 0.85, s)
    elif deficiency == "protanopia":
        mask = (h < 0.05) | (h > 0.95)
        h = np.where(mask, 0.08, h)
        s = np.where(mask, s * 0.8, s)
    elif deficiency == "tritanopia":
        mask = (h > 0.55) & (h < 0.75)
        h = np.where(mask, 0.5, h)
        s = np.where(mask, s * 0.85, s)
    hsv = np.stack([h, s, v], axis=-1)
    rgb = np.clip(hsv_to_rgb_np(hsv), 0, 1)
    return Image.fromarray((rgb * 255).astype(np.uint8))


def simulate_deficiency(img: Image.Image, deficiency: str) -> Image.Image:
    matrices = {
        "deuteranopia": np.array(
            [
                [0.367, 0.861, -0.228],
                [0.28, 0.673, 0.047],
                [-0.012, 0.043, 0.969],
            ]
        ),
        "protanopia": np.array(
            [
                [0.152, 1.053, -0.205],
                [0.115, 0.786, 0.099],
                [-0.004, -0.048, 1.052],
            ]
        ),
        "tritanopia": np.array(
            [
                [1.255, -0.076, -0.179],
                [-0.078, 0.931, 0.148],
                [0.004, 0.691, 0.305],
            ]
        ),
    }
    matrix = matrices.get(deficiency, matrices["deuteranopia"])
    return apply_color_matrix(img, matrix)


class ResBlock(nn.Module):
    def __init__(self, ch: int, groups: int = 32) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1, bias=False),
            nn.GroupNorm(groups, ch),
            nn.ReLU(True),
            nn.Conv2d(ch, ch, 3, padding=1, bias=False),
            nn.GroupNorm(groups, ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class EncoderBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, use_norm: bool = True) -> None:
        super().__init__()
        layers = [nn.Conv2d(in_ch, out_ch, 4, 2, 1, bias=not use_norm)]
        if use_norm:
            layers.append(nn.InstanceNorm2d(out_ch))
        layers.append(nn.LeakyReLU(0.2, True))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DecoderBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout: bool = False) -> None:
        super().__init__()
        layers = [
            nn.ConvTranspose2d(in_ch, out_ch, 4, 2, 1, bias=False),
            nn.InstanceNorm2d(out_ch),
            nn.ReLU(True),
        ]
        if dropout:
            layers.append(nn.Dropout(0.5))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UNetGenerator(nn.Module):
    def __init__(self, in_ch: int = 6, out_ch: int = 3, fm: int = 64) -> None:
        super().__init__()
        self.e1 = EncoderBlock(in_ch, fm, use_norm=False)
        self.e2 = EncoderBlock(fm, fm * 2)
        self.e3 = EncoderBlock(fm * 2, fm * 4)
        self.e4 = EncoderBlock(fm * 4, fm * 8)
        self.e5 = EncoderBlock(fm * 8, fm * 8)
        self.e6 = EncoderBlock(fm * 8, fm * 8)
        self.e7 = EncoderBlock(fm * 8, fm * 8)
        self.e8 = nn.Sequential(
            nn.Conv2d(fm * 8, fm * 8, 4, 2, 1),
            nn.ReLU(True),
        )
        self.bottleneck = nn.Sequential(*[ResBlock(fm * 8, groups=32) for _ in range(4)])

        self.d1 = DecoderBlock(fm * 8, fm * 8, dropout=True)
        self.d2 = DecoderBlock(fm * 16, fm * 8, dropout=True)
        self.d3 = DecoderBlock(fm * 16, fm * 8, dropout=True)
        self.d4 = DecoderBlock(fm * 16, fm * 8)
        self.d5 = DecoderBlock(fm * 16, fm * 4)
        self.d6 = DecoderBlock(fm * 8, fm * 2)
        self.d7 = DecoderBlock(fm * 4, fm)
        self.d8 = nn.Sequential(
            nn.ConvTranspose2d(fm * 2, out_ch, 4, 2, 1),
            nn.Tanh(),
        )
        self._init()

    def _init(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.normal_(m.weight, 0.0, 0.02)
            elif isinstance(m, nn.InstanceNorm2d) and m.weight is not None:
                nn.init.normal_(m.weight, 1.0, 0.02)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.e1(x)
        e2 = self.e2(e1)
        e3 = self.e3(e2)
        e4 = self.e4(e3)
        e5 = self.e5(e4)
        e6 = self.e6(e5)
        e7 = self.e7(e6)
        bn = self.bottleneck(self.e8(e7))

        d = self.d1(bn)
        d = self.d2(torch.cat([d, e7], 1))
        d = self.d3(torch.cat([d, e6], 1))
        d = self.d4(torch.cat([d, e5], 1))
        d = self.d5(torch.cat([d, e4], 1))
        d = self.d6(torch.cat([d, e3], 1))
        d = self.d7(torch.cat([d, e2], 1))
        return self.d8(torch.cat([d, e1], 1))


@st.cache_resource
def load_model(weights_path: Path) -> tuple[UNetGenerator | None, dict]:
    if not weights_path.exists():
        return None, {"missing": ["weights"], "unexpected": []}
    model = UNetGenerator()
    try:
        state = torch.load(str(weights_path), map_location="cpu", weights_only=False)
    except TypeError:
        state = torch.load(str(weights_path), map_location="cpu")
        
    if isinstance(state, dict):
        if "state_dict" in state:
            state = state["state_dict"]
        elif "G" in state:
            state = state["G"]
            
    if isinstance(state, dict):
        cleaned = {k.replace("module.", ""): v for k, v in state.items()}
        info = model.load_state_dict(cleaned, strict=False)
        model.eval()
        return model, {"missing": info.missing_keys, "unexpected": info.unexpected_keys}
    return model, {"missing": ["state_dict"], "unexpected": []}

def run_inference(
    model: UNetGenerator,
    sketch: Image.Image,
) -> Image.Image:
    sketch_resized = resize_for_model(sketch)
    sketch_t = pil_to_tensor(sketch_resized)
    zeros = torch.zeros_like(sketch_t)
    input_nohint = torch.cat([sketch_t, zeros], dim=0).unsqueeze(0)

    with torch.no_grad():
        out = model(input_nohint)
    return tensor_to_pil(out)

def render_header() -> None:
    with st.container():
        st.markdown("<div class='sticky-marker'></div>", unsafe_allow_html=True)
        st.markdown("<div class='header-wrap' style='text-align: center; padding: 2rem 1rem;'>", unsafe_allow_html=True)
        st.markdown(f"<div class='brand' style='justify-content: center; font-size: 2.5rem;'>✨ {APP_NAME}</div>", unsafe_allow_html=True)
        st.markdown(f"<div class='caption-soft' style='font-size: 1.1rem; margin-top: 0.5rem;'>{TAGLINE}</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

def render_metrics(meta: dict | None) -> None:
    if not meta:
        return
    html = (
        "<div class='pill-row'>"
        f"<div class='pill'>SSIM {meta['ssim']:.3f}</div>"
        f"<div class='pill'>PSNR {meta['psnr']:.2f} dB</div>"
        f"<div class='pill'>Colour richness {meta['richness']:.2f}</div>"
        "</div>"
    )
    st.markdown(html, unsafe_allow_html=True)


def render_studio(model: UNetGenerator | None) -> None:
    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        st.markdown("<div class='panel-card'>", unsafe_allow_html=True)
        st.markdown("<div class='panel-title'>Upload and Enhance</div>", unsafe_allow_html=True)
        sketch_file = st.file_uploader(
            "Drop sketch",
            type=["png", "jpg", "jpeg"],
            key="sketch_file",
            label_visibility="collapsed",
        )
        sketch_img, sketch_bytes = get_uploaded_image(sketch_file)
        update_image_state(sketch_bytes)

        display_img = (
            st.session_state["preprocessed_image"]
            if st.session_state["preprocess_applied"] and st.session_state["preprocessed_image"]
            else sketch_img
        )

        if display_img is None:
            st.info("Upload a clean line-art sketch to start.")
        else:
            st.image(display_img, use_container_width=True)
            file_kb = len(sketch_bytes) / 1024 if sketch_bytes else 0
            st.caption(
                f"{sketch_img.width}x{sketch_img.height}px | {file_kb:.1f} KB"
            )
            if st.button("Enhance line-art", use_container_width=True):
                st.session_state["preprocessed_image"] = preprocess_sketch(sketch_img)
                st.session_state["preprocess_applied"] = True
                st.rerun()

            if st.session_state["preprocess_applied"] and st.toggle("Preview original vs enhanced"):
                render_image_slider(sketch_img, st.session_state["preprocessed_image"], 300)

            st.session_state["output_size"] = st.selectbox(
                "Output size",
                [256, 512, 1024],
                index=[256, 512, 1024].index(st.session_state.get("output_size", 512)),
            )
        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        st.markdown("<div class='panel-card'>", unsafe_allow_html=True)
        st.markdown("<div class='panel-title'>Generate Color</div>", unsafe_allow_html=True)
        if st.button("Colorize now", type="primary", use_container_width=True):
            sketch_img, _ = get_uploaded_image(st.session_state.get("sketch_file"))
            if sketch_img is None:
                st.warning("Upload a sketch first.")
            elif model is None:
                st.error("Model weights missing. Place `ep26.pth` next to `app.py`.")
            else:
                with st.spinner("Running model..."):
                    base = (
                        st.session_state["preprocessed_image"]
                        if st.session_state["preprocess_applied"]
                        else sketch_img
                    )
                    output = run_inference(model, base)
                    if st.session_state["output_size"] != MODEL_INPUT_SIZE:
                        output = output.resize(
                            (st.session_state["output_size"], st.session_state["output_size"]),
                            Image.BICUBIC,
                        )
                    ref_for_metrics = resize_for_model(base)
                    st.session_state["output_image"] = output
                    st.session_state["output_meta"] = {
                        "ssim": compute_ssim(ref_for_metrics, resize_for_model(output)),
                        "psnr": compute_psnr(ref_for_metrics, resize_for_model(output)),
                        "richness": compute_color_richness(output),
                    }
                    st.session_state["output_bytes"] = prepare_download(output, False)
        
        output_img = st.session_state.get("output_image")
        if output_img is not None:
            st.markdown("<div class='panel-title' style='margin-top: 1.5rem;'>Result</div>", unsafe_allow_html=True)
            st.image(output_img, use_container_width=True)

            left, right = st.columns(2)
            with left:
                transparent = st.checkbox("Transparent background")
                st.download_button(
                    "Download PNG",
                    data=prepare_download(output_img, transparent),
                    file_name="chromalines_output.png",
                    mime="image/png",
                    use_container_width=True,
                )
            with right:
                if st.button("Save to gallery", use_container_width=True):
                    st.session_state["gallery"].append(
                        {
                            "image": prepare_download(output_img, False),
                            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        }
                    )
                    st.success("Saved in gallery.")

            sketch_img, _ = get_uploaded_image(st.session_state.get("sketch_file"))
            if sketch_img is not None and st.toggle("Compare sketch vs result"):
                render_image_slider(sketch_img, output_img, 320)
            render_metrics(st.session_state.get("output_meta"))
        
        st.markdown("</div>", unsafe_allow_html=True)

def render_gallery() -> None:
    entries = st.session_state.get("gallery", [])
    if not entries:
        st.info("No images saved yet. Generate a colourisation and save it to the gallery.")
        return

    cards = "<div class='masonry'>"
    for entry in entries:
        b64 = base64.b64encode(entry["image"]).decode("ascii")
        cards += (
            "<div class='gallery-card'>"
            f"<img src='data:image/png;base64,{b64}'/>"
            f"<div class='gallery-meta'>{entry['time']}</div>"
            "</div>"
        )
    cards += "</div>"
    st.markdown(cards, unsafe_allow_html=True)

    zip_bytes = build_gallery_zip(st.session_state.get("gallery", []))
    st.download_button(
        "Export Gallery",
        data=zip_bytes,
        file_name="chromalines_gallery.zip",
        mime="application/zip",
    )

def render_accessibility(model: UNetGenerator | None) -> None:
    st.markdown(
        "<div class='caption-soft'>Color-vision-friendly remapping with simulation previews.</div>",
        unsafe_allow_html=True,
    )

    tab_tools, tab_compare = st.tabs(["Tools", "Compare"])

    with tab_tools:
        st.markdown("### Upload")
        st.file_uploader(
            "Upload your sketch or artwork",
            type=["png", "jpg", "jpeg"],
            key="accessibility_file",
        )
        access_img, _ = get_uploaded_image(st.session_state.get("accessibility_file"))

        st.markdown("### Safe palette presets")
        preset = st.radio(
            "Select a preset",
            [
                "Deuteranopia Safe",
                "Protanopia Safe",
                "Tritanopia Safe",
            ],
            horizontal=True,
            key="accessibility_preset",
        )

        preset_map = {
            "Deuteranopia Safe": "deuteranopia",
            "Protanopia Safe": "protanopia",
            "Tritanopia Safe": "tritanopia",
        }
        deficiency = preset_map[preset]

        badge_map = {
            "deuteranopia": ["Avoids green clashes", "Balanced reds"],
            "protanopia": ["Red-safe mapping", "Cooler contrast"],
            "tritanopia": ["Blue-safe mapping", "Warmer contrast"],
        }
        badges = "".join([f"<div class='pill'>{b}</div>" for b in badge_map[deficiency]])
        st.markdown(f"<div class='pill-row'>{badges}</div>", unsafe_allow_html=True)

        if access_img is not None:
            st.image(access_img, caption="Uploaded image", use_container_width=True)
            if st.toggle("Simulate deficiency view"):
                simulated = simulate_deficiency(access_img, deficiency)
                st.image(simulated, caption="Simulated view", use_container_width=True)

        if st.button("Colorize for accessibility", type="primary", use_container_width=True):
            if access_img is None:
                st.warning("Upload an image first.")
            elif model is None:
                st.error("Model weights missing. Place `ep26.pth` next to `app.py`.")
            else:
                with st.spinner("Generating..."):
                    output = run_inference(model, access_img)
                    remapped = remap_for_deficiency(output, deficiency)
                    st.session_state["access_output"] = output
                    st.session_state["access_output_remap"] = remapped

    with tab_compare:
        if st.session_state.get("access_output") is None:
            st.info("Generate an accessibility output from the Tools tab.")
            return
        left, right = st.columns(2)
        with left:
            st.image(st.session_state["access_output"], caption="Standard output", use_container_width=True)
        with right:
            st.image(
                st.session_state["access_output_remap"],
                caption="Accessibility remap",
                use_container_width=True,
            )

        if st.toggle("Compare both outputs"):
            render_image_slider(
                st.session_state["access_output"],
                st.session_state["access_output_remap"],
                340,
            )


def render_guide() -> None:
    st.markdown(
        "Production notes for deployment and usage.",
    )
    tab_usage, tab_deploy = st.tabs(["How to Use", "Deploy"])

    with tab_usage:
        with st.expander("Preparing sketches", expanded=True):
            st.write(
                "- Use clean, high-contrast line-art.\n"
                "- Keep the background plain (white/transparent preferred).\n"
                "- PNG gives the most stable results.\n"
                "- Use `Enhance line-art` for rough sketches before generating."
            )
        with st.expander("Model behavior"):
            st.write(
                "The app uses a Pix2Pix-style generator trained for sketch-to-color mapping. "
                "Inference uses sketch-only input (hint channels are set to zeros)."
            )

    with tab_deploy:
        st.code(
            "pip install -r requirements.txt\n"
            "streamlit run app.py",
            language="bash",
        )
        st.info(
            "For production: keep `ep26.pth` alongside `app.py`, run behind a process manager "
            "or container, and set Streamlit sharing/auth configuration as required by your host."
        )

st.set_page_config(page_title=APP_NAME, page_icon="🎨", layout="wide")
init_state()
apply_theme()
render_header()

model, load_info = load_model(MODEL_PATH)
if load_info.get("missing"):
    if load_info["missing"] != ["weights"]:
        st.warning("Model loaded with missing keys. Output quality may be affected.")

tab_studio, tab_gallery, tab_access, tab_guide = st.tabs(["Studio", "Gallery", "Accessibility", "Guide"])

with tab_studio:
    render_studio(model)
with tab_gallery:
    render_gallery()
with tab_access:
    render_accessibility(model)
with tab_guide:
    render_guide()
