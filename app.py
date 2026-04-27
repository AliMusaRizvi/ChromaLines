from __future__ import annotations

import base64
import hashlib
import io
import zipfile
from datetime import datetime
from pathlib import Path
import uuid

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageColor, ImageEnhance, ImageOps

import streamlit as st
import streamlit.components.v1 as components

APP_NAME = "ChromaLines"
TAGLINE = "Your lines. Our colour."
MODEL_PATH = Path(__file__).parent / "ep26.pth"
MODEL_INPUT_SIZE = 256

PALETTE = {
    "bg": "#fafaf8",
    "charcoal": "#1c1c1e",
    "sakura": "#f7c5d0",
    "ink": "#1a1a1a",
    "lavender": "#e8e4f0",
}

DEFAULT_HINT_COLORS = [
    "#f7c5d0",
    "#1a1a1a",
    "#e8e4f0",
    "#fafaf8",
    "#1c1c1e",
    "#d9c7e8",
]

CHROMA_PALETTE = [
    ("Soft off-white", PALETTE["bg"]),
    ("Deep charcoal", PALETTE["charcoal"]),
    ("Sakura pink", PALETTE["sakura"]),
    ("Ink black", PALETTE["ink"]),
    ("Pale lavender", PALETTE["lavender"]),
]

CHROMA_HINT_COLORS = [
    PALETTE["sakura"],
    PALETTE["ink"],
    PALETTE["lavender"],
    PALETTE["bg"],
    PALETTE["charcoal"],
    "#d9c7e8",
]

st.set_page_config(page_title=APP_NAME, page_icon=":art:", layout="wide")


def init_state() -> None:
    defaults = {
        "gallery": [],
        "history": [],
        "output_image": None,
        "output_bytes": None,
        "output_meta": None,
        "preprocess_applied": False,
        "preprocessed_image": None,
        "sketch_hash": None,
        "ref_hash": None,
        "hint_mode": True,
        "processing_mode": "Auto",
        "strength": 70,
        "output_size": 512,
        "page": "Studio",
        "access_output": None,
        "access_output_remap": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def svg_data(svg: str) -> str:
    return "data:image/svg+xml;utf8," + svg.replace("#", "%23").replace("\n", "")


def apply_theme() -> None:
    brush_svg = svg_data(
        "<svg xmlns='http://www.w3.org/2000/svg' width='16' height='16' viewBox='0 0 16 16' "
        "fill='none' stroke='#1c1c1e' stroke-width='1.4' stroke-linecap='round' "
        "stroke-linejoin='round'><path d='M2 12 L9 3 L14 8'/>"
        "<path d='M3 13 L7 13'/></svg>"
    )
    gallery_svg = svg_data(
        "<svg xmlns='http://www.w3.org/2000/svg' width='16' height='16' viewBox='0 0 16 16' "
        "fill='none' stroke='#1c1c1e' stroke-width='1.2'><rect x='2' y='3' width='12' "
        "height='10' rx='1.5'/><rect x='4' y='5' width='3.5' height='3.5'/>"
        "<rect x='8.5' y='7.5' width='3.5' height='3.5'/></svg>"
    )
    access_svg = svg_data(
        "<svg xmlns='http://www.w3.org/2000/svg' width='16' height='16' viewBox='0 0 16 16' "
        "fill='none' stroke='#1c1c1e' stroke-width='1.2' stroke-linecap='round'>"
        "<circle cx='8' cy='4' r='2.5'/><path d='M8 7.5 L8 14'/>"
        "<path d='M4 9 L12 9'/></svg>"
    )
    guide_svg = svg_data(
        "<svg xmlns='http://www.w3.org/2000/svg' width='16' height='16' viewBox='0 0 16 16' "
        "fill='none' stroke='#1c1c1e' stroke-width='1.2' stroke-linejoin='round'>"
        "<path d='M3 3 H11 A2 2 0 0 1 13 5 V13 H5 A2 2 0 0 0 3 15 Z'/>"
        "<path d='M5 3 V12'/></svg>"
    )

    css = f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&family=Noto+Serif+JP:wght@500;700&display=swap');

    :root {{
        --bg: {PALETTE['bg']};
        --charcoal: {PALETTE['charcoal']};
        --sakura: {PALETTE['sakura']};
        --ink: {PALETTE['ink']};
        --lavender: {PALETTE['lavender']};
    }}

    .stApp {{
        background: var(--bg);
        color: var(--charcoal);
        font-family: 'Inter', sans-serif;
    }}

    h1, h2, h3, h4, .chroma-wordmark {{
        font-family: 'Noto Serif JP', serif;
        color: var(--ink);
    }}

    div[data-testid='stHorizontalBlock']:first-of-type {{
        position: sticky;
        top: 0;
        z-index: 100;
        background: var(--bg);
        border-bottom: 1px solid var(--lavender);
        padding: 0.6rem 0.2rem 0.8rem;
        margin-bottom: 1rem;
    }}

    .chroma-wordmark {{
        display: flex;
        align-items: center;
        gap: 0.6rem;
        font-size: 1.7rem;
        font-weight: 700;
    }}

    .chroma-tagline {{
        color: var(--charcoal);
        opacity: 0.8;
        font-size: 0.95rem;
        margin-top: 0.2rem;
    }}

    section[data-testid='stSidebar'] {{
        background: #ffffff;
        border-right: 1px solid var(--lavender);
    }}

    section[data-testid='stSidebar'] h2, section[data-testid='stSidebar'] h3 {{
        color: var(--ink);
    }}

    div[data-testid='stFileUploaderDropzone'] {{
        border: 1px dashed var(--lavender);
        background: #ffffff;
        background-image: url('{brush_svg}');
        background-repeat: no-repeat;
        background-position: 12px 10px;
        background-size: 16px 16px;
    }}

    div[data-testid='stFileUploaderDropzone'] > div {{
        padding: 0.6rem;
    }}

    .panel-title {{
        font-size: 1.1rem;
        font-weight: 600;
        margin-bottom: 0.5rem;
        color: var(--ink);
    }}

    .muted {{
        color: #6b6b72;
        font-size: 0.9rem;
    }}

    .pill-row {{
        display: flex;
        gap: 0.5rem;
        flex-wrap: wrap;
        margin-top: 0.4rem;
    }}

    .pill {{
        background: var(--lavender);
        color: var(--ink);
        padding: 0.25rem 0.6rem;
        border-radius: 999px;
        font-size: 0.8rem;
    }}

    .palette-title {{
        font-size: 0.9rem;
        font-weight: 600;
        margin-top: 0.6rem;
        color: var(--ink);
    }}

    .palette-grid {{
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 0.6rem;
        margin-top: 0.5rem;
    }}

    .palette-item {{
        background: #ffffff;
        border: 1px solid var(--lavender);
        border-radius: 10px;
        padding: 0.4rem;
    }}

    .palette-swatch {{
        height: 42px;
        border-radius: 8px;
        border: 1px solid #e8e4f0;
    }}

    .palette-label {{
        font-size: 0.7rem;
        color: #6b6b72;
        margin-top: 0.3rem;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }}

    .palette-code {{
        font-size: 0.82rem;
        color: var(--ink);
    }}

    .callout {{
        background: #ffffff;
        border: 1px solid var(--lavender);
        border-left: 4px solid var(--sakura);
        padding: 0.8rem 1rem;
        border-radius: 10px;
        margin-bottom: 1rem;
    }}

    .masonry {{
        column-count: 3;
        column-gap: 1rem;
    }}

    .gallery-card {{
        background: #ffffff;
        border: 1px solid var(--lavender);
        border-radius: 12px;
        padding: 0.6rem;
        margin-bottom: 1rem;
        display: inline-block;
        width: 100%;
    }}

    .gallery-card img {{
        width: 100%;
        border-radius: 8px;
    }}

    .gallery-meta {{
        font-size: 0.8rem;
        color: #6b6b72;
        margin-top: 0.4rem;
    }}

    div.stButton > button[kind='primary'] {{
        background: var(--sakura);
        color: #2b2b2b;
        border: none;
        border-radius: 12px;
        padding: 0.8rem 1.2rem;
        font-size: 1.1rem;
        font-weight: 600;
    }}

    div.stButton > button[kind='primary']:hover {{
        background: #f2aebb;
        color: #1a1a1a;
    }}

    section[data-testid='stSidebar'] div[role='radiogroup'][aria-label='Navigation'] > label {{
        padding-left: 2rem;
        position: relative;
    }}

    section[data-testid='stSidebar'] div[role='radiogroup'][aria-label='Navigation'] > label::before {{
        content: '';
        position: absolute;
        left: 0.3rem;
        top: 0.3rem;
        width: 1rem;
        height: 1rem;
        background-size: contain;
        background-repeat: no-repeat;
    }}

    section[data-testid='stSidebar'] div[role='radiogroup'][aria-label='Navigation'] > label:nth-of-type(1)::before {{
        background-image: url('{brush_svg}');
    }}
    section[data-testid='stSidebar'] div[role='radiogroup'][aria-label='Navigation'] > label:nth-of-type(2)::before {{
        background-image: url('{gallery_svg}');
    }}
    section[data-testid='stSidebar'] div[role='radiogroup'][aria-label='Navigation'] > label:nth-of-type(3)::before {{
        background-image: url('{access_svg}');
    }}
    section[data-testid='stSidebar'] div[role='radiogroup'][aria-label='Navigation'] > label:nth-of-type(4)::before {{
        background-image: url('{guide_svg}');
    }}

    @media (max-width: 1100px) {{
        .masonry {{
            column-count: 2;
        }}
    }}

    @media (max-width: 720px) {{
        .masonry {{
            column-count: 1;
        }}
    }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)


def clear_workspace() -> None:
    keys = [
        "sketch_file",
        "reference_file",
        "preprocess_applied",
        "preprocessed_image",
        "output_image",
        "output_bytes",
        "output_meta",
        "sketch_hash",
        "ref_hash",
    ]
    for key in keys:
        st.session_state[key] = None
    st.session_state["preprocess_applied"] = False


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


def build_palette_hint(colors: list[str], size: int = MODEL_INPUT_SIZE) -> Image.Image:
    img = Image.new("RGB", (size, size))
    cols = 3
    rows = 2
    block_w = size // cols
    block_h = size // rows
    for idx, hex_color in enumerate(colors[:6]):
        rgb = ImageColor.getrgb(hex_color)
        x = (idx % cols) * block_w
        y = (idx // cols) * block_h
        block = Image.new("RGB", (block_w, block_h), rgb)
        img.paste(block, (x, y))
    return img


def palette_grid_html(title: str, items: list[tuple[str, str]]) -> str:
    cards = ""
    for label, color in items:
        cards += (
            "<div class='palette-item'>"
            f"<div class='palette-swatch' style='background:{color};'></div>"
            f"<div class='palette-label'>{label}</div>"
            f"<div class='palette-code'>{color.upper()}</div>"
            "</div>"
        )
    return f"<div class='palette-title'>{title}</div><div class='palette-grid'>{cards}</div>"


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
            name = f"chromalines_{idx:03d}_{entry['mode'].lower()}_{stamp}.png"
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
    state = torch.load(str(weights_path), map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if isinstance(state, dict):
        cleaned = {k.replace("module.", ""): v for k, v in state.items()}
        info = model.load_state_dict(cleaned, strict=False)
        model.eval()
        return model, {"missing": info.missing_keys, "unexpected": info.unexpected_keys}
    return model, {"missing": ["state_dict"], "unexpected": []}


def run_inference(
    model: UNetGenerator,
    sketch: Image.Image,
    hint: Image.Image | None,
    strength: float,
) -> Image.Image:
    sketch_resized = resize_for_model(sketch)
    sketch_t = pil_to_tensor(sketch_resized)
    hint_t = torch.zeros_like(sketch_t)
    if hint is not None:
        hint_resized = resize_for_model(hint)
        hint_t = pil_to_tensor(hint_resized)
    zeros = torch.zeros_like(sketch_t)
    input_nohint = torch.cat([sketch_t, zeros], dim=0).unsqueeze(0)
    input_hint = torch.cat([sketch_t, hint_t], dim=0).unsqueeze(0)

    with torch.no_grad():
        out_nohint = model(input_nohint)
        if hint is not None and strength > 0:
            out_hint = model(input_hint)
            out = out_nohint * (1 - strength) + out_hint * strength
        else:
            out = out_nohint
    return tensor_to_pil(out)


def render_header() -> None:
    brush_svg = (
        "<svg xmlns='http://www.w3.org/2000/svg' width='18' height='18' viewBox='0 0 16 16' "
        "fill='none' stroke='#1a1a1a' stroke-width='1.4' stroke-linecap='round' "
        "stroke-linejoin='round'><path d='M2 12 L9 3 L14 8'/><path d='M3 13 L7 13'/></svg>"
    )
    col_left, col_right = st.columns([0.7, 0.3])
    with col_left:
        st.markdown(
            f"<div class='chroma-wordmark'>{brush_svg}<span>{APP_NAME}</span></div>",
            unsafe_allow_html=True,
        )
        st.markdown(f"<div class='chroma-tagline'>{TAGLINE}</div>", unsafe_allow_html=True)
    with col_right:
        label = "Hint Mode: ON" if st.session_state["hint_mode"] else "Hint Mode: OFF"
        st.toggle(label, key="hint_mode")


def render_sidebar() -> dict:
    if not st.session_state["hint_mode"]:
        st.session_state["processing_mode"] = "Auto"

    st.sidebar.markdown("### Navigation")
    page = st.sidebar.radio(
        "Navigation",
        ["Studio", "Gallery", "Accessibility Mode", "Guide"],
        key="page",
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown("### Drop your sketch here")
    st.sidebar.file_uploader(
        "Drop your sketch here",
        type=["png", "jpg", "jpeg"],
        key="sketch_file",
        label_visibility="collapsed",
    )

    st.sidebar.markdown("### Processing mode")
    mode_label = st.sidebar.radio(
        "Processing mode",
        [
            "Auto (no hint, AI decides colours)",
            "Guided (upload a colour reference)",
        ],
        index=0 if st.session_state["processing_mode"] == "Auto" else 1,
        key="processing_mode_label",
        label_visibility="collapsed",
    )
    st.session_state["processing_mode"] = "Auto" if mode_label.startswith("Auto") else "Guided"

    st.sidebar.markdown("### Colourisation Strength")
    st.session_state["strength"] = st.sidebar.slider(
        "Colourisation Strength",
        0,
        100,
        st.session_state["strength"],
        label_visibility="collapsed",
    )

    st.sidebar.markdown("### Output size")
    st.session_state["output_size"] = st.sidebar.selectbox(
        "Output size",
        [256, 512, 1024],
        index=[256, 512, 1024].index(st.session_state["output_size"]),
        label_visibility="collapsed",
    )

    if st.sidebar.button("Clear Canvas"):
        clear_workspace()

    return {
        "page": page,
        "mode": st.session_state["processing_mode"],
        "strength": st.session_state["strength"],
        "output_size": st.session_state["output_size"],
    }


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


def render_studio(model: UNetGenerator | None, settings: dict) -> None:
    sketch_file = st.session_state.get("sketch_file")
    sketch_img, sketch_bytes = get_uploaded_image(sketch_file)
    update_image_state(sketch_bytes)

    if st.session_state["preprocess_applied"] and st.session_state["preprocessed_image"]:
        display_sketch = st.session_state["preprocessed_image"]
    else:
        display_sketch = sketch_img

    col1, col2, col3 = st.columns([1, 1, 1], gap="large")

    with col1:
        st.markdown("<div class='panel-title'>Upload</div>", unsafe_allow_html=True)
        if display_sketch is not None:
            st.image(display_sketch, use_column_width=True)
        else:
            st.info("Upload a line-art sketch to begin.")

        if sketch_bytes:
            size_kb = len(sketch_bytes) / 1024
            st.caption(f"Dimensions: {sketch_img.width} x {sketch_img.height}")
            st.caption(f"File size: {size_kb:.1f} KB")

        if sketch_img is not None:
            if st.button("Preprocess"):
                st.session_state["preprocessed_image"] = preprocess_sketch(sketch_img)
                st.session_state["preprocess_applied"] = True

            if st.session_state["preprocess_applied"] and st.session_state["preprocessed_image"]:
                if st.toggle("Before/after view"):
                    render_image_slider(sketch_img, st.session_state["preprocessed_image"], 320)

    with col2:
        st.markdown("<div class='panel-title'>Hint</div>", unsafe_allow_html=True)
        hint_img = None
        hint_visible = settings["mode"] == "Guided" and st.session_state["hint_mode"]
        if hint_visible:
            with st.expander("Hint panel", expanded=True):
                tab_palette, tab_reference = st.tabs(["Colour Palette", "Reference Image"])
                with tab_palette:
                    left, right = st.columns([0.65, 0.35])
                    with left:
                        st.caption("Pick six colors to guide the model output.")
                    with right:
                        if st.button("Apply ChromaLines palette"):
                            for idx, color in enumerate(CHROMA_HINT_COLORS):
                                st.session_state[f"palette_{idx}"] = color

                    colors = []
                    row1 = st.columns(3)
                    row2 = st.columns(3)
                    for idx, col in enumerate(row1 + row2):
                        default = DEFAULT_HINT_COLORS[idx]
                        value = st.session_state.get(f"palette_{idx}", default)
                        colors.append(
                            col.color_picker(
                                f"Color {idx + 1}",
                                value,
                                key=f"palette_{idx}",
                            )
                        )
                    hint_img = build_palette_hint(colors)
                    st.image(hint_img, caption="Palette hint", use_column_width=True)
                    preview_items = [(f"Color {i + 1}", c) for i, c in enumerate(colors)]
                    st.markdown(palette_grid_html("Palette preview", preview_items), unsafe_allow_html=True)
                    st.markdown(palette_grid_html("ChromaLines palette", CHROMA_PALETTE), unsafe_allow_html=True)
                with tab_reference:
                    st.file_uploader(
                        "Upload a reference image",
                        type=["png", "jpg", "jpeg"],
                        key="reference_file",
                    )
                    ref_img, ref_bytes = get_uploaded_image(st.session_state.get("reference_file"))
                    if ref_img is not None:
                        hint_img = ref_img
                        st.image(ref_img, caption="Reference hint", use_column_width=True)
        else:
            st.markdown(
                "<div class='muted'>Hint panel is hidden. Enable Hint Mode and select Guided.</div>",
                unsafe_allow_html=True,
            )

    with col3:
        st.markdown("<div class='panel-title'>Output</div>", unsafe_allow_html=True)
        output_img = st.session_state.get("output_image")
        if output_img is not None:
            st.image(output_img, use_column_width=True)

            transparent = st.checkbox("Transparent background")
            download_bytes = prepare_download(output_img, transparent)
            st.download_button(
                "Download PNG",
                data=download_bytes,
                file_name="chromalines_output.png",
                mime="image/png",
            )

            if st.button("Save to Gallery"):
                stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                entry = {
                    "image": prepare_download(output_img, False),
                    "mode": settings["mode"],
                    "time": stamp,
                }
                st.session_state["gallery"].append(entry)

            if st.toggle("Compare with original") and sketch_img is not None:
                render_image_slider(sketch_img, output_img, 320)

            render_metrics(st.session_state.get("output_meta"))
        else:
            st.info("Run the model to see a colourised result.")

    if st.button("Colourise", type="primary", use_container_width=True):
        if sketch_img is None:
            st.warning("Upload a sketch first.")
        elif model is None:
            st.error("Model weights not found. Place ep26.pth next to app.py.")
        else:
            with st.spinner("Mixing pigments..."):
                base = st.session_state["preprocessed_image"] if st.session_state["preprocess_applied"] else sketch_img
                use_hint = settings["mode"] == "Guided" and st.session_state["hint_mode"]
                strength = float(settings["strength"]) / 100.0
                output = run_inference(model, base, hint_img if use_hint else None, strength)
                if settings["output_size"] != MODEL_INPUT_SIZE:
                    output = output.resize((settings["output_size"], settings["output_size"]), Image.BICUBIC)

                ref_for_metrics = resize_for_model(base)
                metrics = {
                    "ssim": compute_ssim(ref_for_metrics, resize_for_model(output)),
                    "psnr": compute_psnr(ref_for_metrics, resize_for_model(output)),
                    "richness": compute_color_richness(output),
                }

                st.session_state["output_image"] = output
                st.session_state["output_meta"] = metrics
                st.session_state["output_bytes"] = prepare_download(output, False)
                st.session_state["history"].append(
                    {
                        "mode": settings["mode"],
                        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "strength": settings["strength"],
                        "size": settings["output_size"],
                    }
                )


def render_gallery() -> None:
    st.markdown("## Gallery")
    entries = st.session_state.get("gallery", [])
    if not entries:
        st.info("No images saved yet. Generate a colourisation and save it to the gallery.")
        return

    filter_mode = st.radio("Filter", ["All", "Auto", "Guided"], horizontal=True)
    if filter_mode != "All":
        entries = [e for e in entries if e["mode"] == filter_mode]

    cards = "<div class='masonry'>"
    for entry in entries:
        b64 = base64.b64encode(entry["image"]).decode("ascii")
        cards += (
            "<div class='gallery-card'>"
            f"<img src='data:image/png;base64,{b64}'/>"
            f"<div class='gallery-meta'>{entry['mode']} | {entry['time']}</div>"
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
        "<div class='callout'>This tool was designed to make anime art creation accessible "
        "to every artist, regardless of how you see colour.</div>",
        unsafe_allow_html=True,
    )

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
        "deuteranopia": ["Avoids green", "Balanced reds"],
        "protanopia": ["Avoids red", "Cooler mids"],
        "tritanopia": ["Avoids blue", "Warmer mids"],
    }
    badges = "".join([f"<div class='pill'>{b}</div>" for b in badge_map[deficiency]])
    st.markdown(f"<div class='pill-row'>{badges}</div>", unsafe_allow_html=True)

    if access_img is not None:
        st.image(access_img, caption="Original upload", use_column_width=True)

    simulate = st.toggle("Simulate vision", key="simulate_vision")
    if simulate and access_img is not None:
        simulated = simulate_deficiency(access_img, deficiency)
        st.image(simulated, caption="Simulated view", use_column_width=True)

    if st.button("Colourise for Accessibility", type="primary", use_container_width=True):
        if access_img is None:
            st.warning("Upload an image first.")
        elif model is None:
            st.error("Model weights not found. Place ep26.pth next to app.py.")
        else:
            with st.spinner("Mixing pigments..."):
                output = run_inference(model, access_img, None, 0.0)
                remapped = remap_for_deficiency(output, deficiency)
                st.session_state["access_output"] = output
                st.session_state["access_output_remap"] = remapped

    if st.session_state.get("access_output") is not None:
        left, right = st.columns(2)
        with left:
            st.image(st.session_state["access_output"], caption="Standard output", use_column_width=True)
        with right:
            st.image(
                st.session_state["access_output_remap"],
                caption="Accessibility remap",
                use_column_width=True,
            )

        if st.toggle("Compare outputs"):
            render_image_slider(
                st.session_state["access_output"],
                st.session_state["access_output_remap"],
                340,
            )


def render_guide() -> None:
    st.markdown("## Guide")

    with st.expander("Preparing your sketch", expanded=True):
        st.write(
            "- Use clean, confident line weight and avoid noisy backgrounds.\n"
            "- Push contrast so the line-art reads clearly on a light canvas.\n"
            "- PNG works best. JPG is acceptable if the lines are crisp.\n"
            "- The model responds best to tidy lines over rough pencil textures."
        )

    with st.expander("Using colour hints effectively"):
        st.write(
            "Hint dropout taught the model to handle missing hints. When you provide a palette or reference, "
            "it nudges the model toward your intended color story without overriding structure."
        )
        diagram = (
            "<div style='display:flex;gap:12px;align-items:center;'>"
            "<div style='padding:8px 12px;border:1px solid #e8e4f0;border-radius:8px;'>Sketch</div>"
            "<div style='font-size:18px;'>+</div>"
            "<div style='padding:8px 12px;border:1px solid #e8e4f0;border-radius:8px;'>Hint (optional)</div>"
            "<div style='font-size:18px;'>-></div>"
            "<div style='padding:8px 12px;border:1px solid #e8e4f0;border-radius:8px;'>Pix2Pix</div>"
            "<div style='font-size:18px;'>=</div>"
            "<div style='padding:8px 12px;border:1px solid #f7c5d0;border-radius:8px;'>Colourised art</div>"
            "</div>"
        )
        st.markdown(diagram, unsafe_allow_html=True)

    with st.expander("Common results and how to improve them"):
        st.write(
            "- If output is flat, increase Colourisation Strength or provide a richer palette.\n"
            "- If colors drift, use a closer reference image.\n"
            "- If line detail vanishes, skip preprocess and keep the sketch darker.\n"
            "- For softer gradients, use a reference image with the tone you want."
        )
        st.markdown(
            "<div class='muted'>Add your own good vs bad examples here if you want to showcase results.</div>",
            unsafe_allow_html=True,
        )


init_state()
apply_theme()
render_header()
settings = render_sidebar()

model, load_info = load_model(MODEL_PATH)
if load_info.get("missing"):
    if load_info["missing"] != ["weights"]:
        st.warning("Model loaded with missing keys. Output quality may be affected.")

page = settings["page"]
if page == "Studio":
    render_studio(model, settings)
elif page == "Gallery":
    render_gallery()
elif page == "Accessibility Mode":
    render_accessibility(model)
else:
    render_guide()
