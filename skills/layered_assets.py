from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from PIL import Image

try:
    import cv2
except ImportError:
    cv2 = None

LOGGER = logging.getLogger(__name__)
_REMBG_SESSION = None


class LayeredAssetError(RuntimeError):
    pass


def trim_transparent(image: Image.Image, *, threshold: int = 8, padding: int = 4) -> Image.Image:
    rgba = image.convert("RGBA")
    alpha = np.asarray(rgba.getchannel("A"))
    ys, xs = np.where(alpha > threshold)
    if len(xs) == 0 or len(ys) == 0:
        raise LayeredAssetError("El recorte transparente quedó vacío")
    x0 = max(0, int(xs.min()) - padding)
    y0 = max(0, int(ys.min()) - padding)
    x1 = min(rgba.width, int(xs.max()) + padding + 1)
    y1 = min(rgba.height, int(ys.max()) + padding + 1)
    return rgba.crop((x0, y0, x1, y1))


def has_transparency(path: str | Path) -> bool:
    try:
        with Image.open(path) as image:
            if image.mode not in {"RGBA", "LA"}:
                return False
            alpha = np.asarray(image.convert("RGBA").getchannel("A"))
            return bool(alpha.min() < 250 and alpha.max() > 5)
    except (OSError, ValueError):
        return False


def _white_background_cutout(image: Image.Image) -> Image.Image:
    rgba = image.convert("RGBA")
    arr = np.asarray(rgba).copy()
    rgb = arr[:, :, :3].astype(np.int16)
    near_white = (rgb.min(axis=2) >= 232) & ((rgb.max(axis=2) - rgb.min(axis=2)) <= 28)
    if cv2 is not None:
        mask = near_white.astype(np.uint8)
        count, labels = cv2.connectedComponents(mask, connectivity=8)
        border_labels = np.unique(np.concatenate([
            labels[0, :],
            labels[-1, :],
            labels[:, 0],
            labels[:, -1],
        ]))
        background = np.isin(labels, [int(label) for label in border_labels if label != 0]) & near_white
        alpha = np.where(background, 0, 255).astype(np.uint8)
        alpha = cv2.GaussianBlur(alpha, (3, 3), 0)
        alpha = np.where(alpha < 24, 0, np.where(alpha > 232, 255, alpha)).astype(np.uint8)
    else:
        alpha = np.where(near_white, 0, 255).astype(np.uint8)
    arr[:, :, 3] = alpha
    return Image.fromarray(arr, mode="RGBA")


def _rembg_cutout(image: Image.Image) -> Image.Image:
    global _REMBG_SESSION
    from rembg import new_session, remove

    if _REMBG_SESSION is None:
        _REMBG_SESSION = new_session("u2net")
    result = remove(image.convert("RGB"), session=_REMBG_SESSION)
    if isinstance(result, Image.Image):
        return result.convert("RGBA")
    return Image.open(__import__("io").BytesIO(result)).convert("RGBA")


def remove_background(input_path: str | Path, output_path: str | Path, *, overwrite: bool = False) -> Path:
    input_path = Path(input_path)
    output_path = Path(output_path)
    if output_path.exists() and has_transparency(output_path) and not overwrite:
        return output_path
    if not input_path.exists():
        raise LayeredAssetError(f"No existe la imagen a recortar: {input_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(input_path) as source:
        image = source.convert("RGB")
    try:
        cutout = _rembg_cutout(image)
        method = "rembg"
    except Exception as exc:
        LOGGER.warning("rembg no disponible o falló; usando recorte de fondo blanco aproximado: %s", exc)
        cutout = _white_background_cutout(image)
        method = "white_fallback"
    cutout = trim_transparent(cutout)
    cutout.save(output_path, format="PNG")
    if not has_transparency(output_path):
        raise LayeredAssetError(f"El recorte no contiene transparencia útil ({method}): {output_path}")
    return output_path
