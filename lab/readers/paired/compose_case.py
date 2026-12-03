"""Build a single compact evidence figure from the frozen illustrative pair."""

from hashlib import file_digest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

COLUMNS = ("Original", "Retouche", "Masque annoté", "Localisation · original",
           "Localisation · retouche", "Confiance · retouche")
MAPS = ("original_localization", "edited_localization", "edited_confidence")
PALETTE = np.array([[19, 38, 65], [14, 100, 136], [61, 161, 140], [236, 210, 91], [255, 249, 214]])


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def source_path(meta, project, study):
    path = Path(meta["path"])
    if not path.is_absolute():
        location = [root / path for root in (project, study) if (root / path).is_file()]
        if len({item.resolve() for item in location}) != 1:
            raise ValueError(f"Chemin illustratif ambigu ou absent : {path}")
        path = location[0]
    resolved = path.resolve(strict=True)
    if not resolved.is_relative_to(project.resolve()) or not resolved.is_file():
        raise ValueError("Une source de l’aperçu ne se trouve pas dans l’étude locale.")
    if sha(resolved) != meta["sha256"]:
        raise ValueError(f"Empreinte modifiée : {path.name}")
    return resolved


def font(size, *, bold=False):
    try:
        return ImageFont.truetype("Arial Bold.ttf" if bold else "Arial.ttf", size)
    except OSError:
        return ImageFont.load_default(size)


def canonical_map(array):
    values = np.asarray(array).squeeze()
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("La carte illustrative doit contenir un tableau 2D fini.")
    return values


def rgb_for_probability(values):
    if np.min(values) < 0 or np.max(values) > 1:
        raise ValueError("La carte n’est pas bornée par [0, 1].")
    anchors = np.linspace(0, 1, len(PALETTE))
    rgb = np.stack([np.interp(values, anchors, channel) for channel in PALETTE.T], axis=-1)
    return Image.fromarray(np.rint(rgb).astype(np.uint8))


def fit_to(image, width, height, resampling):
    width_origin, height_origin = image.size
    scale = min(width / width_origin, height / height_origin)
    bounds = (max(1, round(width_origin * scale)), max(1, round(height_origin * scale)))
    return image.resize(bounds, resample=resampling)


def compose(record, npz_path, output, *, project, study):
    original = source_path(record["original"], project, study)
    edited = source_path(record["edited"], project, study)
    with Image.open(original) as clean, Image.open(edited) as altered, np.load(npz_path, allow_pickle=False) as payload:
        if clean.size != altered.size:
            raise ValueError("Le cas illustratif doit conserver un repère image commun.")
        mask = canonical_map(payload["mask"])
        images = [clean.convert("RGB"), altered.convert("RGB")]
        mask_values = set(np.unique(mask))
        if (mask.shape != (clean.height, clean.width) or not (mask_values <= {0, 1} or mask_values <= {0, 255})
                or int(np.count_nonzero(mask)) != record["mask"]["positive_pixels"]):
            raise ValueError("Le masque binaire de preuve ne correspond pas à l’image illustrative.")
        images.append(Image.fromarray((mask > 0).astype(np.uint8) * 255).convert("RGB"))
        original_shape = (clean.height, clean.width)
        for name in MAPS:
            numeric = canonical_map(payload[name])
            if numeric.shape != original_shape:
                raise ValueError(f"Repère spatial inattendu pour {name} : {numeric.shape} contre {original_shape}")
            images.append(rgb_for_probability(numeric))

    width, panel_height, gutter, inset = 426, 255, 13, 13
    output_width = 3 * width + 2 * gutter + 2 * inset
    output_height = 2 * panel_height + gutter + 2 * inset + 53
    canvas = Image.new("RGB", (output_width, output_height), "#eef1e9")
    drawer = ImageDraw.Draw(canvas)
    for i, (title, image) in enumerate(zip(COLUMNS, images, strict=True)):
        left = inset + (i % 3) * (width + gutter)
        top = inset + (i // 3) * (panel_height + gutter)
        drawer.rounded_rectangle((left, top, left + width, top + panel_height), radius=8, fill="#fffefa")
        drawer.text((left + 13, top + 7), title, fill="#193231", font=font(23, bold=True))
        method = Image.Resampling.NEAREST if i == 2 else Image.Resampling.BILINEAR
        readable = fit_to(image, width - 24, panel_height - 50, method)
        x = left + (width - readable.width) // 2
        y = top + 39 + (panel_height - 50 - readable.height) // 2
        canvas.paste(readable, (x, y))

    legends_y = output_height - 45
    bar_left = 430
    bar = rgb_for_probability(np.tile(np.linspace(0, 1, 340), (15, 1)))
    drawer.text((inset + 5, legends_y - 3), "Valeurs des cartes · échelle commune", fill="#193231", font=font(18))
    canvas.paste(bar, (bar_left, legends_y))
    drawer.text((bar_left - 2, legends_y + 17), "0", fill="#193231", font=font(16))
    drawer.text((bar_left + 165, legends_y + 17), "0,5", fill="#193231", font=font(16))
    drawer.text((bar_left + 333, legends_y + 17), "1", fill="#193231", font=font(16))
    drawer.text((bar_left + 370, legends_y - 1), "Masque · blanc = région annotée", fill="#193231", font=font(18))
    canvas.save(output, format="PNG", optimize=True)
    return {"path": output.name, "sha256": sha(output), "source_maps_sha256": sha(npz_path),
            "source_shape": list(original_shape), "preview_shape": [output_height, output_width],
            "comparison_scale": [0, 1], "selection": "first development pair"}
