from collections.abc import Mapping
from pathlib import Path

import cv2
import numpy as np

from .corner_detection import find_frame_corner
from .line_detection import filter_lines
from .preprocessing import preprocess_image

OUTPUT_DIR = Path("../out")
"""Dossier où sont enregistrés les résultats (même convention que les autres modules)."""

Region = tuple[int, int, int, int]
"""Région sous la forme (x, y, largeur, hauteur), en pixels, relative au coin du cadre."""


class FrameNotFoundError(Exception):
    """Levée quand le coin du cadre n'a pas pu être détecté sur une page."""


def _crop_region(img: np.ndarray, name: str, corner: tuple[int, int], region: Region) -> np.ndarray:
    """
    Découpe une région de l'image, définie relativement au coin du cadre.

    :param img: Image complète (tableau numpy 2D).
    :param name: Nom de la région, utilisé uniquement dans le message d'erreur.
    :param corner: Position (x, y) du coin du cadre dans l'image.
    :param region: Région (x, y, largeur, hauteur), relative au coin du cadre.
    :return: Copie du morceau d'image correspondant à la région.
    :raises ValueError: Si la région dépasse de l'image (une découpe silencieusement tronquée
                        fausserait la transcription).
    """
    cx, cy = corner
    x, y, width, height = region
    x0, y0 = cx + x, cy + y
    x1, y1 = x0 + width, y0 + height
    img_height, img_width = img.shape[:2]
    if x0 < 0 or y0 < 0 or x1 > img_width or y1 > img_height:
        raise ValueError(
            f"La région '{name}' dépasse de l'image : x {x0}-{x1} (largeur {img_width}), "
            f"y {y0}-{y1} (hauteur {img_height}), coin du cadre en {corner}"
        )
    return img[y0:y1, x0:x1].copy()


def _region_output_path(output_path: Path, region_name: str) -> Path:
    """
    Construit le chemin de sortie d'une région : celui de l'image, avec le nom de la région
    ajouté à la fin du nom de fichier (avant l'extension).

    :param output_path: Chemin de sortie de l'image complète (ex. "page.png").
    :param region_name: Nom de la région (ex. "details").
    :return: Chemin de la région (ex. "page_details.png").
    """
    return output_path.with_name(f"{output_path.stem}_{region_name}{output_path.suffix}")


def _save(img: np.ndarray, path: Path) -> None:
    """
    Enregistre une image dans OUTPUT_DIR, en créant les dossiers manquants.

    :param img: Image à enregistrer.
    :param path: Chemin relatif à OUTPUT_DIR.
    :raises OSError: Si l'image n'a pas pu être écrite (extension inconnue, disque plein, etc.).
    """
    full_path = OUTPUT_DIR / path
    full_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(full_path), img):
        raise OSError(f"Impossible d'enregistrer l'image : {full_path}")


def process_page(
        input_path: str | Path,
        regions: Mapping[str, Region],
        output_path: str | Path | None = None,
        line_thickness: int = 14,
        line_tolerance: int = 3,
        corner_search_size: int = 600,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """
    Traite une page de registre : prétraitement, détection du coin du cadre, puis découpe
    des régions d'intérêt positionnées relativement à ce coin.

    :param input_path: Chemin de l'image de la page à traiter.
    :param regions: Régions à découper, sous la forme {nom: (x, y, largeur, hauteur)}.
                    Les coordonnées sont relatives au coin supérieur gauche du cadre.
    :param output_path: Si fourni, enregistre l'image prétraitée à ce chemin (dans OUTPUT_DIR)
                        ainsi que chaque région, avec le nom de la région ajouté à la fin du nom
                        de fichier (ex. "page.png" -> "page_details.png").
    :param line_thickness: Épaisseur visée (pixels) des lignes du cadre, voir filter_lines.
    :param line_tolerance: Tolérance (pixels) sur l'épaisseur des lignes du cadre, voir filter_lines.
    :param corner_search_size: Taille (pixels) de la zone carrée, en haut à gauche de l'image,
                               dans laquelle le coin du cadre est recherché.
    :return: Un tuple (image prétraitée complète, {nom de la région: image de la région}).
    :raises FrameNotFoundError: Si le coin du cadre n'est pas détecté dans la zone de recherche.
    :raises ValueError: Si une région dépasse de l'image. Rien n'est enregistré dans ce cas.
    :raises FileNotFoundError: Si input_path ne peut pas être lu comme une image.
    """
    img = preprocess_image(input_path)

    search_area = img[0:corner_search_size, 0:corner_search_size]
    img_lines = filter_lines(search_area, line_thickness, line_tolerance)
    corner = find_frame_corner(img_lines)
    if corner is None:
        raise FrameNotFoundError(
            f"Coin du cadre introuvable dans les {corner_search_size} premiers pixels de {input_path}"
        )

    cropped = {name: _crop_region(img, name, corner, region) for name, region in regions.items()}

    if output_path is not None:
        output_path = Path(output_path)
        _save(img, output_path)
        for name, region_img in cropped.items():
            _save(region_img, _region_output_path(output_path, name))

    return img, cropped