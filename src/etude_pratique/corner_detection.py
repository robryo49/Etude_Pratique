from pathlib import Path

import cv2
import numpy as np


def _to_gray(image: np.ndarray | str | Path) -> np.ndarray:
    """
    Convertit l'entrée en image en niveaux de gris.

    :param image: Chemin vers une image, ou tableau numpy (niveaux de gris, BGR ou BGRA).
    :return: Tableau numpy 2D (niveaux de gris).
    :raises FileNotFoundError: Si le chemin fourni ne peut pas être lu comme une image.
    """
    if isinstance(image, (str, Path)):
        gray = cv2.imread(str(image), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise FileNotFoundError(f"Impossible de lire l'image : {image}")
        return gray
    if image.ndim == 2:
        return image
    code = cv2.COLOR_BGRA2GRAY if image.shape[2] == 4 else cv2.COLOR_BGR2GRAY
    return cv2.cvtColor(image, code)


def _first_strong(profile: np.ndarray, ratio: float) -> int:
    """
    Premier indice dont la valeur atteint ratio * max du profil.

    :param profile: Profil 1D (par exemple le nombre de pixels noirs par colonne ou par ligne).
    :param ratio: Fraction du maximum du profil à atteindre (entre 0 et 1).
    :return: Indice du premier élément du profil supérieur ou égal à ratio * max(profile).
    """
    return int(np.argmax(profile >= ratio * profile.max()))


def find_frame_corner(
        image: np.ndarray | str | Path,
        min_length: int = 41,
        profile_ratio: float = 0.5,
        corner: str = "edges",
        debug_path: str | Path | None = None,
) -> tuple[int, int] | None:
    """
    Trouve le coin supérieur gauche du cadre d'une page, à partir d'une image où le cadre
    a été isolé (lignes noires sur fond blanc, voir filter_lines).

    :param image: chemin ou tableau numpy, noir (lignes) sur blanc.
    :param min_length: Longueur minimale (pixels) pour séparer les bras horizontaux et verticaux.
                       Doit être supérieure à l'épaisseur des lignes et inférieure à leur longueur.
    :param profile_ratio: Une ligne compte comme "ligne du cadre" si elle contient au moins cette
                          fraction du maximum (0.5 = au moins la moitié de la ligne la plus longue).
    :param corner: Façon de sélectionner le coin :
                   "edges" (défaut) : x = bord gauche de la barre verticale, y = bord haut de la barre
                   horizontale, soit l'intersection géométrique des deux bords.
                   "bbox" : coin supérieur gauche de la boîte englobant tout le cadre.
                   Diffère de "edges" quand une barre dépasse un peu de l'autre.
    :param debug_path: Si fourni, enregistre l'image avec le coin marqué en rouge.
    :return: (x, y) du coin extérieur supérieur gauche du cadre, ou None si rien n'est trouvé.
    :raises ValueError: Si corner ne vaut ni "edges" ni "bbox".
    :raises FileNotFoundError: Si image est un chemin qui ne peut pas être lu.
    """
    if corner not in ("edges", "bbox"):
        raise ValueError("corner doit valoir 'edges' ou 'bbox'")

    gray = _to_gray(image)
    ink = (gray < 128).astype(np.uint8) * 255

    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    if n <= 1:
        return None
    label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    frame = np.where(labels == label, 255, 0).astype(np.uint8)

    if corner == "bbox":
        x, y = int(stats[label, cv2.CC_STAT_LEFT]), int(stats[label, cv2.CC_STAT_TOP])
    else:
        h_arm = cv2.morphologyEx(frame, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (min_length, 1)))
        v_arm = cv2.morphologyEx(frame, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, min_length)))
        if not h_arm.any() or not v_arm.any():
            return None
        x = _first_strong((v_arm > 0).sum(axis=0), profile_ratio)
        y = _first_strong((h_arm > 0).sum(axis=1), profile_ratio)

    if debug_path is not None:
        vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        size = max(30, min(gray.shape) // 20)
        cv2.drawMarker(vis, (x, y), (0, 0, 255), cv2.MARKER_CROSS, size, 2)
        cv2.circle(vis, (x, y), size // 4, (0, 0, 255), 2)
        cv2.imwrite("../out/" + str(debug_path), vis)

    return x, y
