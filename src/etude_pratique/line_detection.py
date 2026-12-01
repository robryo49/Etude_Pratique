"""
Filtre d'image : ne garde que les lignes droites (horizontales / verticales) d'une
épaisseur donnée, les redessine en blocs noirs pleins et efface tout le reste.

L'image fournie doit déjà être prétraitée : noir et blanc pur, encre noire sur fond blanc.
Sortie : même taille, lignes retenues en noir (0) sur fond blanc (255).

Principe, pour chaque orientation :
1. Ouverture par un rectangle  longueur x (épaisseur - tolérance)
   -> garde les traits droits assez longs et au moins assez épais.
2. Ouverture par un rectangle  longueur x (épaisseur + tolérance + 1)
   -> repère les masses trop épaisses, qu'on retire du résultat.
3. Nouvelle ouverture pour éliminer les franges laissées par le retrait.
4. Chaque ligne restante est redessinée comme un bloc plein.

Dépendances : pip install opencv-python numpy
"""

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


def _kernel(width: int, height: int) -> np.ndarray:
    """
    Crée un élément structurant rectangulaire.

    :param width: Largeur du rectangle, en pixels.
    :param height: Hauteur du rectangle, en pixels.
    :return: Noyau rectangulaire (tableau numpy rempli de 1) de taille height x width.
    """
    return cv2.getStructuringElement(cv2.MORPH_RECT, (width, height))


def _open(img: np.ndarray, width: int, height: int) -> np.ndarray:
    """
    Ouverture sans décalage. Avec un noyau de taille paire, l'ancrage par défaut décale
    le résultat d'un pixel : on ancre la dilatation à l'opposé de l'érosion.

    :param img: Image binaire (encre = 255, fond = 0).
    :param width: Largeur du noyau rectangulaire, en pixels.
    :param height: Hauteur du noyau rectangulaire, en pixels.
    :return: Image binaire de même taille, ne contenant que les structures où le rectangle tient entièrement.
    """
    ax, ay = width // 2, height // 2
    eroded = cv2.erode(img, _kernel(width, height), anchor=(ax, ay))
    return cv2.dilate(eroded, _kernel(width, height), anchor=(width - 1 - ax, height - 1 - ay))


def _close(img: np.ndarray, width: int, height: int) -> np.ndarray:
    """
    Fermeture sans décalage (même principe que _open).

    :param img: Image binaire (encre = 255, fond = 0).
    :param width: Largeur du noyau rectangulaire, en pixels.
    :param height: Hauteur du noyau rectangulaire, en pixels.
    :return: Image binaire de même taille, dont les trous plus petits que le rectangle sont rebouchés.
    """
    ax, ay = width // 2, height // 2
    dilated = cv2.dilate(img, _kernel(width, height), anchor=(ax, ay))
    return cv2.erode(dilated, _kernel(width, height), anchor=(width - 1 - ax, height - 1 - ay))


def _straight_lines(ink: np.ndarray, length: int, w_min: int, w_max: int,
                    horizontal: bool) -> np.ndarray:
    """
    Masque des traits droits dont l'épaisseur est dans [w_min, w_max] et la longueur >= length.

    :param ink: Image binaire (encre = 255, fond = 0).
    :param length: Longueur minimale d'un trait, en pixels.
    :param w_min: Épaisseur minimale d'un trait, en pixels.
    :param w_max: Épaisseur maximale d'un trait, en pixels.
    :param horizontal: True pour détecter les traits horizontaux, False pour les verticaux.
    :return: Image binaire de même taille, avec uniquement les traits retenus (255 = trait).
    """
    if horizontal:
        keep_size, thick_size = (length, w_min), (length, w_max + 1)
    else:
        keep_size, thick_size = (w_min, length), (w_max + 1, length)

    keep = _open(ink, *keep_size)          # assez long et assez épais
    too_thick = _open(ink, *thick_size)    # trop épais
    candidate = cv2.bitwise_and(keep, cv2.bitwise_not(too_thick))
    return _open(candidate, *keep_size)    # nettoie les franges


def _draw_blocks(mask: np.ndarray, out: np.ndarray, w_max: int) -> None:
    """
    Dessine chaque ligne de `mask` en bloc plein dans `out` (valeur 0).
    Ligne bien droite -> rectangle englobant exact.
    Ligne légèrement inclinée (rectangle trop épais) -> on garde sa forme, sans trous.

    :param mask: Image binaire des lignes retenues (255 = trait), une ligne par composante connexe.
    :param out: Image de sortie, modifiée sur place : les blocs y sont dessinés en noir (0).
    :param w_max: Épaisseur maximale autorisée, en pixels. Au-delà, le rectangle englobant
                  est jugé trop épais (ligne inclinée) et la forme réelle de la ligne est conservée.
    :return: None. Le résultat est écrit directement dans `out`.
    """
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    for i in range(1, n):
        x, y, w, h, _area = stats[i]
        if min(w, h) <= w_max:
            out[y:y + h, x:x + w] = 0
        else:
            region = (labels[y:y + h, x:x + w] == i).astype(np.uint8) * 255
            region = _close(region, w_max, w_max)
            out[y:y + h, x:x + w][region > 0] = 0


def filter_lines(
        image: np.ndarray | str | Path,
        thickness: int = 15,
        tolerance: int = 3,
        min_length: int = 100,
        gap_fill: int = 5,
        output_path: str | Path | None = None,
) -> np.ndarray:
    """
    Ne garde que les lignes droites d'épaisseur thickness +/- tolerance (en pixels),
    redessinées en blocs noirs pleins.

    :param image: Chemin ou tableau numpy, déjà binarisé (encre noire sur fond blanc).
    :param thickness: Épaisseur visée des lignes, en pixels.
    :param tolerance: Écart accepté autour de thickness. Les lignes dont l'épaisseur est dans
                      [thickness - tolerance, thickness + tolerance] sont gardées, les autres effacées.
                      Plus elle est grande, plus on tolère aussi une légère inclinaison de la page.
    :param min_length: Longueur minimale d'une ligne, en pixels. Doit être bien supérieure à
                       l'épaisseur maximale ; sert à éliminer les lettres, taches et traits courts.
    :param gap_fill: Taille (pixels) de la fermeture qui rebouche les petits trous dans les
                     traits épais (la binarisation les hache souvent). 0 ou 1 pour désactiver.
    :param output_path: Si fourni, enregistre le résultat (PNG recommandé).
    :return: Image de même taille que l'entrée (noir = lignes retenues, blanc = fond).
    :raises ValueError: Si tolerance >= thickness, ou si min_length <= thickness + tolerance.
    :raises FileNotFoundError: Si image est un chemin qui ne peut pas être lu.
    """
    w_min = thickness - tolerance
    w_max = thickness + tolerance
    if w_min < 1:
        raise ValueError("tolerance doit être strictement inférieure à thickness")
    if min_length <= w_max:
        raise ValueError(f"min_length ({min_length}) doit dépasser thickness + tolerance ({w_max})")

    gray = _to_gray(image)
    _, ink = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY_INV)  # encre = blanc

    if gap_fill > 1:
        ink = _close(ink, gap_fill, gap_fill)

    h_lines = _straight_lines(ink, min_length, w_min, w_max, horizontal=True)
    v_lines = _straight_lines(ink, min_length, w_min, w_max, horizontal=False)

    # Horizontales et verticales traitées séparément : un coin en L ne devient pas
    # un grand carré plein.
    result = np.full(gray.shape, 255, dtype=np.uint8)
    _draw_blocks(h_lines, result, w_max)
    _draw_blocks(v_lines, result, w_max)

    if output_path is not None:
        cv2.imwrite("../out/" + str(output_path), result)
    return result
