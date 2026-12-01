from pathlib import Path

import cv2
import numpy as np


def load_grayscale(path: str | Path) -> np.ndarray:
    """
    Load an image from disk as a grayscale array.

    :param path: Path to the image to load in grayscale
    :return: NumPy array of the loaded image
    :raises FileNotFoundError: If the file does not exist or cannot be read as an image
    """
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Impossible de lire l'image : {path}")
    return img


def denoise_image(img: np.ndarray, strength: int = 10) -> np.ndarray:
    """
    Denoise a grayscale image while preserving edges (non-local means), which keeps
    thin handwriting strokes intact.

    :param img: NumPy array of the grayscale image to denoise
    :param strength: Strength of denoising. Higher removes more noise but also blurs fine details
    :return: NumPy array of the denoised image
    """
    return cv2.fastNlMeansDenoising(img, None, h=strength,
                                    templateWindowSize=7, searchWindowSize=21)


def normalize_background(img: np.ndarray, kernel_size: int = 51) -> np.ndarray:
    """
    Estime le fond (papier, ombres) puis le divise de l'image.
    The result has an evenly white background (removes yellowing, shadows and uneven lighting)
    with dark ink.

    :param img:  NumPy array of the image to normalize
    :param kernel_size: Size of blurr used for the process. Must be larger than the thickness
                        of the strokes, otherwise the ink is mistaken for background
    :return: NumPy array of the image with a normalized background
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    background = cv2.morphologyEx(img, cv2.MORPH_CLOSE, kernel)
    background = cv2.medianBlur(background, kernel_size | 1)
    normalized = cv2.divide(img, background, scale=255)
    return normalized


def binarize_image(img: np.ndarray, block_size: int = 41, c: int = 10) -> np.ndarray:
    """
    Seuillage adaptatif gaussien : chaque pixel est comparé à la moyenne de son voisinage.

    :param img: NumPy array of the grayscale image to binarize
    :param block_size: Taille du voisinage (impair). Plus grand = plus tolérant.
    :param c: Constante soustraite. Plus grand = moins de bruit, mais traits fins perdus.
    :return: NumPy array of the binary image (0 = ink, 255 = background)
    """
    return cv2.adaptiveThreshold(
        img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY,
        block_size | 1, c,
        )


def preprocess_image(
        input_path: str | Path,
        output_path: str | Path | None = None,
        denoise=True, normalize=True, binarize=True,
) -> np.ndarray:
    """
    Pipeline complet : chargement, débruitage, normalisation du fond puis binarisation.
    Chaque étape peut être désactivée. Retourne l'image et l'enregistre si output_path est fourni.

    :param input_path: Path to the image to preprocess
    :param output_path: If provided, path where the result is saved (PNG recommended)
    :param denoise: Whether to denoise the image (see denoise_image)
    :param normalize: Whether to normalize the background (see normalize_background)
    :param binarize: Whether to convert the image to pure black and white (see binarize_image)
    :return: NumPy array of the processed image (binary if binarize is True, grayscale otherwise)
    :raises FileNotFoundError: If input_path cannot be read as an image
    """
    img = load_grayscale(input_path)

    if denoise:
        img = denoise_image(img)

    if normalize:
        img = normalize_background(img)

    if binarize:
        img = binarize_image(img)

    if output_path is not None:
        cv2.imwrite("../out/" + str(output_path), img)
    return img