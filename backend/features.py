import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern
from config import IMG_SIZE


def extract_features(img_bgr):
    """Hand-crafted HSV, HOG and LBP features; no pretrained model."""
    if img_bgr is None:
        raise ValueError("Invalid image")
    img = cv2.resize(img_bgr, (IMG_SIZE, IMG_SIZE))
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    color = cv2.calcHist([hsv], [0, 1, 2], None, [8, 4, 4],
                         [0, 180, 0, 256, 0, 256]).flatten()
    color = color / (color.sum() + 1e-8)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    shape = hog(gray, orientations=9, pixels_per_cell=(16, 16),
                cells_per_block=(2, 2), feature_vector=True)
    lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
    texture, _ = np.histogram(lbp, bins=np.arange(0, 11))
    texture = texture / (texture.sum() + 1e-8)
    return np.concatenate([color, shape, texture]).astype(np.float32)


def decode_image(data: bytes):
    if not data:
        return None
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
