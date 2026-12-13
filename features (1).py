"""Image feature extraction: HSV histograms and HOG descriptors."""
import cv2
import numpy as np
from skimage.feature import hog


def read_rgb(path, image_size=(128, 128)):
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f'Could not read image: {path}')
    image = cv2.resize(image, image_size, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def hsv_histogram(rgb_image, bins=8):
    hsv = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None,
                        [bins, bins, bins], [0, 180, 0, 256, 0, 256])
    hist = cv2.normalize(hist, hist).flatten()
    return hist.astype(np.float32)


def hog_features(rgb_image):
    gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
    descriptor = hog(
        gray, orientations=9, pixels_per_cell=(8, 8),
        cells_per_block=(2, 2), block_norm='L2-Hys',
        feature_vector=True
    )
    return descriptor.astype(np.float32)


def extract_feature(image_path, feature_type='HSV', bins=8):
    image = read_rgb(image_path)
    if feature_type == 'HSV':
        return hsv_histogram(image, bins)
    if feature_type == 'HOG':
        return hog_features(image)
    if feature_type == 'HSV + HOG':
        return np.concatenate([hsv_histogram(image, bins), hog_features(image)])
    raise ValueError(f'Unknown feature type: {feature_type}')


def extract_many(paths, feature_type='HSV', bins=8):
    return np.vstack([extract_feature(path, feature_type, bins) for path in paths])
