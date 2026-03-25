from PIL import Image, ImageOps
import numpy as np


def preprocess_image(img) -> np.ndarray:
    if isinstance(img, str):
        img = Image.open(img)

    img = img.convert("L")

    img = ImageOps.invert(img)

    arr = np.array(img)

    coords = np.argwhere(arr > 20)
    if coords.size == 0:
        arr = np.zeros((28, 28), dtype=np.float32)
        return arr.reshape(1, 28, 28, 1)

    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0) + 1

    arr = arr[y0:y1, x0, x1]
    img = Image.fromarray(arr)

    img.thumbnail((20, 20), Image.Resampling.LANCZOS)

    new_img = Image.new("L", (28, 28), 0)

    x = (28 - img.width) // 2
    y = (28 - img.height) // 2
    new_img.paste(img, (x, y))

    arr = np.array(new_img).astype("float32") / 255.0
    arr = arr.reshape(1, 28, 28, 1)

    return arr