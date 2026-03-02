import cv2
import numpy as np
import matplotlib.pyplot as plt

# Baca gambar
image = cv2.imread('images (2).jpg')
if image is None:
    raise FileNotFoundError("Gambar tidak ditemukan. Cek path/nama file.")

# Konversi BGR ke RGB (agar tampil benar di matplotlib)
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

plt.imshow(image)
plt.title("Original Image")
plt.axis("off")
plt.show()

height, width = image.shape[:2]

# Geser 100 pixel ke kanan dan 50 pixel ke bawah
tx = 100
ty = 50

M = np.float32([
    [1, 0, tx],
    [0, 1, ty]
])

translated = cv2.warpAffine(image, M, (width, height))

plt.imshow(translated)
plt.title("Translasi")
plt.axis("off")
plt.show()

center = (width // 2, height // 2)
angle = 45   # derajat
scale = 1.0  # tidak diperbesar

M = cv2.getRotationMatrix2D(center, angle, scale)
rotated = cv2.warpAffine(image, M, (width, height))

plt.imshow(rotated)
plt.title("Rotasi 45 Derajat")
plt.axis("off")
plt.show()

scaled_up = cv2.resize(
    image,
    None,
    fx=1.5,
    fy=1.5,
    interpolation=cv2.INTER_LINEAR
)

plt.imshow(scaled_up)
plt.title("Scaling 1.5x")
plt.axis("off")
plt.show()

scaled_down = cv2.resize(
    image,
    None,
    fx=0.5,
    fy=0.5,
    interpolation=cv2.INTER_AREA
)

plt.imshow(scaled_down)
plt.title("Scaling 0.5x")
plt.axis("off")
plt.show()

flip_horizontal = cv2.flip(image, 1)

plt.imshow(flip_horizontal)
plt.title("Flip Horizontal")
plt.axis("off")
plt.show()

flip_vertical = cv2.flip(image, 0)

plt.imshow(flip_vertical)
plt.title("Flip Vertical")
plt.axis("off")
plt.show()

flip_both = cv2.flip(image, -1)

plt.imshow(flip_both)
plt.title("Flip Horizontal & Vertical")
plt.axis("off")
plt.show()
