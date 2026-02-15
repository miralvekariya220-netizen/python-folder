# 1) IMPORTS this code is running on  all embroidary images
# ========================================
import cv2
import numpy as np
from google.colab import files
from google.colab.patches import cv2_imshow
import os

# ============================================
# 2) CLASS: EmbroideryCleaner (color-distance based)
# ============================================

class EmbroideryCleaner:
    def __init__(self, image_path, edge_width=15,
                 close_iters=1, blur_size=3):
        """
        image_path : input file name
        edge_width : border se kitna area background sample ke liye (pixels)
        close_iters: chhote holes band karne ke liye MORPH_CLOSE iterations
        blur_size  : edges soft karne ke liye Gaussian blur size (odd: 3,5,7..)
        """
        self.image_path = image_path
        self.edge_width = edge_width
        self.close_iters = close_iters
        self.blur_size = blur_size
        self.img = None
        self.rgba = None

    def load_image(self):
        """Image ko load karta hai (BGR 3-channel)."""
        self.img = cv2.imread(self.image_path, cv2.IMREAD_COLOR)
        if self.img is None:
            raise ValueError("Image nahi mili! Path check karein.")

    def _mask_by_color_distance(self):
        """
        Border ka average color le kar, har pixel ka usse color-distance nikalta.
        Jiska color background se alag ho, use foreground (design) mark karta hai.
        """
        img = self.img
        h, w = img.shape[:2]
        ew = min(self.edge_width, h // 4, w // 4)

        # BGR -> LAB (color distance ke liye best)
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)

        # Border pixels collect karo
        top    = lab[0:ew, :, :]
        bottom = lab[h-ew:h, :, :]
        left   = lab[:, 0:ew, :]
        right  = lab[:, w-ew:w, :]

        border_pixels = np.concatenate([
            top.reshape(-1, 3),
            bottom.reshape(-1, 3),
            left.reshape(-1, 3),
            right.reshape(-1, 3)
        ], axis=0)

        # Background ka median color (noise ke khilaf strong)
        bg_color = np.median(border_pixels, axis=0).astype(np.float32)  # (3,)

        # Har pixel ka background color se distance
        diff = lab.astype(np.float32) - bg_color.reshape(1, 1, 3)
        dist = np.sqrt(np.sum(diff ** 2, axis=2))  # (h, w)

        # Distance ko [0..255] normalize karo
        dist_norm = cv2.normalize(dist, None, 0, 255,
                                  cv2.NORM_MINMAX).astype(np.uint8)

        # Otsu se best cut nikal lo (foreground vs background)
        _, mask = cv2.threshold(
            dist_norm, 0, 255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        # mask: 255 = design, 0 = background
        return mask

    def process(self):
        """Background remove + RGBA banana ka main logic."""
        if self.img is None:
            self.load_image()

        # 1. Colors ko split karein
        b, g, r = cv2.split(self.img)

        # 2. Color-distance based mask banao
        mask = self._mask_by_color_distance()

        # 3. Mask cleaning (sirf CLOSE; OPEN hata diya, dots bachane ke liye)
        kernel = np.ones((3, 3), np.uint8)
        if self.close_iters > 0:
            mask = cv2.morphologyEx(
                mask, cv2.MORPH_CLOSE, kernel,
                iterations=self.close_iters
            )

        # 4. Edges soft karne ke liye blur (optional)
        if self.blur_size and self.blur_size > 1:
            if self.blur_size % 2 == 0:
                self.blur_size += 1  # odd hona chahiye
            mask = cv2.GaussianBlur(mask, (self.blur_size, self.blur_size), 0)

        # 5. Alpha channel ko 0/255 binary bana lo
        _, alpha = cv2.threshold(mask, 1, 255, cv2.THRESH_BINARY)

        # 6. Background ke RGB bhi zero kar do (halo avoid)
        alpha_f = alpha.astype(np.float32) / 255.0
        b = (b.astype(np.float32) * alpha_f).astype(np.uint8)
        g = (g.astype(np.float32) * alpha_f).astype(np.uint8)
        r = (r.astype(np.float32) * alpha_f).astype(np.uint8)

        # 7. Merge -> 4-channel BGRA
        self.rgba = cv2.merge([b, g, r, alpha])
        print("RGBA shape:", self.rgba.shape)  # (H, W, 4)

        # Thoda info: kitna foreground detect hua
        fg_ratio = np.mean(alpha == 255)
        print(f"Foreground pixels: {fg_ratio * 100:.1f}%")

        return self.rgba

    def save_output(self, output_path, show=True):
        """Result ko PNG (alpha ke saath) save + optionally show karta hai."""
        if self.rgba is not None:
            cv2.imwrite(output_path, self.rgba)
            print(f"Success! Image saved as: {output_path}")
            if show:
                cv2_imshow(self.rgba)  # Colab preview (transparent area black dikhega)
            alpha = self.rgba[:, :, 3]
            print("Unique alpha values:", np.unique(alpha))
        else:
            print("Pehle process() run karein.")

# ============================================
# 3) COLAB FLOW: Upload -> Process -> Download
# ============================================

print("Embroidery wali image upload karein (JPG/PNG):")
uploaded = files.upload()

input_name = list(uploaded.keys())[0]
print("Input file:", input_name)

# Yeh parameters zarurat ke hisaab se adjust kar sakte ho:
edge_width  = 15  # 10–25: bade design ke liye 20 bhi rakh sakte ho
close_iters = 1   # 0,1,2 (agar background holes bache to 2)
blur_size   = 3   # 3 ya 5: 5 = zyada soft edge

cleaner = EmbroideryCleaner(
    input_name,
    edge_width=edge_width,
    close_iters=close_iters,
    blur_size=blur_size
)

cleaner.process()

base, ext = os.path.splitext(input_name)
output_name = base + "_noBG_rgba.png"

cleaner.save_output(output_name, show=True)

