# ============================================
# 1) IMPORTS doremon vale and a4 a6 d2 mese image me sahise background remove ho taha he par embroidary vala me nahi
# ============================================
import cv2
import numpy as np
from google.colab import files
from google.colab.patches import cv2_imshow
import os

# ============================================
# 2) CLASS: EmbroideryCleaner (GrabCut based)
# ============================================

class EmbroideryCleaner:
    def __init__(self, image_path,
                 border=10,       # kitna border sure background maana jayega
                 iter_count=5,    # GrabCut iterations (3–5 usually enough)
                 close_iters=1,   # chhote holes fill karne ke liye
                 blur_size=3):    # edge soft (3 ya 5)
        self.image_path = image_path
        self.border = border
        self.iter_count = iter_count
        self.close_iters = close_iters
        self.blur_size = blur_size

        self.img = None
        self.rgba = None

    def load_image(self):
        self.img = cv2.imread(self.image_path, cv2.IMREAD_COLOR)
        if self.img is None:
            raise ValueError("Image nahi mili! Path check karein.")

    def _mask_by_grabcut(self):
        """
        GrabCut segmentation using border as sure background.
        Colorful backgrounds ke liye bhi kaam karega.
        """
        img = self.img
        h, w = img.shape[:2]

        # Initial mask: sabko probable foreground (GC_PR_FGD) maan lo
        mask = np.full((h, w), cv2.GC_PR_FGD, np.uint8)

        b = self.border
        b = max(1, min(b, min(h, w)//4))  # safety

        # Border ko sure background mark karo
        mask[0:b, :]       = cv2.GC_BGD
        mask[h-b:h, :]     = cv2.GC_BGD
        mask[:, 0:b]       = cv2.GC_BGD
        mask[:, w-b:w]     = cv2.GC_BGD

        bgModel = np.zeros((1, 65), np.float64)
        fgModel = np.zeros((1, 65), np.float64)

        # GrabCut with mask initialization
        cv2.grabCut(img, mask, None, bgModel, fgModel,
                    self.iter_count, cv2.GC_INIT_WITH_MASK)

        # Final foreground mask: sure FG + probable FG
        mask_fg = np.where(
            (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD),
            255, 0
        ).astype('uint8')

        return mask_fg  # 255 = design, 0 = background

    def process(self):
        if self.img is None:
            self.load_image()

        b, g, r = cv2.split(self.img)

        # 1) GrabCut se mask banao
        mask = self._mask_by_grabcut()
        print("Initial FG ratio (GrabCut):",
              f"{np.mean(mask == 255)*100:.1f}%")

        # 2) Mask cleaning (CLOSE only)
        kernel = np.ones((3, 3), np.uint8)
        if self.close_iters > 0:
            mask = cv2.morphologyEx(
                mask, cv2.MORPH_CLOSE, kernel,
                iterations=self.close_iters
            )

        # 3) Edge softening
        if self.blur_size and self.blur_size > 1:
            k = self.blur_size
            if k % 2 == 0:
                k += 1
            mask = cv2.GaussianBlur(mask, (k, k), 0)

        # 4) Alpha 0/255
        _, alpha = cv2.threshold(mask, 1, 255, cv2.THRESH_BINARY)

        # 5) RGB × alpha (halo avoid)
        alpha_f = alpha.astype(np.float32) / 255.0
        b = (b.astype(np.float32) * alpha_f).astype(np.uint8)
        g = (g.astype(np.float32) * alpha_f).astype(np.uint8)
        r = (r.astype(np.float32) * alpha_f).astype(np.uint8)

        # 6) Merge BGRA
        self.rgba = cv2.merge([b, g, r, alpha])
        print("RGBA shape:", self.rgba.shape)

        return self.rgba

    def save_output(self, output_path, show=True):
        if self.rgba is not None:
            cv2.imwrite(output_path, self.rgba)
            print(f"Success! Image saved as: {output_path}")
            if show:
                cv2_imshow(self.rgba)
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

# Parameters (yahan tuning kar sakti ho):
border      = 10   # agar design border ke bahut kareeb ho to 5 ya 8 kar do
iter_count  = 5    # 3–5
close_iters = 1    # 0–2
blur_size   = 3    # 3 ya 5

cleaner = EmbroideryCleaner(
    input_name,
    border=border,
    iter_count=iter_count,
    close_iters=close_iters,
    blur_size=blur_size
)

cleaner.process()

base, ext = os.path.splitext(input_name)
output_name = base + "_noBG_rgba.png"

cleaner.save_output(output_name, show=True)
