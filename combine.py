# ============================================
# 1) IMPORTS
# ============================================
import cv2
import numpy as np
from google.colab import files
from google.colab.patches import cv2_imshow
import os

# ============================================
# 2) MAIN CLASS: SmartEmbroideryCleaner
# ============================================

class SmartEmbroideryCleaner:
    def __init__(self, image_path):
        self.image_path = image_path
        self.img = cv2.imread(self.image_path, cv2.IMREAD_COLOR)
        if self.img is None:
            raise ValueError("Image load nahi hui!")

        self.rgba = None
        self.height, self.width = self.img.shape[:2]

    # ============================================================
    # LOGIC 1: EMBROIDERY SPECIAL (Color Distance) - Copy of Code 1
    # ============================================================
    def _run_embroidery_logic(self):
        print(">> Mode Selected: EMBROIDERY/SOLID (Logic 1)")
        # Parameters (Fixed as per your first code)
        edge_width = 15
        close_iters = 1
        blur_size = 3

        img = self.img.copy()
        h, w = self.height, self.width
        ew = min(edge_width, h // 4, w // 4)

        # 1. Background Sample
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        top    = lab[0:ew, :, :]
        bottom = lab[h-ew:h, :, :]
        left   = lab[:, 0:ew, :]
        right  = lab[:, w-ew:w, :]

        border_pixels = np.concatenate([
            top.reshape(-1, 3), bottom.reshape(-1, 3),
            left.reshape(-1, 3), right.reshape(-1, 3)
        ], axis=0)

        bg_color = np.median(border_pixels, axis=0).astype(np.float32)

        # 2. Distance Calculation
        diff = lab.astype(np.float32) - bg_color.reshape(1, 1, 3)
        dist = np.sqrt(np.sum(diff ** 2, axis=2))
        dist_norm = cv2.normalize(dist, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

        # 3. Thresholding (Otsu)
        _, mask = cv2.threshold(dist_norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # 4. Cleaning
        kernel = np.ones((3, 3), np.uint8)
        if close_iters > 0:
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=close_iters)

        if blur_size > 1:
            if blur_size % 2 == 0: blur_size += 1
            mask = cv2.GaussianBlur(mask, (blur_size, blur_size), 0)

        # 5. Final Alpha
        _, alpha = cv2.threshold(mask, 1, 255, cv2.THRESH_BINARY)
        return alpha

    # ============================================================
    # LOGIC 2: COLORFUL (GrabCut) - Copy of Code 2
    # ============================================================
    def _run_colorful_logic(self):
        print(">> Mode Selected: COLORFUL/COMPLEX (Logic 2)")
        # Parameters (Fixed as per your second code)
        border = 10
        iter_count = 5
        close_iters = 1
        blur_size = 3

        img = self.img.copy()
        h, w = self.height, self.width

        # 1. Setup Mask for GrabCut
        mask = np.full((h, w), cv2.GC_PR_FGD, np.uint8)
        b = max(1, min(border, min(h, w)//4))

        mask[0:b, :]   = cv2.GC_BGD
        mask[h-b:h, :] = cv2.GC_BGD
        mask[:, 0:b]   = cv2.GC_BGD
        mask[:, w-b:w] = cv2.GC_BGD

        bgModel = np.zeros((1, 65), np.float64)
        fgModel = np.zeros((1, 65), np.float64)

        # 2. Run GrabCut
        cv2.grabCut(img, mask, None, bgModel, fgModel, iter_count, cv2.GC_INIT_WITH_MASK)

        # 3. Create Mask
        mask_fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype('uint8')

        # 4. Cleaning
        kernel = np.ones((3, 3), np.uint8)
        if close_iters > 0:
            mask_fg = cv2.morphologyEx(mask_fg, cv2.MORPH_CLOSE, kernel, iterations=close_iters)

        if blur_size > 1:
            if blur_size % 2 == 0: blur_size += 1
            mask_fg = cv2.GaussianBlur(mask_fg, (blur_size, blur_size), 0)

        # 5. Final Alpha
        _, alpha = cv2.threshold(mask_fg, 1, 255, cv2.THRESH_BINARY)
        return alpha

    # ============================================================
    # DECISION MAKER (Auto Detect)
    # ============================================================
    def process_auto(self):
        """
        Border check karke decide karega ki Logic 1 use karein ya Logic 2.
        """
        img = self.img
        h, w = self.height, self.width
        bw = 20 # Check 20px border

        # Border pixels nikalo
        top    = img[0:bw, :, :]
        bottom = img[h-bw:h, :, :]
        left   = img[:, 0:bw, :]
        right  = img[:, w-bw:w, :]

        borders = np.concatenate([
            top.reshape(-1, 3), bottom.reshape(-1, 3),
            left.reshape(-1, 3), right.reshape(-1, 3)
        ], axis=0)

        # Calculate Standard Deviation (Color variation)
        # Low StdDev (< 20) = Background Plain hai (Logic 1: Embroidery)
        # High StdDev (> 20) = Background Complex hai (Logic 2: Doremon/Photo)
        std_dev = np.std(borders)
        print(f"Background Complexity Score (StdDev): {std_dev:.2f}")

        # THRESHOLD: 20
        # Agar 20 se kam hai, matlab background saaf hai -> Embroidery Logic
        # Agar 20 se zyada hai, matlab background mein noise/texture hai -> GrabCut logic

        final_alpha = None
        if std_dev < 20.0:
            final_alpha = self._run_embroidery_logic()
        else:
            final_alpha = self._run_colorful_logic()

        # Apply Alpha to RGB
        b, g, r = cv2.split(self.img)
        alpha_f = final_alpha.astype(np.float32) / 255.0

        b = (b.astype(np.float32) * alpha_f).astype(np.uint8)
        g = (g.astype(np.float32) * alpha_f).astype(np.uint8)
        r = (r.astype(np.float32) * alpha_f).astype(np.uint8)

        self.rgba = cv2.merge([b, g, r, final_alpha])
        return self.rgba

    def save_output(self, output_path):
        if self.rgba is not None:
            cv2.imwrite(output_path, self.rgba)
            print(f"File saved: {output_path}")
            cv2_imshow(self.rgba)
        else:
            print("Processing fail hui.")

# ============================================
# 3) COLAB EXECUTION
# ============================================

print("Upload Image (Embroidery ho ya Colorful - code khud decide karega):")
uploaded = files.upload()

if len(uploaded) > 0:
    input_name = list(uploaded.keys())[0]

    # Initialize
    cleaner = SmartEmbroideryCleaner(input_name)

    # Run Auto Process
    cleaner.process_auto()

    base, ext = os.path.splitext(input_name)
    output_name = base + "_auto_removed.png"
    cleaner.save_output(output_name)

