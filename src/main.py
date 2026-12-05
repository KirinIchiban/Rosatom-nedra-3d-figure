import cv2
from pathlib import Path
import os
from src.recognition.detect_wells import detect_wells
from src.recognition.detect_layers_borders import detect_layers_borders


if __name__ == "__main__":
    src_dir = Path(__file__).resolve().parent
    project_root = src_dir.parent
    for i in range(1, 16):
        image_path = os.path.join(project_root, f"data/profile_{i}.png")

        img = cv2.imread(image_path)
        wells, debug = detect_wells(img, debug=True, image_name=f"profile_{i}")
        res = detect_layers_borders(img, wells, debug=True, image_name="profile")

        print(f"Найдено скважин: {len(wells)}")
        for i, w in enumerate(wells):
            print(f"  #{i}: x={w['x']}, устье y={w['top_y']}, "
                  f"забой y={w['bottom_y']}, длина={w['length_px']}px, "
              f"наклон={w['angle']:.2f}°")