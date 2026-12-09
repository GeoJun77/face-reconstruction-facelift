"""Repeat FaceLift's own face-detection step (rembg + MTCNN, threshold 0.8) on one image."""
import sys, json, os
import numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, "/content/FaceLift")
from utils_folder import face_utils as fu   # FaceLift's own detector and settings

path, label = sys.argv[1], sys.argv[2]
arr = np.array(Image.open(path).convert("RGB"))
rgba = Image.fromarray(fu.prepare_foreground_with_rembg(arr))            # background removal
white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
img = Image.alpha_composite(white, rgba).convert("RGB")                   # on white, like FaceLift
boxes, probs = fu.FACE_DETECTOR.detect(np.array(img))                     # MTCNN
selected = fu.select_face(boxes, probs)                                   # keeps p > 0.8

faces = [] if boxes is None else [{"box": [round(float(v)) for v in b], "probability": round(float(p), 4)}
                                  for b, p in zip(boxes, probs)]
report = {"label": label, "faces": faces,
          "verdict": "face detected (p > 0.8)" if selected is not None else "NO FACE with p > 0.8 -> FaceLift fallback"}
draw = ImageDraw.Draw(img)
for f in faces:
    draw.rectangle(f["box"], outline=(0, 200, 0) if f["probability"] > 0.8 else (255, 120, 0), width=8)
os.makedirs("/content/results/detection", exist_ok=True)
img.save(f"/content/results/detection/{label}_detection.png")
json.dump(report, open(f"/content/results/detection/{label}_detection.json", "w"), indent=2)
print(json.dumps(report, indent=2))
