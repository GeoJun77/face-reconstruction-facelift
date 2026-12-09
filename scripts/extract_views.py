"""Labelled screenshots + grid + GIF from FaceLift's turntable.mp4."""
import sys, os
import cv2
from PIL import Image, ImageDraw, ImageFont

video, label, out_dir = sys.argv[1], sys.argv[2], sys.argv[3]
angles = [0, 45, 90, 180, -90, -45]
os.makedirs(out_dir, exist_ok=True)

# read all frames of the video
cap = cv2.VideoCapture(video)
frames = []
while True:
    ok, fr = cap.read()
    if not ok:
        break
    frames.append(Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)))
n = len(frames)
step = 360 / n
print(f"{n} frames, {step:.1f} deg per frame")

def stamp(img, lines, size=22):
    img = img.copy()
    d = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=size)
    d.rectangle([0, 0, img.width, (size + 6) * len(lines) + 6], fill=(0, 0, 0))
    for i, t in enumerate(lines):
        d.text((8, 4 + i * (size + 6)), t, fill=(255, 255, 255), font=font)
    return img

tiles = []
for a in angles:
    idx = round((a % 360) / step) % n
    real = idx * step if idx * step <= 180 else idx * step - 360
    tile = stamp(frames[idx], [label, f"azimuth {real:+.0f} deg (frame {idx})"])
    tile.save(f"{out_dir}/view_az{round(real):+04d}.png")
    tiles.append(tile)
    print(f"requested {a:+4d} deg -> frame {idx:3d} = {real:+.1f} deg")

# 3x2 grid
w, h = tiles[0].size
grid = Image.new("RGB", (3 * w, 2 * h), "white")
for i, t in enumerate(tiles):
    grid.paste(t, ((i % 3) * w, (i // 3) * h))
grid.save(f"{out_dir}/views_grid.png")

# small GIF for the README (every 3rd frame, 256 px)
gif = [stamp(f.resize((256, 256)), [label], size=14) for f in frames[::3]]
gif[0].save(f"{out_dir}/turntable.gif", save_all=True, append_images=gif[1:], duration=60, loop=0)
print("saved to", out_dir)
