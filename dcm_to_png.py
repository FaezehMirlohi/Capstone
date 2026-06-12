# pip install pylibjpeg pylibjpeg-libjpeg pydicom opencv-python pillow matplotlib tqdm
from pathlib import Path
from pydicom import dcmread
import pydicom
import numpy as np
import matplotlib.pyplot as plt
import PIL
import io
import cv2
from tqdm import tqdm
import concurrent.futures
import shutil
import pandas as pd
from tap import tapify
from dataclasses import dataclass

@dataclass
class Arguments:
    src: Path
    out: Path

args = tapify(Arguments)

def process_view(view: Path):
    try:
        identifier = view.name
        save_dir = args.out / identifier.replace(".dcm", "")
        save_dir.mkdir(exist_ok=True, parents=False)

        ds = dcmread(view)
        pa = ds.pixel_array
        frames, height, width, channels = pa.shape
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        # out = cv2.VideoWriter(video_save_name, fourcc, 30.0, (width, height))

        for i, frame in enumerate(pa, start=1):
            image = PIL.Image.fromarray(frame,"YCbCr").convert("RGB")
            image.save(save_dir / f"frame_{i}.png", "PNG")
            rgb_frame = np.asarray(image)
            # out.write(rgb_frame)
        
        # out.release()
        return { "identifier": identifier, "success": True }
    except Exception as e:
        print(e)
        return { "identifier": identifier, "success": False, "error": e }

def main():
    views = list(args.src.rglob("*.dcm"))
    rows = []

    args.out.mkdir(exist_ok=True)

    with concurrent.futures.ProcessPoolExecutor(max_workers=10) as executor:
        jobs = executor.map(process_view, views)
        for result in tqdm(jobs,total=len(views)):
            print(f"View {result['identifier']} success: {result['success']}")
            rows.append(result)

    pd.DataFrame(rows).to_csv(args.out / "results.csv", index=False)

if __name__ == "__main__":
    main()
