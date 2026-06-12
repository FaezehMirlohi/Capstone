import numpy as np
from tap import tapify
from dataclasses import dataclass
from pathlib import Path
import json
import cv2

@dataclass
class Arguments:
    src: Path
    out: Path

args = tapify(Arguments)

def main():
    views = args.src.glob("*")

    args.out.mkdir(exist_ok=True)

    for view in views:
        view_id = view.name.replace(".dcm", "")
        frames = list(view.glob("*.png"))
        frames.sort(key=lambda f: int(f.stem.split("_")[-1]))
        middle = len(frames) // 2
        start = middle - 30
        end = middle + 30
        for frame in frames[start:end]:
            image_array = cv2.imread(frame, cv2.IMREAD_GRAYSCALE)
            image_resized = cv2.resize(image_array, (512,512))
            save_name = args.out / f"{view_id}_{frame.stem}.npz"
            np.savez(save_name, image=image_resized, label=image_resized)


if __name__ == "__main__":
    main()
