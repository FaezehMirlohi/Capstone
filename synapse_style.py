import numpy as np
from tap import tapify
from dataclasses import dataclass
from pathlib import Path
import json
from pycocotools.coco import COCO
import cv2

@dataclass
class Arguments:
    coco: Path
    out_dir: Path
    image_source: Path = Path("/home/ssm-user/all_images")

def main(args: Arguments):
    print("test")
    print(args.out_dir.resolve())

    coco_data = json.loads(args.coco.read_text())
    coco = COCO(args.coco)
    print(coco_data.keys())
    print(coco_data["images"][0])
    print(coco_data["annotations"][0])

    for ann in coco_data["annotations"]:
        image = [img for img in coco_data["images"] if img["id"] == ann["image_id"]][0]
        image_path = args.image_source / image["file_name"]
        mask_array = coco.annToMask(ann)
        image_array = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        assert mask_array.shape == image_array.shape, f"{mask_array.shape} v.s. {image_array.shape}"
        #print(image_path)
        mask_resized = cv2.resize(mask_array, (512,512))
        image_resized = cv2.resize(image_array, (512,512))
        print(mask_array.shape)
        print(mask_resized.shape)
        np.savez(args.out_dir / (image_path.stem + ".npz"), image=image_resized, label=mask_resized)
        #print(ann)

    exit()

    print(coco_data["annotations"][0])
    print(coco.annToMask(coco_data["annotations"][0]).shape)
    pass

if __name__ == "__main__":
    args = tapify(Arguments)
    main(args)
