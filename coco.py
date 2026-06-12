import cv2
from pathlib import Path
from sklearn.model_selection import train_test_split
from tap import tapify
from dataclasses import dataclass
import pandas as pd
# import supervision as sv
import numpy as np
import random
from uuid import uuid4
import json
import funcy

@dataclass
class Arguments:
    masks: Path
    images: Path
    output: Path
    classes: list[str] = None
    split: float = None


class Utils:
    @staticmethod
    def mask_to_polygons(mask):
        # polygons = Mask(mask).polygons()
        # print(polygons)
        imgray = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
        ret, thresh = cv2.threshold(imgray, 127, 255, 0)
        polygons = cv2.findContours(thresh, 1, 2)
        bbox = cv2.boundingRect(polygons[0][0])
        polygons = polygons[0] if len(polygons) == 2 else polygons[1]
        polygons = [polygon.flatten().tolist() for polygon in polygons]

        return polygons, bbox
        
        # print(contours)
        
        # if len(contours) > 0 :
        #     cnt = contours[0]
        #     x,y,w,h = cv2.boundingRect(cnt)
        #     return x,y,w,h
        # else:
        #     x,y,w,h = (0,0,0,0)
        #     return
    
    @staticmethod
    def assemble_categories(stems: pd.Series):
        category_names = stems.unique().tolist()
        categories = [{
            "id": i + 1,
            "name": category,
            "supercategory": "organ"
        } for i, category in enumerate(category_names)]
        return categories
    @staticmethod
    def find_image_for_mask(mask: Path, images_dir: Path):
        mask_stem = mask.stem.rsplit("_", 1)[0]
        return next(iter([l for l in images_dir.rglob("*") if l.stem == mask_stem]), None)
    @staticmethod
    def visualize(image_path: Path, mask_path: Path, polygons, bbox):
        if random.randint(1, 100) != 5: return
        print(f"Visualizing {image_path} and {mask_path}")
        image = cv2.imread(str(image_path))
        for polygon in polygons:
            pts = np.array(polygon).reshape((-1, 1, 2))
            cv2.polylines(image, [pts], isClosed=True, color=(0,255,0), thickness=2) # type: ignore
        x, y, w, h = bbox
        cv2.rectangle(image, (x,y), (x+w, y+h), (255,0,0), 2) # type: ignore

        # Ensure binary
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE) # type: ignore
        _, mask_bin = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)

        # Create a color overlay where mask==255
        overlay = np.zeros_like(image, dtype=np.uint8)
        overlay[mask_bin == 255] = (128, 0, 128)

        # Blend only where mask is
        image = cv2.addWeighted(image, 1.0, overlay, 0.5, 0) # type: ignore

        image = cv2.putText(image, mask_path.stem, (100, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        cv2.imwrite(f'./{uuid4().hex}.png', image)
        # cv2.imshow("image", image)
        # cv2.waitKey(0)
        # cv2.destroyAllWindows()

        return


def main(args: Arguments):
    df = pd.DataFrame({ "masks": args.masks.rglob("*.png") })
    df["images"] = df.masks.map(lambda mask: Utils.find_image_for_mask(mask, args.images))
    df = df.dropna()

    stems = df.masks.apply(lambda s: s.stem.rsplit("_", 1)[-1])
    if args.classes:
        df = df[stems.isin(args.classes)]
        stems = df.masks.apply(lambda s: s.stem.rsplit("_", 1)[-1])

    categories = Utils.assemble_categories(stems)
    print(categories)

    coco_output = {
        "images": [],
        "annotations": [],
        "categories": categories
    }

    for i, (mask, image) in enumerate(df.itertuples(index=False), start=1):
        image_info = {
            "id": i,
            "file_name": image.name, # TODO: might need to remove the suffix here
        }

        # print(mask.name, image.name)

        mask_img = cv2.imread(str(mask))
        assert mask_img is not None, f"Failed to read mask image {mask}"
        img_h, img_w, _ = mask_img.shape
        image_info["width"] = img_w
        image_info["height"] = img_h
        coco_output["images"].append(image_info)

        polygons, bbox = Utils.mask_to_polygons(mask_img)
        x,y,w,h = bbox

        category_id = next(c for c in categories if c["name"] == mask.parent.name)["id"]

        annotation = {
            "id": i,
            "image_id": i,
            "category_id": category_id,
            "bbox": [x, y, x + w , y + h],
            "segmentation": polygons,
            "area": (w) * (h),
            "iscrowd": 0
        }

        coco_output["annotations"].append(annotation)
        Utils.visualize(image, mask, polygons, bbox)

    with open(args.output, 'w') as f:
        json.dump(coco_output, f, indent=4)
        print(f"Wrote COCO annotations to {args.output}")
    
    def save_coco(file, images, annotations, categories):
        with open(file, 'wt', encoding='UTF-8') as coco:
            json.dump({ 'images': images, 
                'annotations': annotations, 'categories': categories}, coco, indent=2, sort_keys=True)
    
    def filter_annotations(annotations, images):
        image_ids = funcy.lmap(lambda i: int(i['id']), images)
        return funcy.lfilter(lambda a: int(a['image_id']) in image_ids, annotations)
    
    if args.split:
        images = coco_output["images"]
        annotations = coco_output["annotations"]
        X_train, X_test = train_test_split(images, train_size=args.split)
        anns_train = filter_annotations(annotations, X_train)
        anns_test = filter_annotations(annotations, X_test)

        save_coco(args.output.with_suffix(".train.json"), X_train, anns_train, categories)
        save_coco(args.output.with_suffix(".test.json"), X_test, anns_test, categories)

if __name__ == "__main__":
    args = tapify(Arguments)
    main(args)

# python3 coco.py --masks '/Users/kushnarang/Downloads/PedFAST - Project 4 - Segmentation/MaskedImages' --images '/Users/kushnarang/Downloads/PedFAST - Project 4 - Segmentation/Originals' --output liver.json --classes Liver --split 0.8
