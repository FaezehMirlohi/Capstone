# python3 process_experiment.py --exp exp2/predictions/ --dry --organ liver

import pandas as pd
from tqdm import tqdm
from pathlib import Path
from tap import tapify
from dataclasses import dataclass
import nibabel as nib
import numpy as np
import cv2
import mdai
import os
from pydicom import dcmread

@dataclass
class Arguments:
    exp: Path
    organ: str
    dataset_id: str
    data_root: str
    dry: bool = False

args = tapify(Arguments)

KORNBLITH_LAB_MACHINE_LABELS = {
    "liver": "L_7WZvG1",
    "kidney": "L_JPKV0l",
    "diaphragm": "L_lVQ9k7",
    "spleen": "L_J2w9n1"
}

def main():
    predictions = args.exp.glob("*_frame_*_pred.nii.gz")
    predictions = list(predictions)
    predictions.sort()
    
    if args.dry:
        predictions = [p for p in predictions if "40.2990.4" in str(p)]

    print(len(predictions))

    DOMAIN = 'ucsf.md.ai'
    TOKEN = os.environ["MDAITOKEN"]
    project_id = "x9N2LJBZ"
    dataset_id = args.dataset_id
    annotations = []

    client = mdai.Client(domain=DOMAIN, access_token=TOKEN)

    for p in tqdm(predictions):
        predicted_mask = nib.load(p).get_fdata()
        predicted_mask = np.swapaxes(predicted_mask, 0, 1)
        sop = p.name.split("_")[0]
        dicom = dcmread(args.data_root + sop + ".dcm")
        height = dicom.Rows
        width = dicom.Columns
        resized_mask = cv2.resize(predicted_mask, (width,height))
        
        number = int(p.name.split("_")[2])
        annotations.append({
            'labelId': KORNBLITH_LAB_MACHINE_LABELS[args.organ],
            'SOPInstanceUID': sop,
            'data': mdai.common_utils.convert_mask_data(resized_mask),
            'frameNumber': number-1,
        })
    
    # print(annotations[0:1])
    client.import_annotations(annotations, project_id, dataset_id)

if __name__ == "__main__":
    main()

# python3 process_experiment.py --exp exp2/predictions/
