#!/bin/bash

# python train_unetKD.py --root_path /home/ssm-user/allseg/liver_train_npz --output_dir ./results-liver --batch_size 32 --max_epochs 300 --img_size 224 --organ liver
python train_unetKD.py --root_path /home/ssm-user/allseg/spleen_train_npz --output_dir ./results-spleen --batch_size 32 --max_epochs 300 --img_size 224 --organ spleen --num_classes 1
python train_unetKD.py --root_path /home/ssm-user/allseg/spine_train_npz --output_dir ./results-spine --batch_size 32 --max_epochs 300 --img_size 224 --organ spine --num_classes 1

python train_unetKD.py --root_path /home/ssm-user/allseg/kidney_train_npz --output_dir ./results-kidney --batch_size 32 --max_epochs 300 --img_size 224 --organ kidney --num_classes 1

python train_unetKD.py --root_path /home/ssm-user/allseg/diaphragm_train_npz --output_dir ./results-diaphragm --batch_size 32 --max_epochs 300 --img_size 224 --organ diaphragm --num_classes 1

python train_unetKD.py --root_path /home/ssm-user/allseg/bladder_train_npz --output_dir ./results-bladder --batch_size 32 --max_epochs 300 --img_size 224 --organ bladder --num_classes 1

python train_unetKD.py --root_path /home/ssm-user/allseg/liver_train_npz --output_dir ./results-liver --batch_size 32 --max_epochs 300 --img_size 224 --organ liver --num_classes 1

