# Usage notes

The inference code is very janky, because EVIT's source code is not very good, so please take note of some key adjustments.

First, when switching between inference datasets, you need to manually refer to the datasets/dataset_synapse.py file. In that file, if you are inferring on directories like RUQ-2 or LUQ-2, refer to the cooresponding lines.

Alternatively, if you are training or validating, you need to refer to the lines slightly higher in the file that do the check for "train" or "test" and then load from the allseg JSONs, respectively.

```
conda activate convert
python3 dcm_to_png.py --src /home/ssm-user/RUQ-2/ --out /home/ssm-user/RUQ-2-frames/
python3 png_to_npz.py --src /home/ssm-user/RUQ-2-frames/ --out /home/ssm-user/RUQ-2-npz

python3 test_unet.py --organ kidney --epoch 275
python3 test_unet.py --organ spleen --epoch 100

python3 process_experiment.py --exp exp2/predictions/ --dry --organ liver
python3 process_experiment.py --exp exp2/predictions/ --organ diaphragm
python3 process_experiment.py --exp exp2/predictions/ --dry --organ kidney --dataset_id D_VkYllQ --data_root /home/ssm-user/LUQ-2/

python3 process_experiment.py --exp exp2-luq-spleen/predictions/ --dry --organ spleen --dataset_id D_VkYllQ --data_root /home/ssm-user/LUQ-2/
python3 process_experiment.py --exp exp2-luq-kidney/predictions/ --dry --organ kidney --dataset_id D_VkYllQ --data_root /home/ssm-user/LUQ-2/


LUQ needs Kidney and Spleen

python3 test_unet.py --organ kidney --epoch 275

```
