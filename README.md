# WFDENet: Wavelet-Based Frequency Decomposition and Enhancement Network for Diabetic Retinopathy Lesion Segmentation

## Code Environment
```bash
conda create -n WFDENet python=3.10
conda activate WFDENet
pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 --index-url https://download.pytorch.org/whl/cu118
pip install -U openmim
mim install mmengine mmcv==2.0.0rc4 mmpretrain==1.0.0rc8
pip install -v -e .
pip install -r requirements.txt
```

## Data Preparation

You can refer to the work  ['Automated lesion segmentation in fundus images with many-to-many reassembly of features'](https://github.com/CVIU-CSU/M2MRF-Lesion-Segmentation) [Pattern Recognition 2023] for the IDRID and DDR datasets. 

The download of the datasets can be found [here](https://github.com/CVIU-CSU/M2MRF-Lesion-Segmentation#results-and-models).

 The preparation of the datasets can be found [here](https://github.com/CVIU-CSU/M2MRF-Lesion-Segmentation#training-and-testing). 

 Then, reorganize the file structure of the test sets as follows and put the 'test_set' in the root directory of the code file.

 ```bash
test_set
├── DDR
│   ├── image
│   └── label
└── IDRID
    ├── image
    └── label
 ```

## Inference
We use the same evaluation code as the ['Automated lesion segmentation in fundus images with many-to-many reassembly of features'](https://github.com/CVIU-CSU/M2MRF-Lesion-Segmentation) to evaluate the predicted segmentation maps.

We ensemble the aboved evaluation code into our code.

### Notice
The pretrained weights can be obtained by emailing me (xuanli@stu.hit.edu.cn) and promising that all code and pre-trained weights are intended for non-commercial use only and must not be used for any commercial purposes without explicit written permission.


### IDRID

First, unzip the compressed files 'idrid_model.zip' into the checkpoint file 'idrid_model.pth'.

```base
unzip idrid_model.zip
```

Then, test the model
```base
bash test_idrid.sh
```

### DDR

First, unzip the compressed files 'ddr_model.zip' into the checkpoint file 'ddr_model.pth'.

```base
unzip ddr_model.zip
```

Then, test the model
```base
bash test_ddr.sh
```

