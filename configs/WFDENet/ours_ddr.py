_base_ = [
    '../_base_/models/wfdenet_b1.py', '../_base_/datasets/ddr.py'
]

data_preprocessor = dict(
    mean=[81.205, 50.636, 21.216],  
    std=[76.252, 48.798, 21.625],
    size=(1024,1024),
    seg_pad_val=255)

model = dict(data_preprocessor=data_preprocessor)
