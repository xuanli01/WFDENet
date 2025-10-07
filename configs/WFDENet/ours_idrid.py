_base_ = [
    '../_base_/models/wfdenet_b1.py', '../_base_/datasets/idrid.py'
]

data_preprocessor = dict(
    mean=[116.513, 56.437, 16.309],  
    std=[80.206, 41.232, 13.293],
    size=(960,1440),
    seg_pad_val=255)

model = dict(data_preprocessor=data_preprocessor)

