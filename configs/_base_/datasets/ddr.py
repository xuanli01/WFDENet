dataset_type = 'DDRDataset'  
data_root = 'test_set/DDR'

image_scale = (1024, 1024) 
crop_size = (1024, 1024) 

test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', scale=image_scale, keep_ratio=False),
    dict(type='LoadAnnotations'), 
    dict(type='PackSegInputs')
]

test_dataloader = dict(
    batch_size=1,
    num_workers=1,
    pin_memory=True, 
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        data_prefix=dict(
            img_path='image', seg_map_path='label'
        ),
        pipeline=test_pipeline,

        reduce_zero_label = True 
    )
)

test_evaluator = [
    dict(type='IoU_and_Dice', use_sigmoid = True, threshold = 0.5, iou_metrics=['mIoU','mDice']),
    dict(type='AUPR', use_sigmoid = True, threshold_num=11, iou_metrics=['mAUPR']),
]

test_cfg=dict()




