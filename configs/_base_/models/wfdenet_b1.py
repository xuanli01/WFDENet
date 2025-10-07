norm_cfg = dict(type='SyncBN', requires_grad=True)

data_preprocessor = dict(
        type='SegDataPreProcessor',
        mean=[116.513, 56.437, 16.309], 
        std=[80.206, 41.232, 13.293],
        bgr_to_rgb=True, 
        pad_val=0,       
        seg_pad_val=255 
    ) 

model = dict(
    type='EncoderDecoder', 
    data_preprocessor=data_preprocessor, 
   
    backbone = dict(
        type='EfficientNet',
        arch='b1',
        drop_path_rate=0,        
        out_indices=(1, 2, 3, 4, 6),   
        frozen_stages=0,         
        norm_cfg=norm_cfg,
    ),

    decode_head = dict(
        type='WFDEHead',
        in_channels=[16, 24, 40, 112, 1280], 
        in_index=(0,1,2,3,4), 
        channels=64,
        dropout_ratio=0,
        norm_cfg=norm_cfg,
        align_corners= False, 
        num_classes=4,       
        loss_decode=dict(type='Loss', loss_name='bdice', use_sigmoid=True, loss_weight=1.0, eps=1e-5), 
    ),
    
    test_cfg=dict(mode='whole')
)

default_scope = 'mmseg'

default_hooks = dict(
    logger=dict(type='LoggerHook', interval=50, log_metric_by_epoch=False)
) 
