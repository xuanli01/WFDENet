# Copyright (c) OpenMMLab. All rights reserved.
import mmengine.fileio as fileio
from mmseg.registry import DATASETS
from .basesegdataset import BaseSegDataset

@DATASETS.register_module()
class IDRiDDataset(BaseSegDataset):
    METAINFO = dict(
        classes=('background', 'EX', 'HE', 'SE', 'MA'),
        palette=[
            [0, 0, 0], 
            [128, 0, 0], 
            [0, 128, 0],
            [128, 128, 0], 
            [0, 0, 128]
        ]
    )
        
    def __init__(self, 
                 reduce_zero_label = False,  
                 **kwargs) -> None:
        super().__init__(
            img_suffix='.jpg',
            seg_map_suffix='.png',
            reduce_zero_label = reduce_zero_label,
            **kwargs)
        assert fileio.exists(
            self.data_prefix['img_path'], backend_args=self.backend_args)


@DATASETS.register_module()
class DDRDataset(BaseSegDataset):
    METAINFO = dict(
        classes=('background', 'EX', 'HE', 'SE', 'MA'),
        palette=[
            [0, 0, 0], 
            [128, 0, 0], 
            [0, 128, 0],
            [128, 128, 0], 
            [0, 0, 128]
        ]
    )

    def __init__(self, 
                 reduce_zero_label = False,
                 **kwargs) -> None:
        super().__init__(
            img_suffix='.jpg',
            seg_map_suffix='.png',
            reduce_zero_label = reduce_zero_label,
            **kwargs)
        assert fileio.exists(
            self.data_prefix['img_path'], backend_args=self.backend_args)