# Copyright (c) OpenMMLab. All rights reserved.
import os.path as osp
from collections import OrderedDict
from typing import Dict, List, Optional, Sequence
import numpy as np
from sklearn.metrics import auc
import torch
from mmengine.dist import is_main_process
from mmengine.evaluator import BaseMetric
from mmengine.logging import MMLogger, print_log
from mmengine.utils import mkdir_or_exist
from prettytable import PrettyTable
import warnings
from mmseg.registry import METRICS
from decimal import Decimal, ROUND_HALF_UP

@METRICS.register_module()
class AUPR(BaseMetric):
    def __init__(self,
                 ignore_index: int = 255, 
                 iou_metrics: List[str] = ['mAUPR'],
                 use_sigmoid: bool = True,
                 threshold_num: int = 11,
                 nan_to_num: Optional[int] = None,
                 beta: int = 1,
                 collect_device: str = 'cpu',
                 output_dir: Optional[str] = None,
                 format_only: bool = False,
                 prefix: Optional[str] = None,
                 **kwargs) -> None:
        super().__init__(collect_device=collect_device, prefix=prefix)

        self.ignore_index = ignore_index
        self.metrics = iou_metrics
        self.nan_to_num = nan_to_num
        self.beta = beta
        self.output_dir = output_dir
        self.use_sigmoid = use_sigmoid
        self.threshold_num = threshold_num
        self.threshs = np.linspace(0,1,self.threshold_num)
        
        if self.output_dir and is_main_process():
            mkdir_or_exist(self.output_dir)
        self.format_only = format_only

    def process(self, data_batch: dict, data_samples: Sequence[dict]) -> None:
        num_classes = len(self.dataset_meta['classes'])

        reduce_zero_label = False
        if data_samples[0].get('reduce_zero_label', True):

            reduce_zero_label = True
            
        for data_sample in data_samples:

            if self.use_sigmoid:
                pred_label = data_sample['seg_logits']['data'].squeeze().sigmoid()
            else:
                pred_label = data_sample['seg_logits']['data'].squeeze().softmax(dim = 0)
            
            label = data_sample['gt_sem_seg']['data'].squeeze().to(
                pred_label)
            
            p_list = [] 
            tp_list = []
            fn_list = []
            for thresh in self.threshs:
                
                p,tp,fn = self.confused_matrix(pred_label, label, num_classes, thresh, reduce_zero_label)
                p_list.append(p)
                tp_list.append(tp)
                fn_list.append(fn)
            
            self.results.append((torch.tensor(p_list,dtype = torch.float),torch.tensor(tp_list,dtype = torch.float),torch.tensor(fn_list,dtype = torch.float)))
    @staticmethod
    def confused_matrix(pred_label: torch.tensor, label: torch.tensor,
                            num_classes: int, thresh: int, reduce_zero_label: bool):
        class_p = [] 
        class_tp = []
        class_fn = []
        if reduce_zero_label:
            class_p.append(torch.tensor(0,dtype = torch.float))
            class_tp.append(torch.tensor(0,dtype = torch.float))
            class_fn.append(torch.tensor(0,dtype = torch.float))
            for i in range(1,num_classes):
                pred = pred_label[i-1] > thresh
                lab = label == i-1
                
                class_tp.append(torch.sum(pred & lab))
                class_p.append(torch.sum(pred))
                class_fn.append(torch.sum(lab) - class_tp[i])
        else:
            for i in range(num_classes):
                pred = pred_label[i] > thresh
                lab = label == i
                
                class_tp.append(torch.sum(pred & lab))
                class_p.append(torch.sum(pred))
                class_fn.append(torch.sum(lab) - class_tp[i])

        return class_p, class_tp, class_fn

    def compute_metrics(self, results: list) -> Dict[str, float]:
        logger: MMLogger = MMLogger.get_current_instance()
        if self.format_only:
            logger.info(f'results are saved to {osp.dirname(self.output_dir)}')
            return OrderedDict()
        results = tuple(zip(*results))
        assert len(results) == 3

        total_p_list = sum(results[0])
        total_tp_list = sum(results[1])
        total_fn_list = sum(results[2])

        ret_metrics = self.total_area_to_metrics(
            total_p_list, total_tp_list, total_fn_list, self.metrics, 
            self.nan_to_num, self.beta)

        class_names = self.dataset_meta['classes']

        # summary table
        metrics = dict()
        for ret_metric, ret_metric_value in ret_metrics.items():
            ret_metrics[ret_metric] = [
                float(Decimal(str(value * 100)).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP))
                for value in ret_metric_value
            ]

        ret_metrics_summary2 = OrderedDict({
            ret_metric: float(Decimal(str(np.nanmean(ret_metric_value[1:]))).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP))
            for ret_metric, ret_metric_value in ret_metrics.items()
        })
        for key, val in ret_metrics_summary2.items():
            metrics['m' + key] = val
            
        # each class table
        ret_metrics_class = OrderedDict({
            ret_metric: ret_metric_value
            for ret_metric, ret_metric_value in ret_metrics.items()
        })
        ret_metrics_class.update({'Class': class_names})
        ret_metrics_class.move_to_end('Class', last=False)
        class_table_data = PrettyTable()
        for key, val in ret_metrics_class.items():
            class_table_data.add_column(key, val)

        print_log('per class results:', logger)
        print_log('\n' + class_table_data.get_string(), logger=logger)

        return metrics

    
    @staticmethod
    def total_area_to_metrics(total_p_list: np.ndarray,
                              total_tp_list: np.ndarray,
                              total_fn_list: np.ndarray,
                              metrics: List[str] = ['mAUPR'],
                              nan_to_num: Optional[int] = None,
                              beta: int = 1
    ):

        if isinstance(metrics, str):
            metrics = [metrics]
        allowed_metrics = ['mAUPR']
        if not set(metrics).issubset(set(allowed_metrics)):
            raise KeyError(f'metrics {metrics} is not supported')

        ret_metrics = OrderedDict()
        
        total_p_list = np.stack(total_p_list)
        total_tp_list = np.stack(total_tp_list)
        total_fn_list = np.stack(total_fn_list)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  
            ppv_list = np.nan_to_num(total_tp_list / total_p_list, nan=1)
            s_list = np.nan_to_num(total_tp_list / (total_tp_list + total_fn_list), nan=0)

        num_classes = total_p_list.shape[1]
        maupr = []
        
        for metric in metrics:
            if metric == 'mAUPR':
                for i in range(num_classes):
                    x = s_list[:, i]
                    y = ppv_list[:, i]
                    maupr.append(auc(x, y))

                ret_metrics['AUPR'] = np.stack(maupr)

        ret_metrics = {
            metric: value
            for metric, value in ret_metrics.items()
        }
        if nan_to_num is not None:
            ret_metrics = OrderedDict({
                metric: np.nan_to_num(metric_value, nan=nan_to_num)
                for metric, metric_value in ret_metrics.items()
            })
        return ret_metrics
