# Copyright (c) OpenMMLab. All rights reserved.
import os.path as osp
from collections import OrderedDict
from typing import Dict, List, Optional, Sequence
import numpy as np
import torch
from mmengine.dist import is_main_process
from mmengine.evaluator import BaseMetric
from mmengine.logging import MMLogger, print_log
from mmengine.utils import mkdir_or_exist
from PIL import Image
from prettytable import PrettyTable
from mmseg.registry import METRICS
from decimal import Decimal, ROUND_HALF_UP

@METRICS.register_module()
class IoU_and_Dice(BaseMetric):
    def __init__(self,
                 ignore_index: int = 255, 
                 iou_metrics: List[str] = ['mIoU'],
                 use_sigmoid: bool = True, 
                 threshold: float = 0.5,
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
        self.threshold = threshold
        
        if self.output_dir and is_main_process():
            mkdir_or_exist(self.output_dir)
        self.format_only = format_only

    def process(self, data_batch: dict, data_samples: Sequence[dict]) -> None:        
        num_classes = len(self.dataset_meta['classes'])
        reduce_zero_label = False
        if data_samples[0].get('reduce_zero_label', True):
            reduce_zero_label = True
            
        if not self.use_sigmoid: 
            for data_sample in data_samples:
                pred_label = data_sample['pred_sem_seg']['data'].squeeze()
                if not self.format_only:
                    label = data_sample['gt_sem_seg']['data'].squeeze().to(
                        pred_label)
                    self.results.append(
                        self.intersect_and_union(pred_label, label, num_classes,
                                                self.ignore_index))
                if self.output_dir is not None:
                    basename = osp.splitext(osp.basename(
                        data_sample['img_path']))[0]
                    png_filename = osp.abspath(
                        osp.join(self.output_dir, f'{basename}.png'))
                    output_mask = pred_label.cpu().numpy()
                    if data_sample.get('reduce_zero_label', False):
                        output_mask = output_mask + 1   
                    output = Image.fromarray(output_mask.astype(np.uint8))
                    output.save(png_filename)
        else: 
            for data_sample in data_samples:
                pred_label = data_sample['seg_logits']['data'].squeeze().sigmoid()
                pred_label = (pred_label>self.threshold).to(pred_label)
                if not self.format_only:
                    label = data_sample['gt_sem_seg']['data'].squeeze().to(
                        pred_label)
                    self.results.append(
                        self.sigmoid_intersect_and_union(pred_label, label, num_classes, reduce_zero_label))
                    
    def compute_metrics(self, results: list) -> Dict[str, float]:
        logger: MMLogger = MMLogger.get_current_instance()
        if self.format_only:
            logger.info(f'results are saved to {osp.dirname(self.output_dir)}')
            return OrderedDict()
        results = tuple(zip(*results))
        assert len(results) == 4

        total_area_intersect = sum(results[0])
        total_area_union = sum(results[1])
        total_area_pred_label = sum(results[2])
        total_area_label = sum(results[3])
        ret_metrics = self.total_area_to_metrics(
            total_area_intersect, total_area_union, total_area_pred_label,
            total_area_label, self.metrics, self.nan_to_num, self.beta)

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
    def intersect_and_union(pred_label: torch.tensor, label: torch.tensor,
                            num_classes: int, ignore_index: int):

        mask = (label != ignore_index)
        pred_label = pred_label[mask]
        label = label[mask]

        intersect = pred_label[pred_label == label]
        area_intersect = torch.histc(
            intersect.float(), bins=(num_classes), min=0,
            max=num_classes - 1).cpu()
        area_pred_label = torch.histc(
            pred_label.float(), bins=(num_classes), min=0,
            max=num_classes - 1).cpu()
        area_label = torch.histc(
            label.float(), bins=(num_classes), min=0,
            max=num_classes - 1).cpu()
        area_union = area_pred_label + area_label - area_intersect
        return area_intersect, area_union, area_pred_label, area_label
    @staticmethod
    def sigmoid_intersect_and_union(pred_label: torch.tensor, label: torch.tensor,
                            num_classes: int,reduce_zero_label:bool):
        
        area_intersect = torch.zeros((num_classes,),dtype=torch.float).cpu()
        area_pred_label = torch.zeros((num_classes,),dtype=torch.float).cpu()
        area_label = torch.zeros((num_classes,),dtype=torch.float).cpu()

        if reduce_zero_label: 
            assert num_classes>pred_label.shape[0]
            for i in range(1,num_classes):
                pred = pred_label[i-1]
                lab = label == i-1
                area_intersect[i] = torch.sum(pred * lab)
                area_pred_label[i] = torch.sum(pred)
                area_label[i] = torch.sum(lab)
        else:
            for i in range(num_classes):
                pred = pred_label[i]
                lab = label == i
                area_intersect[i] = torch.sum(pred * lab)
                area_pred_label[i] = torch.sum(pred)
                area_label[i] = torch.sum(lab)

        area_union = area_pred_label + area_label - area_intersect 
        return area_intersect, area_union, area_pred_label, area_label

    @staticmethod
    def total_area_to_metrics(total_area_intersect: np.ndarray,
                              total_area_union: np.ndarray,
                              total_area_pred_label: np.ndarray,
                              total_area_label: np.ndarray,
                              metrics: List[str] = ['mIoU'],
                              nan_to_num: Optional[int] = None,
                              beta: int = 1
    ):

        def f_score(precision, recall, beta=1):
            score = (1 + beta**2) * (precision * recall) / (
                (beta**2 * precision) + recall)
            return score

        if isinstance(metrics, str):
            metrics = [metrics]
        allowed_metrics = ['mIoU', 'mDice', 'mFscore']
        if not set(metrics).issubset(set(allowed_metrics)):
            raise KeyError(f'metrics {metrics} is not supported')

        ret_metrics = OrderedDict()
        for metric in metrics:
            if metric == 'mIoU':
                iou = total_area_intersect / total_area_union
                ret_metrics['IoU'] = iou
            elif metric == 'mDice':
                dice = 2 * total_area_intersect / (
                    total_area_pred_label + total_area_label)
                ret_metrics['Dice'] = dice
            elif metric == 'mFscore':
                precision = total_area_intersect / total_area_pred_label
                recall = total_area_intersect / total_area_label
                f_value = torch.tensor([
                    f_score(x[0], x[1], beta) for x in zip(precision, recall)
                ])
                ret_metrics['Fscore'] = f_value
                ret_metrics['Precision'] = precision
                ret_metrics['Recall'] = recall

        ret_metrics = {
            metric: value.numpy()
            for metric, value in ret_metrics.items()
        }
        if nan_to_num is not None:
            ret_metrics = OrderedDict({
                metric: np.nan_to_num(metric_value, nan=nan_to_num)
                for metric, metric_value in ret_metrics.items()
            })
        return ret_metrics
