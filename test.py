import os
import warnings
import time
import datetime

from typing import Union, List, Dict
from collections import OrderedDict

import torch
from torch.utils import data

from train_utils import get_parameter_groups
from train_utils.train_and_eval import train_one_epoch, evaluate


# try:
#     import wandb
# except ImportError:
#     warnings.warn("wandb not installed")
    # print("wandb not installed")
    


# from src.Models.builder import build_metric
from mmengine.config import Config as MMConfig

from src.builder import build_dataset, build_model, build_scheduler

def main(scheduler_cfg, dataset_cfg, model_cfg, runtime: Dict):
    # print(scheduler_cfg)
    # print(dataset_cfg)
    # print(model_cfg)
    
    # logger_name = runtime.get('logger_name')
    logger_name = 'default'
    logger_args = None
    
    
    if scheduler_cfg.seed:
        torch.manual_seed(scheduler_cfg.seed)
        
    device = torch.device(scheduler_cfg.device if torch.cuda.is_available() else "cpu")
    print(f'Using {device} for testing')
    
    batch_size = 1

    results_file = "test_results{}.txt".format(datetime.datetime.now().strftime("%Y%m%d-%H%M%S"))
    
    #load dataset cfg
    # instantiate dataset
    # train_dataset = dataset_cfg.dataset_train
    val_dataset = dataset_cfg.dataset_val
    
    num_workers = scheduler_cfg.num_workers
    
    co_fn_val = getattr(val_dataset, 'collate_fn', None)

   

    val_data_loader = data.DataLoader(val_dataset,
                                      batch_size=1,  # must be 1
                                      num_workers=num_workers,
                                      pin_memory=False,
                                      collate_fn=co_fn_val
                                      )
    
    # ===================== model define =================================
   
    model, save_weights_keys = model_cfg.model
    # print(model)
    
    if model_cfg.pretrained_weights is not None:
        print('Weights loaded')
    else:
        warnings.warn('No pretrained weights are loaded.')
            
    
    
    
    
    model.to(device)
    
    metric_dict = scheduler_cfg.get_metric_dict
    
    
    if logger_name == 'default':
        print('Using default logger.')
        logger = None
    else:
        raise ValueError(f"Unsupported logger: {logger}")
        
    
    
    # ======================= Begin training =============================
    
    start_time = time.time()
    
    metric_info_dict = evaluate(model, val_data_loader, 
                                device=device, 
                                epoch=0, 
                                metrics=metric_dict, 
                                logger_name=logger_name, 
                                logger=logger)
        
        
        # save results
        # write into txt
    with open(results_file, "a") as f:
        # 记录每个epoch对应的train_loss、lr以及验证集各指标
        write_info = f"[epoch: {0}] Val_Metrics: {metric_info_dict} \n"
                        
        f.write(write_info)
        
        
                
    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print("Test time usage: {}".format(total_time_str))
            


import argparse

def parse_args():
    parser = argparse.ArgumentParser(description="Test CAMF on Camouflaged Object Segmentation benchmarks")
    parser.add_argument("--config", default="./configs/CAMF/config_CAMF_fgseg_test.py", help="Path to config file")
    parser.add_argument("--dataset", default=None, choices=["CHAMELEON", "CAMO", "COD10K", "NC4K"],
                        help="Dataset name (automatically sets data_root to ./datasets/<dataset>)")
    parser.add_argument("--data-root", default=None, help="Explicit data_root path")
    parser.add_argument("--weights", default=None, help="Path to fine-tuned model checkpoint (e.g. camf_duts.pth or camf_cod.pth)")
    parser.add_argument("--pretrained-weights", default=None, help="Path to pretrained EVA02 weights")
    parser.add_argument("--num-workers", type=int, default=None, help="Number of dataloader workers")
    parser.add_argument("--truncate-ratio", type=float, default=None, help="Evaluate a fraction of dataset (e.g. 0.1 for 10%%)")
    parser.add_argument("--dynamic-query", action="store_true", default=False,
                        help="Enable Image-Conditioned Dynamic Query Generation (Experiment 1)")
    parser.add_argument("--dynamic-query-alpha", type=float, default=0.1,
                        help="Residual blending strength for dynamic query (default: 0.1)")
    parser.add_argument("--dynamic-query-mode", default="cross_attn", choices=["cross_attn", "global_context"],
                        help="Modulation mechanism: 'cross_attn' or 'global_context'")
    parser.add_argument("--gated-fusion", action="store_true", default=False,
                        help="Enable Gated Top-Down Semantic Attention in Decoder (Experiment 2)")
    parser.add_argument("--gated-fusion-gamma", type=float, default=0.15,
                        help="Modulation strength for gated fusion (default: 0.15)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    config = args.config
    
    assert os.path.exists(config), f"No such file: {config}"

    config = MMConfig.fromfile(config)
    
    Scheduler_cfg = config.get("Scheduler_cfg")
    Dataset_cfg = config.get("Dataset_cfg")
    Model_cfg = config.get("Model_cfg")
    runtime = config.get("runtime")

    # CLI overrides
    if args.dataset is not None:
        Dataset_cfg['dataset_cfg_args']['data_root'] = f'./datasets/{args.dataset}'
    elif args.data_root is not None:
        Dataset_cfg['dataset_cfg_args']['data_root'] = args.data_root

    if args.weights is not None:
        Model_cfg['model_cfg_args']['finetune_weights'] = args.weights
    if args.pretrained_weights is not None:
        Model_cfg['model_cfg_args']['pretrained_weights'] = args.pretrained_weights

    if args.num_workers is not None:
        Scheduler_cfg['scheduler_cfg_args']['num_workers'] = args.num_workers
    if args.truncate_ratio is not None:
        Dataset_cfg['dataset_cfg_args']['truncate_ratio'] = args.truncate_ratio
    
    if args.dynamic_query:
        decode_head_cfg = Model_cfg['model_cfg_args']['decode_head_cfg']
        if 'ft_cfg' not in decode_head_cfg or decode_head_cfg['ft_cfg'] is None:
            decode_head_cfg['ft_cfg'] = {}
        decode_head_cfg['ft_cfg']['dynamic_query'] = True
        decode_head_cfg['ft_cfg']['dynamic_query_alpha'] = args.dynamic_query_alpha
        decode_head_cfg['ft_cfg']['dynamic_query_mode'] = args.dynamic_query_mode
        print(f"[Experiment 1] Dynamic Query ENABLED: mode={args.dynamic_query_mode}, alpha={args.dynamic_query_alpha}")
    
    if args.gated_fusion:
        decode_head_cfg = Model_cfg['model_cfg_args']['decode_head_cfg']
        if 'ft_cfg' not in decode_head_cfg or decode_head_cfg['ft_cfg'] is None:
            decode_head_cfg['ft_cfg'] = {}
        decode_head_cfg['ft_cfg']['gated_fusion'] = True
        decode_head_cfg['ft_cfg']['gated_fusion_gamma'] = args.gated_fusion_gamma
        print(f"[Experiment 2] Gated Fusion ENABLED: gamma={args.gated_fusion_gamma}")
    
    scheduler_cfg_inst = build_scheduler(scheduler_cfg_name=Scheduler_cfg['scheduler_cfg_name'], 
                                         scheduler_cfg_args=Scheduler_cfg['scheduler_cfg_args'])
    dataset_cfg_inst = build_dataset(dataset_cfg_name=Dataset_cfg['dataset_cfg_name'],
                                     dataset_cfg_args=Dataset_cfg['dataset_cfg_args'])
    model_cfg_inst = build_model(model_cfg_name=Model_cfg['model_cfg_name'],
                                 model_cfg_args=Model_cfg['model_cfg_args'])
    
    if not os.path.exists("./work_dir"):
        os.mkdir("./work_dir")
        os.mkdir("./work_dir/save_models")
        os.mkdir("./work_dir/save_finetunes")
    
    main(scheduler_cfg_inst, dataset_cfg_inst, model_cfg_inst, runtime)