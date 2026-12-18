# Zero-shot evaluation preset; original configs remain unchanged.
_base_ = ['../CAMF/config_CAMF_fgseg_test.py']
Model_cfg = dict(model_cfg_args=dict(
    finetune_weights='./model_weights/camf_duts.pth',
    decode_head_cfg=dict(ft_cfg=dict(
        dynamic_query=False, dynamic_query_alpha=0.1,
        dynamic_query_mode='cross_attn',
        gated_fusion=False, gated_fusion_gamma=0.15,
    )),
))
