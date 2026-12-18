"""Stand-ins for the few mmengine / mmcv helpers the ST-GCN files import.

Lets the original MMAction2 code run with plain PyTorch, so Colab does not
need mmcv (which often has no prebuilt wheel for Colab's PyTorch version).
"""
import torch.nn as nn


class BaseModule(nn.Module):
    def __init__(self, init_cfg=None):
        super().__init__()
        self.init_cfg = init_cfg

    def init_weights(self):
        # Fresh PyTorch default initialization, no pretrained weights.
        pass


ModuleList = nn.ModuleList
Sequential = nn.Sequential


def build_norm_layer(cfg, num_features):
    cfg = dict(cfg)
    kind = cfg.pop("type")
    assert kind in ("BN", "BN2d"), f"unsupported norm {kind}"
    return "bn", nn.BatchNorm2d(num_features, **cfg)


def build_activation_layer(cfg):
    cfg = dict(cfg)
    kind = cfg.pop("type")
    return {"ReLU": nn.ReLU, "GELU": nn.GELU, "SiLU": nn.SiLU}[kind](**cfg)


class _Registry:
    def register_module(self, *args, **kwargs):
        return lambda cls: cls


MODELS = _Registry()
