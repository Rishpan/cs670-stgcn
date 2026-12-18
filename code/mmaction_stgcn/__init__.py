"""ST-GCN backbone from OpenMMLab MMAction2 (Apache License 2.0).

Copied unchanged from https://github.com/open-mmlab/mmaction2 (commit a5a167d)
    mmaction/models/backbones/stgcn.py  -> stgcn.py
    mmaction/models/utils/gcn_utils.py  -> gcn_utils.py
    mmaction/models/utils/graph.py      -> graph.py
Only the import lines were changed, to point at _shim.py instead of mmcv,
mmengine and the mmaction registry.
"""
from .stgcn import STGCN
from .graph import Graph

__all__ = ["STGCN", "Graph"]
