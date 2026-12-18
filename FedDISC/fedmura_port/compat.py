"""Import the original FedDISC model code without the parts this port does not run.

* ``trains/__init__`` and ``trains/singleTask/__init__`` pull in the original trainer (pynvml, the
  hard-coded checkpoint paths); the model package is imported without running them.
* t-SNE / UMAP plotting, the graph ``pseudo`` model (torch_geometric) and the unused torchvision /
  matplotlib / pandas imports are replaced by empty modules: none of them is called with
  ``need_tsne=0`` and the classes used here (``single_client``, ``FedDISC_train_class``,
  ``UNetModel``, ``GaussianDiffusion``).
* ``TransformerEncoder`` (``trains/subNets/transformers_encoder``) was missing from the upload; it
  is the MulT encoder that MMSA and IMDER ship.
"""

from __future__ import annotations

import os
import sys
import types
from pathlib import Path

FEDDISC_ROOT = Path(__file__).resolve().parents[1]
FEDMURA_ROOT = Path(os.environ.get("FEDMURA_ROOT", Path.home() / "FedMURA"))
for path in (str(FEDDISC_ROOT), str(FEDMURA_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

# Imported before the stubs below: they probe these optional packages with importlib.find_spec.
import einops  # noqa: E402,F401
import torch._dynamo  # noqa: E402,F401
import transformers  # noqa: E402,F401


_STUBS: list[str] = []


def _stub(name: str, **attributes) -> None:
    if name in sys.modules:
        return
    module = types.ModuleType(name)
    module.__dict__.update(attributes)
    sys.modules[name] = module
    _STUBS.append(name)


class _Unused:
    def __init__(self, *args, **kwargs):
        raise RuntimeError("the graph pseudo model of FedDISC is not used by this port")


for _name in ("matplotlib", "matplotlib.pyplot", "umap", "umap.umap_", "pandas"):
    _stub(_name)
_stub("torchvision", datasets=None, transforms=None)
_stub("torch_geometric")
_stub("torch_geometric.nn", RGCNConv=_Unused, GraphConv=_Unused)
for _package in ("trains", "trains.singleTask"):
    if _package not in sys.modules:
        _module = types.ModuleType(_package)
        _module.__path__ = [str(FEDDISC_ROOT.joinpath(*_package.split(".")))]
        sys.modules[_package] = _module

from trains.singleTask.model.conditional_ddim import GaussianDiffusion, UNetModel  # noqa: E402
from trains.singleTask.model.feddisc import FedDISC_train_class, single_client  # noqa: E402

for _name in _STUBS:  # torch._dynamo and others probe these names later: no spec-less modules left behind
    del sys.modules[_name]

__all__ = ["FEDDISC_ROOT", "FEDMURA_ROOT", "FedDISC_train_class", "GaussianDiffusion", "UNetModel", "single_client"]
