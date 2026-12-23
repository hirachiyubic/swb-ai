"""重みの形を行き来する。python -B export.py a.onnx a.pt / python -B export.py a.pt a.onnx"""
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent / "stage2"):
    if (p / "train_bc.py").exists():
        sys.path.insert(0, str(p))
        break
from train_bc import BCNet, export_onnx  # noqa: E402

KEYS = [f"{m}.{k}" for m in ("body.0", "body.2", "policy", "value") for k in ("weight", "bias")]


def to_pt(src, dst):
    import onnx
    import onnx.numpy_helper as nh
    w = {i.name: torch.from_numpy(nh.to_array(i).copy()) for i in onnx.load(str(src)).graph.initializer}
    torch.save({"model": {k: w[k] for k in KEYS}, "args": {"hidden": w["body.0.weight"].shape[0], "hidden2": w["body.2.weight"].shape[0]},
                "update": 0, "source": str(src)}, dst)


def to_onnx(src, dst):
    ck = torch.load(src, map_location="cpu", weights_only=False)
    if ck.get("arch") == "card":  # 段階12
        if (HERE.parent / "stage12").exists():
            sys.path.insert(0, str(HERE.parent / "stage12"))
        from card_net import bake, load_card
        net = bake(load_card(ck))
    else:
        net = BCNet(ck["args"]["hidden"], ck["args"]["hidden2"])
        net.load_state_dict(ck["model"])
    export_onnx(net, Path(dst))


if __name__ == "__main__":
    a, b = sys.argv[1:3]
    (to_pt if a.endswith(".onnx") else to_onnx)(a, b)
