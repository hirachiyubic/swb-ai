"""Transformer（.pt）を ONNX にする。python -B export_token.py policy.pt OUT_DIR

value.onnx   obs float32[N,1792] 0〜255 → value[N]。探索の局面の採点用。いまの Bot の --value-model と同じ形
policy.onnx  obs と mask float32[N,112]（打てる手 = 1）→ logits[N,112], value[N]。mask を渡す所を Bot 側に足して使う
"""
import sys
import warnings
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tokennet import A, OBS, load  # noqa: E402


class Value(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, obs):
        return self.net(obs.round().long(), torch.zeros(obs.shape[0], A, dtype=torch.bool))[1]


class Policy(Value):
    def forward(self, obs, mask):
        return self.net(obs.round().long(), mask > 0.5)


def export(src, out):
    warnings.filterwarnings("ignore")
    net = load(torch.load(src, map_location="cpu", weights_only=False)).eval()
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    x, m = torch.randint(0, 3, (3, OBS)).float(), torch.zeros(3, A)
    m[:, :5] = 1
    ax = {k: {0: "n"} for k in ("obs", "mask", "logits", "value")}
    with torch.no_grad():
        torch.onnx.export(Value(net), (x,), str(out / "value.onnx"), input_names=["obs"], output_names=["value"], dynamic_axes={k: ax[k] for k in ("obs", "value")},
                          opset_version=18, dynamo=False)
        torch.onnx.export(Policy(net), (x, m), str(out / "policy.onnx"), input_names=["obs", "mask"], output_names=["logits", "value"], dynamic_axes=ax,
                          opset_version=18, dynamo=False)


if __name__ == "__main__":
    export(sys.argv[1], sys.argv[2])
    print("書き出しました:", sys.argv[2])
