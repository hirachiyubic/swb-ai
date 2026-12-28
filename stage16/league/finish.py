"""学習が終わった走りから、最後の価値ネットを取り出す。 python -B finish.py --root RUN --out critic.pt"""
import argparse
from pathlib import Path
ap = argparse.ArgumentParser()
ap.add_argument("--root", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
x = ap.parse_args()
from common import *  # noqa: E402,F403
from share import newest  # noqa: E402
net, critic = TokenNet(features()), Critic()
unpack(newest(x.root / "global", "g")[2], net, critic)
x.out.parent.mkdir(parents=True, exist_ok=True)
torch.save(critic.state_dict(), x.out)
