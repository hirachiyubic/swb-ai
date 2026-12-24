"""いまの全クラスモデルに、ルールBotの対局で第11弾のカードの使い方を教える（段階11の1つ目の学習）。

    python -B imitate.py --core core11 --init allclass.pt --games /content/games --old-decks old_decks.json --out imitated.pt

損失は 2 つを足す。
- 手本：ルールBotが選んだ手に近づける。勝った側の手を重くする（負けた側は --loser 倍）。価値は実際の勝敗に近づける。
- 復習：いままでのデッキでもとのモデル同士を対局させ、その局面ではもとのモデルと同じ打ち方・同じ価値を保つ。
  これが無いと、弱いルールBotの打ち方で、いま持っている強さを上書きしてしまう。
"""
import argparse
import glob
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent / "stage3"):
    if (p / "train_ppo.py").exists():
        sys.path.insert(0, str(p))
        break
from train_ppo import A, OBS, Arena, Decks, load_net, masked, policy_ckpt, sample, sc  # noqa: E402


@torch.no_grad()
def review_positions(net, decks_path, count, device, threads, envs=2048):
    """もとのモデル同士の対局から、復習用の局面を集める。"""
    rng = random.Random(5)
    ar = Arena(envs, threads, Decks(decks_path, "nemesis", "uniform", 1.0, rng, decks_path), 0.0, 55, rng)
    gen = torch.Generator(device=device).manual_seed(5)
    obs, mask, have = [], [], 0
    while have < count:
        o, m = (torch.from_numpy(x.copy()) for x in ar.views())
        a = sample(masked(net(o.to(device).float())[0], m.to(device).bool()), gen).cpu().numpy()
        keep = (m.sum(1) > 1) & (torch.rand(len(m)) < 0.5)  # 続きの局面ばかりにならないよう半分だけ残す
        obs.append(o[keep])
        mask.append(m[keep])
        have += int(keep.sum())
        ar.step(a)
        ar.redeal(np.flatnonzero(ar.done))
    return torch.cat(obs)[:count], torch.cat(mask)[:count]


def load_games(folder):
    files = sorted(glob.glob(str(Path(folder) / "games_*.npz")))
    if len(files) < 2:
        raise SystemExit(f"{folder} に対局のファイルが足りません。先に gen_games.py を回してください")
    parts = [dict(np.load(f)) for f in files]
    cut = max(1, len(parts) // 20)  # 局ごとに分ける（同じ局の局面が学習と検証に混ざらないように）
    cat = lambda ps: {k: torch.from_numpy(np.concatenate([p[k] for p in ps])) for k in ps[0]}  # noqa: E731
    return cat(parts[cut:]), cat(parts[:cut])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--core", type=Path, required=True)
    ap.add_argument("--init", type=Path, required=True)
    ap.add_argument("--games", type=Path, required=True)
    ap.add_argument("--old-decks", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--loser", type=float, default=0.3)
    ap.add_argument("--review", type=float, default=2.0, help="復習の重み")
    ap.add_argument("--review-positions", type=int, default=600000)
    ap.add_argument("--threads", type=int, default=None)
    x = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sc.load_bundle(str((x.core / "data" / "bundle.json").resolve()))
    torch.manual_seed(0)
    base, net = load_net(x.init, device).eval(), load_net(x.init, device)
    began = time.time()
    r_obs, r_mask = review_positions(base, x.old_decks, x.review_positions, device, x.threads or torch.get_num_threads())
    train, val = load_games(x.games)
    n = len(train["action"])
    print(f"手本 {n:,} 局面・検証 {len(val['action']):,} 局面・復習 {len(r_obs):,} 局面（用意に {time.time() - began:.0f} 秒）", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=x.lr, weight_decay=1e-4)
    steps = x.epochs * (n // x.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=x.lr, total_steps=steps, pct_start=0.1)

    @torch.no_grad()
    def check():
        net.eval()
        hit = same = 0
        for i in range(0, len(val["action"]), 16384):
            lg = masked(net(val["obs"][i:i + 16384].to(device).float())[0], val["mask"][i:i + 16384].to(device).bool())
            hit += int((lg.argmax(1).cpu() == val["action"][i:i + 16384]).sum())
        m = min(len(r_obs), 65536)
        for i in range(0, m, 16384):
            o, k = r_obs[i:min(i + 16384, m)].to(device).float(), r_mask[i:min(i + 16384, m)].to(device).bool()
            same += int((masked(net(o)[0], k).argmax(1) == masked(base(o)[0], k).argmax(1)).sum())
        net.train()
        return hit / len(val["action"]), same / m

    print("はじめ｜ルールBotと同じ手 {:.1%}｜いままでのデッキで元のモデルと同じ手 {:.1%}".format(*check()), flush=True)
    for ep in range(x.epochs):
        t0, perm = time.time(), torch.randperm(n)
        for s in range(n // x.batch):
            i = perm[s * x.batch:(s + 1) * x.batch]
            lg, v = net(train["obs"][i].to(device).float())
            out = train["outcome"][i].to(device).float()
            w = torch.where(out > 0, 1.0, x.loser)
            ce = F.cross_entropy(masked(lg, train["mask"][i].to(device).bool()), train["action"][i].to(device).long(), reduction="none", label_smoothing=0.0)
            loss = (ce * w).sum() / w.sum() + 0.5 * F.mse_loss(v, out)
            j = torch.randint(len(r_obs), (x.batch // 2,))
            o, k = r_obs[j].to(device).float(), r_mask[j].to(device).bool()
            with torch.no_grad():
                bl, bv = base(o)
                bp = torch.log_softmax(masked(bl, k), 1)
            nl, nv = net(o)
            kl = (bp.exp() * (bp - torch.log_softmax(masked(nl, k), 1)).clamp(-30, 30)).sum(1).mean()
            loss = loss + x.review * (kl + 0.5 * F.mse_loss(nv, bv))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
        print("{}/{} 周目｜ルールBotと同じ手 {:.1%}｜いままでのデッキで元のモデルと同じ手 {:.1%}｜{:.0f} 秒".format(ep + 1, x.epochs, *check(), time.time() - t0), flush=True)
    x.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(policy_ckpt(net, net.body[0].out_features, net.body[2].out_features, {"source": f"imitate {x.init}"}), x.out)
    print(f"保存しました: {x.out}", flush=True)


if __name__ == "__main__":
    main()
