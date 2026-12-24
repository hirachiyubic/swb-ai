"""2 つのモデルの得意なところを 1 つにまとめる（段階12 の 1 つ目の学習）。

    python -B merge.py --core core11 --init card.pt --new-teacher 学習後.pt --old-teacher 学習前.pt --decks set11_decks.json --out merged.pt --minutes 10

段階11 の学習で、第11弾のデッキは強くなったが、いままでのデッキは弱くなった。そこで、
第11弾のデッキを持つ席は「学習後」、いままでのデッキを持つ席は「学習前」を先生にして、同じ局面での打ち方と価値をまねさせる。
対局は 第11弾どうし・いままでどうし・第11弾対いままで の 3 種類。枠の半分は先生が打ち、半分は習っているモデルが打つ
（自分で打って迷い込んだ局面でも、先生の手を習えるように）。
"""
import argparse
import json
import os
import random
import sys
import tempfile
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
from train_ppo import Arena, Decks, load_net, masked, policy_ckpt, sample, sc  # noqa: E402


def write_decks(rows):
    with tempfile.NamedTemporaryFile("w", suffix=".json", encoding="utf-8", delete=False) as fh:
        json.dump({"decks": rows}, fh)
    return Path(fh.name)


class Tables:
    """3 種類の対局をまとめて進める。old[i] は、いま手番の席がいままでのデッキを持っているか。"""

    def __init__(self, path, envs, threads, seed):
        rows = json.loads(Path(path).read_text(encoding="utf-8"))["decks"]
        new, old = write_decks([d for d in rows if d["kind"] != "old"]), write_decks([d for d in rows if d["kind"] == "old"])
        n = envs // 6 * 2
        self.parts = []
        for k, (mine, other) in enumerate(((new, new), (old, old), (old, new))):
            rng = random.Random(seed + k)
            d = Decks(other, "", "uniform", 1.0, rng, mine)
            self.parts.append((Arena(n, threads, d, 0.0, seed * 10 + k, rng), mine == old, other == old))
        self.n, self.each = 3 * n, n
        os.unlink(new)
        os.unlink(old)

    def view(self):
        obs, mask = zip(*(a.views() for a, _, _ in self.parts))
        old = [np.where(a.dp == a.my_seat, m, o) for a, m, o in self.parts]
        return np.concatenate(obs), np.concatenate(mask), np.concatenate(old)

    def step(self, actions):
        for k, (a, _, _) in enumerate(self.parts):
            a.step(actions[k * self.each:(k + 1) * self.each])
            a.redeal(np.flatnonzero(a.done))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--core", type=Path, required=True)
    ap.add_argument("--init", type=Path, required=True)
    ap.add_argument("--new-teacher", type=Path, required=True)
    ap.add_argument("--old-teacher", type=Path, required=True)
    ap.add_argument("--decks", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--minutes", type=float, default=10)
    ap.add_argument("--envs", type=int, default=6144)
    ap.add_argument("--buffer", type=int, default=400000, help="ためておく局面の数。古いものから入れ替える")
    ap.add_argument("--batch", type=int, default=8192)
    ap.add_argument("--reuse", type=float, default=2.0, help="1 局面を平均で何回習うか")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    x = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sc.load_bundle(str((x.core / "data" / "bundle.json").resolve()))
    torch.manual_seed(12)
    net = load_net(x.init, device).train()
    teach_new, teach_old = load_net(x.new_teacher, device).eval(), load_net(x.old_teacher, device).eval()
    t = Tables(x.decks, x.envs, x.threads, 12)
    size = x.buffer
    b_obs, b_mask = torch.zeros(size, 1792, dtype=torch.uint8, device=device), torch.zeros(size, 112, dtype=torch.bool, device=device)
    b_logp, b_val, b_old = torch.zeros(size, 112, device=device), torch.zeros(size, device=device), torch.zeros(size, dtype=torch.bool, device=device)
    gen = torch.Generator(device=device).manual_seed(12)
    by_teacher = torch.arange(t.n, device=device) % 2 == 0
    have = at = seen = steps = 0
    debt = 0.0
    opt = torch.optim.AdamW(net.parameters(), lr=x.lr, weight_decay=1e-4)
    began = shown = time.time()
    log = {k: [0.0, 0] for k in ("new_kl", "old_kl", "new_same", "old_same")}
    while (used := (time.time() - began) / 60 / x.minutes) < 1:
        with torch.no_grad():
            obs, mask, old = t.view()
            o, m = torch.from_numpy(obs).to(device), torch.from_numpy(mask).to(device).bool()
            old = torch.from_numpy(old).to(device)
            lg, v = torch.empty(t.n, 112, device=device), torch.empty(t.n, device=device)
            for teacher, sel in ((teach_new, ~old), (teach_old, old)):
                lg[sel], v[sel] = teacher(o[sel].float())
            lg = masked(lg, m)
            mine = masked(net(o.float())[0], m)
            t.step(torch.where(by_teacher, sample(lg, gen), sample(mine, gen)).cpu().numpy())
            choice = m.sum(1) > 1
            logp = torch.log_softmax(lg, 1)
            for name, s in (("new", choice & ~old), ("old", choice & old)):
                kl = (logp[s].exp() * (logp[s] - torch.log_softmax(mine[s], 1)).clamp(-30, 30)).sum(1)
                for key, val in ((f"{name}_kl", kl.sum()), (f"{name}_same", (lg[s].argmax(1) == mine[s].argmax(1)).sum())):
                    log[key][0] += float(val)
                    log[key][1] += len(kl)
            keep = choice.nonzero().squeeze(1)
            idx = (at + torch.arange(len(keep), device=device)) % size
            b_obs[idx], b_mask[idx], b_logp[idx], b_val[idx], b_old[idx] = o[keep], m[keep], logp[keep], v[keep], old[keep]
            at, have, seen = (at + len(keep)) % size, min(size, have + len(keep)), seen + len(keep)
        if have < size // 4:
            continue
        debt += len(keep) * x.reuse / x.batch
        while debt >= 1:
            debt -= 1
            i = torch.randint(have, (x.batch,), device=device)
            lg, v = net(b_obs[i].float())
            lp, want = torch.log_softmax(masked(lg, b_mask[i]), 1), b_logp[i]
            loss = (want.exp() * (want - lp).clamp(-30, 30)).sum(1).mean() + 0.5 * F.mse_loss(v, b_val[i])
            for g in opt.param_groups:  # はじめの 3% で上げ、残りで 5% まで下げる
                g["lr"] = x.lr * min(1.0, used / 0.03 + 0.05, 1.03 - 0.98 * used)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            steps += 1
        if time.time() - shown > max(10.0, x.minutes * 3):
            shown = time.time()
            r = {k: a / max(1, b) for k, (a, b) in log.items()}
            log = {k: [0.0, 0] for k in log}
            print(f"まとめる学習 {used:.0%}｜{seen / 1e6:.2f}M 局面・{steps:,} 回｜先生と同じ手: 第11弾 {r['new_same']:.1%}・いままで {r['old_same']:.1%}"
                  f"｜打ち方のずれ: 第11弾 {r['new_kl']:.4f}・いままで {r['old_kl']:.4f}", flush=True)
    torch.save(policy_ckpt(net, net.body[0].out_features, net.body[2].out_features, {"source": f"merge {x.new_teacher.name} + {x.old_teacher.name}"}), x.out)
    print(f"保存しました: {x.out}", flush=True)


if __name__ == "__main__":
    main()
