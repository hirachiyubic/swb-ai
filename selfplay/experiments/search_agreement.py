"""探索の設定どうしで、同じ局面で選ぶ手がどれだけ一致するかを測る。
運転役（16/64 α0.5）で対局を進め、各局面で他の設定にも手を選ばせて一致率を記録する。
usage: SWB_MODEL=ppo.onnx python -B selfplay/experiments/search_agreement.py SEED NGAMES OUT.jsonl
"""
import ctypes as C, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import search_duel as sd

MODEL = os.environ.get("SWB_MODEL", "ppo_fcplus_u59700.onnx")
ALPHA = 0.5
QUERIES = {
    "16/64_seed2": "16/64",
    "32/128": "32/128",
    "64/64": "64/64",
    "16/64_xp2": "16/64,extra_plies=2",
    "16/64_noreply_w0.5": "16/64,reply_weight=0.5",
    "1/64": "1/64",
}


def main():
    seed0, ngames, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    lib = sd.load_lib(None)
    lib.swb_env_eval.restype = C.c_void_p
    lib.swb_env_eval.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p]
    model = sd.Model(MODEL, 1)
    opp = sd.opponent_decks()
    mine = sd.expand(sd.NIGHTMARE)
    f = open(out, "a")
    obs = np.zeros(sd.OBS, dtype=np.uint8)
    mask = np.zeros(112, dtype=np.uint8)
    for g in range(ngames):
        seed = seed0 * 100 + g
        o = opp[seed % len(opp)]
        decks = [mine, o["card_ids"]]
        classes = [sd.NIGHTMARE_CLASS, o["class_id"]]
        env = lib.swb_game_new(sd.ids(decks[0]), classes[0], sd.ids(decks[1]), classes[1], seed, g % 2)
        drv = [sd.Bot(lib, "16/64", seed * 2 + i + 1, model, ALPHA, classes[1 - i], decks[1 - i]) for i in range(2)]
        qs = {k: [sd.Bot(lib, v, seed * 7 + i + 1000, model, ALPHA, classes[1 - i], decks[1 - i]) for i in range(2)]
              for k, v in QUERIES.items()}
        while True:
            st = lib.swb_env_status(env)
            if st >= 2 or st < 0:
                break
            p = lib.swb_env_eval(env, obs.ctypes.data, mask.ctypes.data)
            lib.swb_free_string(p)
            nleg = int(mask.sum())
            a = drv[st].act(env)
            rec = {"seed": seed, "turn": lib.swb_env_turn(env), "seat": st, "nlegal": nleg, "drv": a, "t_drv": drv[st].times[-1]}
            if nleg > 1:
                x = obs.astype(np.float32)[None]
                lg = model.sess.run(["logits"], {"obs": x})[0][0]
                lg = np.where(mask[:112] > 0, lg, -1e9)
                rec["policy"] = int(lg.argmax())
                for k, bots in qs.items():
                    rec[k] = bots[st].act(env)
                    rec["t_" + k] = bots[st].times[-1]
                f.write(json.dumps(rec) + "\n"); f.flush()
            if lib.swb_env_step(env, a) != 0:
                raise RuntimeError(sd.last_error(lib))
        print("game", seed, "done", flush=True)
        lib.swb_env_free(env)
        for b in drv + [b for v in qs.values() for b in v]:
            b.close()


if __name__ == "__main__":
    main()
