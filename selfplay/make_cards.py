"""swb-core の data/bundle.json から、Bot が使う最小のカード表を作る。

    python -B selfplay/make_cards.py --core /path/to/swb-core [--out data/cards.json]

出力は {"source": ..., "cards": {cardId: [cost, type, attack, life, classId, kwMask, intrinsicKwMask]}}。
type は 0=フォロワー、1=スペル、2=アミュレット。kwMask は SV AiRENA と同じビット配置
（1=守護、2=疾走、4=突進、8=必殺、16=ドレイン、32=バリア、128=オーラ、256=威圧、512=潜伏）。
kwMask はカードの能力に書かれたキーワード（条件付きのものも含む）、intrinsicKwMask は swb-core が場に出たときから
持たせるキーワード（intrinsic_keyword_defs）。
カード名は入れない（権利は Cygames。識別は公式8桁 cardId で足りる）。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

TYPES = {"随从": 0, "法术": 1, "护符": 2}
KEYWORDS = {"守护": 1, "疾驰": 2, "突进": 4, "必杀": 8, "毁灭": 8, "虹吸": 16, "吸血": 16, "屏障": 32, "灵气": 128, "威慑": 256, "潜行": 512}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--core", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent.parent / "data" / "cards.json")
    args = ap.parse_args()
    bundle = json.loads((args.core / "data" / "bundle.json").read_text(encoding="utf-8"))
    intrinsic = {int(cid): kws for cid, kws in bundle.get("intrinsic_keyword_defs", [])}
    cards = {}
    for c in bundle["cards"]:
        kw = 0
        for k in c.get("keywords", []):
            kw |= KEYWORDS.get(k, 0)
        ikw = 0
        for k in intrinsic.get(c["card_id"], []):
            ikw |= KEYWORDS.get(k, 0)
        cards[str(c["card_id"])] = [c["cost"], TYPES[c["card_type"]], c.get("attack") or 0, c.get("life") or 0, c["class_id"], kw, ikw]
    out = {
        "source": "swb-core data/bundle.json (MIT)",
        "rules_sha256": bundle.get("rules_sha256"),
        "cards": dict(sorted(cards.items(), key=lambda kv: int(kv[0]))),
    }
    args.out.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"{len(cards)} cards -> {args.out}")


if __name__ == "__main__":
    main()
