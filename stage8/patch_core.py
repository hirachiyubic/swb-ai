"""swb-core（固定コミット f6b67e8）に、まとめ打ちの部品 rollouts.rs を足す。 python -B patch_core.py /path/to/swb-core rollouts.rs"""
import shutil
import sys
from pathlib import Path

core, src = Path(sys.argv[1]), Path(sys.argv[2])
shutil.copyfile(src, core / "src" / "py" / "rollouts.rs")
p = core / "src" / "py.rs"
s = p.read_text(encoding="utf-8")
if "mod rollouts;" not in s:
    for a, b in (("mod m1;\n", "mod m1;\nmod rollouts;\n"), ("    live::register(m)?;\n", "    live::register(m)?;\n    rollouts::register(m)?;\n")):
        if s.count(a) != 1:
            raise SystemExit(f"swb-core の src/py.rs に {a!r} が 1 つだけあるはずが {s.count(a)} 個でした（コミットを確かめてください）")
        s = s.replace(a, b)
    p.write_text(s, encoding="utf-8")
print("rollouts を足しました")
