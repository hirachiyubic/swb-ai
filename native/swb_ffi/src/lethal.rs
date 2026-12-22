//! リーサル計算：このターンの自分の行動だけで相手リーダーを倒し切れる手順を探す。
//!
//! 探索 Bot の本体も手番の初めに `find_lethal` を回すが、世界ごとの予算は 3,000 手と小さく、
//! 打点の計算が込み入った手番（進化・疾走・守護の除去・効果ダメージの組み合わせ）では見落とす。
//! ここでは本体の探索の前に、ずっと大きい予算で同じ深さ優先探索を行う。
//!
//! 1. 伏せ札（自分の山札の並び・相手の手札）を `worlds` 通りに推定する
//! 2. 1 つ目の世界で `find_lethal`（予算 `nodes` 手）。見つからなければリーサルなしとして終わる
//! 3. 見つかった手順を全部の世界でなぞり、全世界で勝てる手順があればそれを打つ
//!    （ない世界では改めて `find_lethal` を回し、その手順も全世界でなぞる）
//!
//! 伏せ札に左右されない（どの世界でも勝てる）手順だけを採るので、引きに頼る手順は打たない。
//! 時間は `ms` を超えたら残りの世界の探索をやめる（そのときはリーサルなし扱い）。

use std::time::Instant;

use swb_core::env::Env;
use swb_core::search::determinize::{determinize, Belief};
use swb_core::search::plan::{done, find_lethal, Stats};
use swb_core::search::rng::Rng;

use crate::compact::lethal_support;

/// リーサル計算の設定。`nodes` が 0 なら行わない。
#[derive(Clone, Copy, Debug)]
pub struct LethalCfg {
    /// 世界 1 つあたりの探索の予算（展開する手の数）。
    pub nodes: usize,
    /// 確かめる世界の数。
    pub worlds: usize,
    /// 1 回の計算の時間の目安（ミリ秒）。
    pub ms: u64,
}

impl Default for LethalCfg {
    fn default() -> Self {
        LethalCfg { nodes: 0, worlds: 8, ms: 20_000 }
    }
}

/// リーサル計算の記録（累計）。
#[derive(Default, Clone, Copy, Debug)]
pub struct LethalStats {
    /// 計算した回数。
    pub checks: u64,
    /// 全世界で勝てる手順が見つかった回数。
    pub found: u64,
    /// 展開した手の数。
    pub nodes: u64,
    /// かかった時間（マイクロ秒）。
    pub micros: u64,
    /// 直近の計算の時間（マイクロ秒）。
    pub last_micros: u64,
    /// 時間切れで打ち切った回数。
    pub timeouts: u64,
}

/// 全世界で勝てる手順を返す。見つからなければ None。
pub fn solve(root: &Env, belief: &Belief, cfg: &LethalCfg, seed: u64, st: &mut LethalStats) -> Option<Vec<u16>> {
    let me = root.decision_player();
    if cfg.nodes == 0 || done(root, me) {
        return None;
    }
    let t0 = Instant::now();
    st.checks += 1;
    let out = solve_inner(root, me, belief, cfg, seed, st, t0);
    let us = t0.elapsed().as_micros() as u64;
    st.micros += us;
    st.last_micros = us;
    if out.is_some() {
        st.found += 1;
    }
    out
}

fn solve_inner(
    root: &Env,
    me: i64,
    belief: &Belief,
    cfg: &LethalCfg,
    seed: u64,
    st: &mut LethalStats,
    t0: Instant,
) -> Option<Vec<u16>> {
    let n = cfg.worlds.max(1);
    let mut worlds = Vec::with_capacity(n);
    for i in 0..n as u64 {
        let mut rng = Rng::new(seed ^ i.wrapping_mul(0xA24B_AED4_963E_E407).wrapping_add(0x5EED));
        worlds.push(determinize(root, me, belief, &mut rng).ok()?);
    }
    let mut lines: Vec<Option<Vec<u16>>> = vec![None; n];
    let mut tried = vec![false; n];
    loop {
        // まだ勝ち筋を試していない世界のうち、これまでの手順で勝てない最初の世界で探す
        let support = lethal_support(&worlds, me, &lines);
        if let Some(&(seq, _)) = support.iter().find(|(_, c)| *c == n) {
            return Some(seq.to_vec());
        }
        let next = (0..n).find(|&w| !tried[w] && !wins_any(&worlds[w], me, &lines));
        let w = next?;
        if t0.elapsed().as_millis() as u64 > cfg.ms {
            st.timeouts += 1;
            return None;
        }
        tried[w] = true;
        let mut s = Stats::default();
        let line = find_lethal(&worlds[w], me, cfg.nodes, None, &mut s);
        st.nodes += s.lethal_nodes;
        match line {
            Some(l) => lines[w] = Some(l),
            // どれか 1 つの世界で勝ち筋がなければ、全世界で勝てる手順はない
            None => return None,
        }
    }
}

/// これまでに見つかった手順のどれかで、この世界でも勝てるか。
fn wins_any(world: &Env, me: i64, lines: &[Option<Vec<u16>>]) -> bool {
    lines.iter().flatten().any(|line| {
        let mut e = world.clone();
        for &a in line {
            if done(&e, me) || e.step(a as usize).is_err() {
                break;
            }
        }
        e.core.state.winner() == Some(me)
    })
}
