//! 手の選び方（方策）を先読みに組み込む。
//!
//! 1. 候補の手を、探索の評価値の上位と、方策の点数の上位から選ぶ。
//! 2. 候補ごとに、同じ `worlds` 個の世界（伏せ札と山札の推定）でその手を打ち、続きを両者とも方策
//!    （点数が一番高い手）で `depth` 手番先の始まりまで進めて、形勢を平均する。
//! 3. その平均と探索の評価値を混ぜて、一番高い手を選ぶ。
//!
//! 探索は「相手が形勢判断の一番高い返しをする」と読むのに対し、こちらは学習した打ち方どうしの続きを見る。

use swb_core::env::*;
use swb_core::search::determinize::Belief;
use swb_core::search::eval::EvalPosition;
use swb_core::search::rng::Rng;

use crate::compact::{sample_world, HandCfg};

/// 形勢（n）と手の点数（n×112）を返すコールバック（libfasttoken の ft_policy）。成功で 0。
/// `threads` を 2 以上にするなら、複数のスレッドから同時に呼べること。
pub type PolicyFn = extern "C" fn(ctx: *mut std::ffi::c_void, obs: *const u8, mask: *const u8, n: i32, value: *mut f32, logits: *mut f32) -> i32;

#[derive(Clone, Copy, Debug)]
pub struct RolloutCfg {
    /// 続きを打つ世界の数。0 なら行わない。
    pub worlds: usize,
    /// 何手番先の始まりまで打つか。2 なら自分の次の手番の始まり。
    pub depth: i64,
    /// 候補に入れる、探索の評価値の上位の数。
    pub top_q: usize,
    /// 候補に入れる、方策の点数の上位の数。
    pub top_p: usize,
    /// 探索の評価値を混ぜる割合（0〜1）。
    pub mix: f32,
    /// 手の確率の対数に掛けて評価値に足す重み。続きを打たないときも効く。
    pub prior: f32,
}

impl Default for RolloutCfg {
    fn default() -> Self {
        RolloutCfg { worlds: 0, depth: 2, top_q: 3, top_p: 3, mix: 0.0, prior: 0.0 }
    }
}

#[derive(Clone, Copy)]
pub struct Policy {
    pub f: PolicyFn,
    pub ctx: usize,
}

/// 1 局ぶんの続きで打つ手の数の上限（同じ手番で動き続ける場合の歯止め）。
const MAX_STEPS: usize = 200;

impl Policy {
    fn eval(&self, envs: &mut [&mut Env]) -> Result<(Vec<f32>, Vec<f32>), String> {
        let (n, osz) = (envs.len(), swb_core::obs_v4::OBS_V4_SIZE);
        let (mut obs, mut mask) = (vec![0u8; n * osz], vec![0u8; n * ACTION_SIZE]);
        for (i, e) in envs.iter_mut().enumerate() {
            let me = e.decision_player();
            EvalPosition::new(e, me).encode_policy(&mut obs[i * osz..(i + 1) * osz]).map_err(|e| format!("encode: {e:?}"))?;
            for (a, &b) in e.action_mask().map_err(|e| format!("mask: {e:?}"))?.iter().enumerate() {
                mask[i * ACTION_SIZE + a] = b as u8;
            }
        }
        let (mut v, mut lg) = (vec![0f32; n], vec![0f32; n * ACTION_SIZE]);
        if (self.f)(self.ctx as *mut _, obs.as_ptr(), mask.as_ptr(), n as i32, v.as_mut_ptr(), lg.as_mut_ptr()) != 0 {
            return Err("policy callback failed".into());
        }
        if v.iter().chain(&lg).any(|x| !x.is_finite()) {
            return Err("policy callback returned a non-finite value".into());
        }
        Ok((v, lg))
    }

    /// いまの局面の、手ごとの確率の対数。
    pub fn log_probs(&self, env: &mut Env) -> Result<Vec<f32>, String> {
        let (_, lg) = self.eval(&mut [env])?;
        let top = lg.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let z = lg.iter().map(|x| (x - top).exp()).sum::<f32>().ln() + top;
        Ok(lg.iter().map(|x| x - z).collect())
    }
}

/// 確率の対数の上位 `n` 手（打てない手は除く）。
pub fn best_actions(scores: &[f32], n: usize) -> Vec<u16> {
    let mut o: Vec<usize> = (0..scores.len()).filter(|&a| scores[a] > -1e8).collect();
    o.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    o.into_iter().take(n).map(|a| a as u16).collect()
}

fn play(p: &Policy, root: &Env, me: i64, belief: &Belief, hand: &HandCfg, cands: &[u16], seeds: &[u64], depth: i64) -> Result<Vec<f64>, String> {
    let stop = root.core.turn() + depth;
    let mut sum = vec![0f64; cands.len()];
    let mut live: Vec<(usize, Env)> = vec![];
    for &s in seeds {
        let w = sample_world(root, me, belief, hand, s).map_err(|e| format!("world: {e:?}"))?;
        for (c, &a) in cands.iter().enumerate() {
            let mut e = w.clone();
            e.step(a as usize).map_err(|e| format!("action {a}: {e:?}"))?;
            live.push((c, e));
        }
    }
    for step in 0.. {
        live.retain(|(c, e)| {
            if e.core.terminated() {
                sum[*c] += match e.core.state.winner() {
                    Some(w) if w == me => 1.0,
                    Some(_) => -1.0,
                    None => 0.0,
                };
            }
            !e.core.terminated() && !e.truncated
        });
        if live.is_empty() {
            break;
        }
        let (v, lg) = p.eval(&mut live.iter_mut().map(|x| &mut x.1).collect::<Vec<_>>())?;
        let mut next = Vec::with_capacity(live.len());
        for (i, (c, mut e)) in live.into_iter().enumerate() {
            if e.core.turn() >= stop || step >= MAX_STEPS {
                sum[c] += f64::from(if e.decision_player() == me { v[i] } else { -v[i] });
                continue;
            }
            let a = best_actions(&lg[i * ACTION_SIZE..(i + 1) * ACTION_SIZE], 1);
            let a = *a.first().ok_or("no legal action")? as usize;
            e.step(a).map_err(|e| format!("rollout action {a}: {e:?}"))?;
            next.push((c, e));
        }
        live = next;
    }
    Ok(sum)
}

/// 候補の手ごとの、続きを方策で打ったときの平均の形勢（自分から見た -1〜1）。結果はスレッドの数によらず同じ世界を使う。
#[allow(clippy::too_many_arguments)]
pub fn rollout(p: &Policy, root: &Env, belief: &Belief, hand: &HandCfg, cands: &[u16], worlds: usize, depth: i64, seed: u64, threads: usize) -> Result<Vec<f32>, String> {
    let me = root.decision_player();
    let mut rng = Rng::new(seed);
    let seeds: Vec<u64> = (0..worlds).map(|_| rng.next_u64()).collect();
    let part = worlds.div_ceil(threads.max(1)).max(1);
    let parts: Vec<Result<Vec<f64>, String>> = if part >= worlds {
        vec![play(p, root, me, belief, hand, cands, &seeds, depth)]
    } else {
        std::thread::scope(|s| {
            let hs: Vec<_> = seeds.chunks(part).map(|c| s.spawn(move || play(p, root, me, belief, hand, cands, c, depth))).collect();
            hs.into_iter().map(|h| h.join().unwrap_or_else(|p| std::panic::resume_unwind(p))).collect()
        })
    };
    let mut sum = vec![0f64; cands.len()];
    for r in parts {
        for (s, x) in sum.iter_mut().zip(r?) {
            *s += x;
        }
    }
    Ok(sum.into_iter().map(|s| (s / worlds as f64) as f32).collect())
}
