//! 段階8の追加部品（swb-core への差分）：同じ局面から何度も最後まで打つ、まとめ打ちの部品。
//!
//! 手は呼び出し側（GPU の方策）がまとめて決める。手番の初めごとに `find_lethal` を回し、
//! 倒し切れるならその場で勝ちにする（方策がリーサルを見落としても、結果の数え方が狂わない）。
use super::{require_bundle, Game};
use crate::env::{Env, ACTION_SIZE};
use crate::obs_v4::{encode_v4, OBS_V4_SIZE};
use crate::search::determinize::{determinize, Belief};
use crate::search::plan::{find_lethal, Stats};
use crate::search::rng::Rng;
use crate::state::Phase;
use numpy::{PyReadonlyArray1, PyReadwriteArray1};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use rayon::prelude::*;

/// 相手の体力がこれより多いときはリーサルを調べない（まず届かず、計算の時間だけかかるため）。
const LETHAL_HP: i64 = 12;

struct Slot {
    env: Env,
    tag: i64,
    /// 手番が渡ったところで止めて局面を返す（ターンの終わり方を集めるとき）。
    handoff: bool,
    first_player: i64,
    /// リーサルを調べ終わった手番（ターン番号・手番の人）。
    checked: (i64, i64),
    first_turn: i64,
    steps: usize,
    mask: [bool; ACTION_SIZE],
    done: Option<End>,
}

/// (勝者（-1 は引き分け・打ち切り）, 終わったターンの差, リーサル判定で終わったか, 手番が渡ったか)
#[derive(Clone, Copy)]
struct End {
    winner: i64,
    turns: i64,
    lethal: bool,
    handoff: bool,
    error: bool,
}

type Finished = (i64, i64, i64, bool, bool, Option<Game>);

impl Slot {
    fn end(&mut self, winner: i64, lethal: bool, handoff: bool, error: bool) {
        self.done = Some(End { winner, turns: self.env.core.turn() - self.first_turn, lethal, handoff, error });
    }

    /// 次に方策が決める局面まで進める。合法手が1つだけならそのまま打つ。
    fn advance(&mut self, action: Option<usize>, nodes: usize, max_steps: usize) {
        let mut next = action;
        loop {
            if let Some(a) = next.take() {
                if self.env.step(a).is_err() {
                    return self.end(-1, false, false, true);
                }
                self.steps += 1;
            }
            if self.env.core.terminated() {
                return self.end(self.env.core.state.winner().unwrap_or(-1), false, false, false);
            }
            if self.env.truncated || self.steps > max_steps {
                return self.end(-1, false, false, false);
            }
            let p = self.env.decision_player();
            if self.handoff && p != self.first_player {
                return self.end(-1, false, true, false);
            }
            let key = (self.env.core.turn(), p);
            if nodes > 0 && self.checked != key && self.env.core.state.phase() != Phase::Mulligan {
                self.checked = key;
                let near = self.env.core.p(1 - p).health <= LETHAL_HP;
                if near && find_lethal(&self.env, p, nodes, None, &mut Stats::default()).is_some() {
                    return self.end(p, true, false, false);
                }
            }
            let Ok(mask) = self.env.action_mask() else {
                return self.end(-1, false, false, true);
            };
            self.mask.copy_from_slice(&mask[..]);
            let mut it = self.mask.iter().enumerate().filter(|(_, &b)| b).map(|(i, _)| i);
            match (it.next(), it.next()) {
                (None, _) => return self.end(-1, false, false, true),
                (Some(a), None) => next = Some(a),
                _ => return,
            }
        }
    }
}

#[pyclass(module = "swb_core")]
pub struct Rollouts {
    slots: Vec<Slot>,
    fresh: usize,
    pool: rayon::ThreadPool,
    lethal_nodes: usize,
    max_steps: usize,
}

#[pymethods]
impl Rollouts {
    #[new]
    #[pyo3(signature = (threads=4, lethal_nodes=300, max_steps=1500))]
    fn new(threads: usize, lethal_nodes: usize, max_steps: usize) -> PyResult<Self> {
        require_bundle()?;
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .stack_size(16 << 20)
            .build()
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(Rollouts { slots: vec![], fresh: 0, pool, lethal_nodes, max_steps })
    }

    fn __len__(&self) -> usize {
        self.slots.len()
    }

    /// `game` から打ち始める枠を seeds の数だけ足す。viewer が 0/1 なら、その席から見えない札
    /// （自分の山札の順番・相手の手札と山札）を seed ごとに混ぜ直す。-1 ならそのまま。
    #[pyo3(signature = (game, tag, seeds, viewer=-1, handoff=false))]
    fn add(&mut self, game: &Game, tag: i64, seeds: Vec<u64>, viewer: i64, handoff: bool) -> PyResult<()> {
        for seed in seeds {
            let env = if viewer < 0 {
                game.env.clone()
            } else {
                determinize(&game.env, viewer, &Belief::Oracle, &mut Rng::new(seed)).map_err(|e| PyValueError::new_err(e.to_string()))?
            };
            let first_player = env.decision_player();
            let first_turn = env.core.turn();
            self.slots.push(Slot { env, tag, handoff, first_player, checked: (-1, -1), first_turn, steps: 0, mask: [false; ACTION_SIZE], done: None });
            self.fresh += 1;
        }
        Ok(())
    }

    /// 前回の観察に対する手（足した枠のぶんは要らない）を打ち、終わった枠を返して、残りの観察とマスクを書く。
    /// 戻り値: (残りの枠の数, [(tag, 勝者, ターン差, リーサル, 手番が渡った, 局面)])
    fn step(
        &mut self,
        py: Python<'_>,
        actions: PyReadonlyArray1<'_, i64>,
        mut obs: PyReadwriteArray1<'_, u8>,
        mut mask: PyReadwriteArray1<'_, u8>,
    ) -> PyResult<(usize, Vec<Finished>)> {
        let a = actions.as_slice()?;
        let old = self.slots.len() - self.fresh;
        if a.len() != old {
            return Err(PyValueError::new_err(format!("actions must have length {old}, got {}", a.len())));
        }
        let (o, m) = (obs.as_slice_mut()?, mask.as_slice_mut()?);
        if o.len() < self.slots.len() * OBS_V4_SIZE || m.len() < self.slots.len() * ACTION_SIZE {
            return Err(PyValueError::new_err("obs / mask buffer too small"));
        }
        let (nodes, cap) = (self.lethal_nodes, self.max_steps);
        let (slots, pool) = (&mut self.slots, &self.pool);
        let ended = py.allow_threads(|| {
            pool.install(|| {
                slots.par_iter_mut().enumerate().with_max_len(8).for_each(|(i, s)| {
                    let act = a.get(i).map(|&x| x as usize);
                    let ok = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| s.advance(act, nodes, cap)));
                    if ok.is_err() {
                        s.done = Some(End { winner: -1, turns: 0, lethal: false, handoff: false, error: true });
                    }
                });
                let (mut live, mut ended) = (Vec::with_capacity(slots.len()), vec![]);
                for s in slots.drain(..) {
                    if s.done.is_some() {
                        ended.push(s);
                    } else {
                        live.push(s);
                    }
                }
                *slots = live;
                slots
                    .par_iter_mut()
                    .zip(o.par_chunks_mut(OBS_V4_SIZE))
                    .zip(m.par_chunks_mut(ACTION_SIZE))
                    .with_max_len(16)
                    .try_for_each(|((s, o), m)| {
                        for (x, &b) in m.iter_mut().zip(&s.mask) {
                            *x = b as u8;
                        }
                        let p = s.env.decision_player();
                        encode_v4(&mut s.env, p, o).map_err(|e| e.to_string())
                    })
                    .map(|_| ended)
            })
        });
        self.fresh = 0;
        let ended = ended.map_err(PyRuntimeError::new_err)?;
        let out = ended
            .into_iter()
            .filter_map(|s| {
                let d = s.done?;
                // エラーの枠は勝者 -2 で返す（呼び出し側で数えない）
                let winner = if d.error { -2 } else { d.winner };
                Some((s.tag, winner, d.turns, d.lethal, d.handoff, d.handoff.then_some(Game { env: s.env })))
            })
            .collect();
        Ok((self.slots.len(), out))
    }
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Rollouts>()
}
