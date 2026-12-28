//! 局面を小さく持つ探索。
//!
//! swb-core の探索（`search::teacher::analyze_with`）は、読み終わった局面（葉）を `Env` の複製のまま
//! 全部抱える。1 つ 50〜90KB あり、16 世界・ビーム 64 で 4 万個を超えるので数 GB になる。
//! ここでは同じ探索を、局面の持ち方だけ変えて行う。
//!
//! - 葉は「世界の出発点からの手順（数十バイト）と評価値」だけで持つ。複製は評価に渡したらすぐ捨てる
//!   （評価待ちは `LEAF_BATCH` 個まで）。相手の応手を読む葉だけ、手順をたどって局面を作り直す。
//! - ビームの各段でも、子の局面は親 1 つぶんを採点したら捨て、残すと決まった子だけ作り直す。
//!   同時に持つ複製は 1 世界あたりビーム幅の 2 倍ほどで済む。
//! - 1 つのスレッドは世界を 1 つずつ探索する。メモリのピークは世界数に比例しない（スレッド数には比例する）。
//!
//! 選ぶ手は元の探索と同じになるように書いてある（手書き評価では完全に一致。テストで確かめている）。
//! `lethal_support`・`winning_paths`・`consensus_line`・ビームの選び方は swb-core
//! （MIT、SZBAI contributors / jacklee12312）の非公開関数を写したもの。

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use swb_core::engine::EngineError;
use swb_core::env::*;
use swb_core::search::determinize::{determinize, Belief};
use swb_core::search::eval::{terminal_value, EvalPosition, Evaluator};
use swb_core::search::hash::{public_key, state_key};
use swb_core::search::plan::{done, find_lethal, PlanCfg, SearchFailure, SearchIssue, Stats, NO_ACTION};
use swb_core::search::rng::Rng;
use swb_core::search::teacher::{analyze_with, Analysis, TeacherCfg};
use swb_core::state::Phase;

/// 評価待ちの葉（局面の複製）を同時に持つ上限。
pub const LEAF_BATCH: usize = 256;

/// 相手の応手のさらに先を読む設定。
#[derive(Clone, Copy, Debug)]
pub struct Deeper {
    /// 相手の応手の先を何手番ぶん読むか。0 は元の探索と同じ（自分の手番＋相手の応手）。
    /// 2 なら、相手の応手 → 自分の次の手番 → その次の相手の手番まで読む。
    pub plies: usize,
    /// 先を読むときに、手番ごとに残す読み筋の数（評価値の上位）。
    pub top: usize,
}

impl Default for Deeper {
    fn default() -> Self {
        Deeper { plies: 0, top: 2 }
    }
}

/// リーサル読みの設定。相手の応手を読むときに、相手と次の自分の手番の「倒し切り」を専用の探索で確かめる。
///
/// 応手のビーム（幅 6）は評価値の高い手から残すので、手札を使い切って顔を詰めるような手順を落としやすい。
/// - `opp_nodes`: 相手の手番ごとに、相手がこちらを倒し切れるかを深さ優先で探す予算（0 で行わない）。
///   相手の手札・山札は世界ごとに登録デッキから推定したものなので、世界の平均が「返しで負ける確率」になる
/// - `next_nodes`: 相手の応手のあと、次の自分の手番で倒し切れるかを探す予算（0 で行わない）。
///   相手が倒し切れない世界でだけ調べるので、「返しで死なないなら盤面を無視して次で倒す」が評価に入る
#[derive(Clone, Copy, Debug)]
pub struct RaceCfg {
    pub opp_nodes: usize,
    pub next_nodes: usize,
    /// 次の手番で倒し切れるとき、評価値を勝ちにどれだけ近づけるか（0〜1）。
    pub next_weight: f32,
    /// 1 つの葉につき、次の手番を探索で調べる回数の上限（見つかった手順をなぞるだけのものは数えない）。
    pub next_top: usize,
}

impl Default for RaceCfg {
    fn default() -> Self {
        RaceCfg { opp_nodes: 0, next_nodes: 0, next_weight: 0.5, next_top: 3 }
    }
}

/// 相手の伏せ札の推定のしかた。
///
/// 既定では、相手の登録デッキの残りから一様に引く（swb-core の `determinize` のまま）。
/// - `peek`: 測定専用。本当の相手の手札を使い、両者の山札の順と乱数だけを作り直す。実戦では使えない
///   （AiRENA の局面では相手の手札は仮の札なので意味がない）。相手の手札が完全に読めたときの上限を測るためのもの
/// - `idle`: 相手が使わずに残した PP で出せたはずの札 1 枚につき、その手札のもっともらしさを exp(-idle) 倍にする
/// - `tries`: `idle` を使うとき、1 つの世界につき引く候補の数。重みに比例して 1 つを選ぶ
#[derive(Clone, Copy, Debug)]
pub struct HandCfg {
    pub peek: bool,
    pub idle: f32,
    pub tries: usize,
}

impl Default for HandCfg {
    fn default() -> Self {
        HandCfg { peek: false, idle: 0.0, tries: 16 }
    }
}

/// 相手が残した PP で出せた札が、伏せ札に何枚あるか。
fn idle_cards(world: &Env, opp: i64) -> usize {
    let p = world.core.p(opp);
    p.hand.iter().filter(|h| !h.public_known && h.current_cost() <= p.mana).count()
}

/// 1 つの世界を作る。
pub(crate) fn sample_world(root: &Env, me: i64, belief: &Belief, hand: &HandCfg, seed: u64) -> Result<Env, EngineError> {
    let mut rng = Rng::new(seed);
    let opp = 1 - me;
    if hand.peek {
        let mut w = root.clone();
        rng.shuffle(&mut w.core.pm(me).deck);
        rng.shuffle(&mut w.core.pm(opp).deck);
        w.core.rng.seed(rng.next_u64());
        w.invalidate_decision();
        return Ok(w);
    }
    // 相手がまだ 1 度も手番を終えていなければ、残した PP から分かることはない
    let p = root.core.p(opp);
    if hand.idle <= 0.0 || hand.tries <= 1 || p.turns_started == 0 || p.mana <= 0 {
        return determinize(root, me, belief, &mut rng);
    }
    // 重みつきの貯水池抽出：候補を 1 つずつ引き、重みの割合で入れ替える
    let mut kept: Option<Env> = None;
    let mut total = 0.0f64;
    for _ in 0..hand.tries {
        let w = determinize(root, me, belief, &mut Rng::new(rng.next_u64()))?;
        let weight = (-f64::from(hand.idle) * idle_cards(&w, opp) as f64).exp();
        total += weight;
        let u = (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
        if kept.is_none() || u * total < weight {
            kept = Some(w);
        }
    }
    Ok(kept.expect("at least one candidate"))
}

/// 探索の規模の記録（診断用）。
#[derive(Default, Clone, Copy, Debug)]
pub struct CompactStats {
    /// 読み終わった局面（葉）の数。自分の手番ぶんと相手の応手ぶんの合計。
    pub leaves: u64,
    /// 展開した手の数。
    pub expanded: u64,
    /// 局面数の上限（node_cap）で打ち切られた探索の数。
    pub capped: u64,
    /// 探索の数（世界ごとの自分の手番＋相手の応手）。
    pub searches: u64,
    /// 相手の倒し切りを調べた局面の数。
    pub opp_checks: u64,
    /// そのうち、相手が倒し切れた数。
    pub opp_lethal: u64,
    /// そのうち、応手のビームでは見つかっていなかった数。
    pub opp_missed: u64,
    /// 次の自分の手番を調べた局面の数。
    pub next_checks: u64,
    /// そのうち、自分が倒し切れた数。
    pub next_lethal: u64,
    /// リーサル読みにかかった時間（マイクロ秒）。
    pub race_micros: u64,
}

impl CompactStats {
    fn add(&mut self, o: &CompactStats) {
        self.leaves += o.leaves;
        self.expanded += o.expanded;
        self.capped += o.capped;
        self.searches += o.searches;
        self.opp_checks += o.opp_checks;
        self.opp_lethal += o.opp_lethal;
        self.opp_missed += o.opp_missed;
        self.next_checks += o.next_checks;
        self.next_lethal += o.next_lethal;
        self.race_micros += o.race_micros;
    }
}

fn fail(env: &Env, issue: SearchIssue) -> SearchFailure {
    SearchFailure { turn: env.core.turn(), action: None, issue }
}

fn step_fail(turn: i64, action: u16) -> SearchFailure {
    SearchFailure { turn, action: Some(action), issue: SearchIssue::RejectedLegalAction }
}

fn win_value(root: &Env, ev: &dyn Evaluator) -> Result<f32, SearchFailure> {
    if ev.cancelled() {
        return Err(fail(root, SearchIssue::Cancelled));
    }
    let win = ev.win_value();
    if !win.is_finite() || win <= 0. {
        return Err(fail(root, SearchIssue::InvalidWinValue));
    }
    Ok(win)
}

fn actions(env: &mut Env) -> Result<Vec<u16>, SearchFailure> {
    let mask = env.action_mask().map_err(|_| fail(env, SearchIssue::Mask))?;
    let acts: Vec<u16> = mask.iter().enumerate().filter(|(_, &b)| b).map(|(i, _)| i as u16).collect();
    if acts.is_empty() {
        return Err(fail(env, SearchIssue::NoLegalAction));
    }
    Ok(acts)
}

/// 局面の列を採点する（終局は勝ち負けの値、それ以外は評価関数）。
fn score(nodes: &[(&Env, i64)], ev: &dyn Evaluator, win: f32, leaves: bool, out: &mut Vec<f32>) -> Result<(), SearchFailure> {
    out.clear();
    out.resize(nodes.len(), 0.0);
    let Some(&(root, _)) = nodes.first() else { return Ok(()) };
    let mut items = Vec::with_capacity(nodes.len());
    let mut slots = Vec::with_capacity(nodes.len());
    for (i, (e, me)) in nodes.iter().enumerate() {
        match terminal_value(&e.core, *me, win) {
            Some(v) => out[i] = v,
            None => {
                items.push(EvalPosition::new(e, *me));
                slots.push(i);
            }
        }
    }
    if !items.is_empty() {
        let mut vals = vec![f32::NAN; items.len()];
        ev.eval_positions(&items, &mut vals, leaves);
        if ev.cancelled() {
            return Err(fail(root, SearchIssue::Cancelled));
        }
        for (v, i) in vals.into_iter().zip(slots) {
            if !v.is_finite() {
                return Err(fail(nodes[i].0, SearchIssue::MissingOrNonFiniteValue));
            }
            out[i] = v;
        }
    }
    Ok(())
}

/// 葉の評価をためて、`LEAF_BATCH` 個ごとにまとめて評価関数へ渡す。評価が済んだ複製はその場で捨てる。
struct LeafSink<'a> {
    ev: &'a dyn Evaluator,
    win: f32,
    pending: Vec<(Env, i64, usize)>,
    values: Vec<f32>,
    scratch: Vec<f32>,
}

impl<'a> LeafSink<'a> {
    fn new(ev: &'a dyn Evaluator, win: f32) -> Self {
        Self { ev, win, pending: Vec::with_capacity(LEAF_BATCH), values: vec![], scratch: vec![] }
    }

    /// 葉を預けて、値の置き場所（`values` の添字）を返す。
    fn push(&mut self, env: Env, me: i64) -> Result<usize, SearchFailure> {
        let slot = self.values.len();
        match terminal_value(&env.core, me, self.win) {
            Some(v) => self.values.push(v),
            None => {
                self.values.push(f32::NAN);
                self.pending.push((env, me, slot));
                if self.pending.len() >= LEAF_BATCH {
                    self.flush()?;
                }
            }
        }
        Ok(slot)
    }

    fn flush(&mut self) -> Result<(), SearchFailure> {
        if self.pending.is_empty() {
            return Ok(());
        }
        let nodes: Vec<(&Env, i64)> = self.pending.iter().map(|(e, me, _)| (e, *me)).collect();
        score(&nodes, self.ev, self.win, true, &mut self.scratch)?;
        for ((_, _, slot), v) in self.pending.iter().zip(&self.scratch) {
            self.values[*slot] = *v;
        }
        self.pending.clear();
        Ok(())
    }
}

/// 0..n の仕事を `threads` 本のスレッドで分け、結果を番号順に返す。
///
/// スレッドごとに評価待ちの列（`LeafSink`）を 1 つ持ち、全部終わってから葉の値を `done` で書き戻す。
/// 仕事どうしは独立で、評価関数の値も局面だけで決まるので、結果はスレッドの数によらず同じになる。
/// `threads` が 2 以上なら、評価関数は複数のスレッドから同時に呼ばれる。
fn share<T: Send>(
    n: usize,
    threads: usize,
    ev: &dyn Evaluator,
    win: f32,
    cs: &mut CompactStats,
    job: impl Fn(usize, &mut LeafSink, &mut CompactStats) -> Result<T, SearchFailure> + Sync,
    done: impl Fn(&mut T, &[f32]) + Sync,
) -> Result<Vec<T>, SearchFailure> {
    let next = AtomicUsize::new(0);
    let work = || -> Result<(Vec<(usize, T)>, CompactStats), SearchFailure> {
        let mut sink = LeafSink::new(ev, win);
        let mut st = CompactStats::default();
        let mut out = vec![];
        loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            if i >= n {
                break;
            }
            match job(i, &mut sink, &mut st) {
                Ok(v) => out.push((i, v)),
                Err(e) => {
                    next.store(n, Ordering::Relaxed);
                    return Err(e);
                }
            }
        }
        sink.flush()?;
        for (_, v) in out.iter_mut() {
            done(v, &sink.values);
        }
        Ok((out, st))
    };
    let k = threads.min(n).max(1);
    let parts = if k == 1 {
        vec![work()]
    } else {
        std::thread::scope(|s| {
            let hs: Vec<_> = (1..k).map(|_| s.spawn(&work)).collect();
            let mut v = vec![work()];
            // 途中で落ちたスレッドの panic は、呼び出し元（guarded）まで伝える
            v.extend(hs.into_iter().map(|h| h.join().unwrap_or_else(|p| std::panic::resume_unwind(p))));
            v
        })
    };
    let mut all: Vec<Option<T>> = (0..n).map(|_| None).collect();
    for p in parts {
        let (items, st) = p?;
        cs.add(&st);
        for (i, v) in items {
            all[i] = Some(v);
        }
    }
    Ok(all.into_iter().map(|v| v.expect("every job ran")).collect())
}

/// 葉の値を、評価の済んだ列から書き戻す。
fn fill(leaves: &mut Vec<CLeaf>, values: &[f32]) {
    for l in leaves.iter_mut() {
        l.value = values[l.slot];
    }
}

/// 読み終わった局面。局面そのものは持たず、世界の出発点からの手順で表す。
struct CLeaf {
    first: u16,
    seq: Vec<u16>,
    /// `LeafSink::values` の添字。
    slot: usize,
    value: f32,
    /// 終局なら、探索した側から見た勝ち負けの値。
    terminal: Option<f32>,
    won: bool,
    /// 相手の応手を読める（終局でも打ち切りでもなく、相手の番）。
    reply: bool,
}

struct PNode {
    env: Env,
    first: u16,
    seq: Vec<u16>,
}

fn leaf_of(env: Env, first: u16, seq: Vec<u16>, me: i64, sink: &mut LeafSink) -> Result<CLeaf, SearchFailure> {
    let terminal = terminal_value(&env.core, me, sink.win);
    let won = env.core.state.winner() == Some(me);
    let reply = !env.core.terminated() && !env.truncated && env.decision_player() == 1 - me;
    let slot = sink.push(env, me)?;
    Ok(CLeaf { first, seq, slot, value: f32::NAN, terminal, won, reply })
}

/// ビームに残す子を選ぶ（swb-core の `select` と同じ規則）。`firsts[i]` は子 i の最初の手。
fn select(firsts: &[u16], scores: &[f32], beam: usize, per_root: usize) -> Vec<bool> {
    let n = firsts.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| scores[b].partial_cmp(&scores[a]).unwrap_or(std::cmp::Ordering::Equal));
    let mut keep = vec![false; n];
    let mut per = [0usize; ACTION_SIZE];
    let mut roots = 0usize;
    let mut kept = 0usize;
    for &i in &order {
        let c = &mut per[firsts[i] as usize];
        if *c == 0 && per_root > 0 {
            roots += 1;
        }
        if *c < per_root {
            *c += 1;
            keep[i] = true;
            kept += 1;
        }
    }
    for &i in &order {
        if kept >= beam.max(roots.saturating_mul(per_root)) {
            break;
        }
        if !keep[i] {
            keep[i] = true;
            kept += 1;
        }
    }
    keep
}

/// 手番が変わるか終局した局面を葉にする（元の探索の `close`）。
fn close(mut node: PNode, me: i64, sink: &mut LeafSink, leaves: &mut Vec<CLeaf>) -> Result<(), SearchFailure> {
    if actions(&mut node.env)?.contains(&(END_TURN as u16)) {
        let turn = node.env.core.turn();
        node.env.step(END_TURN).map_err(|_| step_fail(turn, END_TURN as u16))?;
        if node.first == NO_ACTION {
            node.first = END_TURN as u16;
        }
        node.seq.push(END_TURN as u16);
    }
    if node.first != NO_ACTION {
        leaves.push(leaf_of(node.env, node.first, node.seq, me, sink)?);
    }
    Ok(())
}

/// 1 つの世界で `me` の手番を最後までビーム探索する（swb-core の `try_plan_many` の 1 世界ぶんと同じ結果）。
/// 葉の値は `sink.flush()` のあとで `sink.values[leaf.slot]` に入る。
fn plan(
    root: &Env,
    me: i64,
    ev: &dyn Evaluator,
    cfg: &PlanCfg,
    forbidden: &HashSet<u64>,
    sink: &mut LeafSink,
    cs: &mut CompactStats,
) -> Result<Vec<CLeaf>, SearchFailure> {
    struct Cand {
        parent: usize,
        action: u16,
        first: u16,
    }
    let win = sink.win;
    let mut frontier = vec![PNode { env: root.clone(), first: NO_ACTION, seq: vec![] }];
    let mut leaves: Vec<CLeaf> = vec![];
    let mut seen: HashSet<u64> = HashSet::new();
    let mut expanded = 0usize;
    let mut open = true;
    let mut batch: Vec<Env> = vec![];
    let mut part: Vec<f32> = vec![];
    cs.searches += 1;
    for _depth in 0..cfg.max_depth {
        if ev.cancelled() {
            return Err(fail(root, SearchIssue::Cancelled));
        }
        if !open || frontier.is_empty() {
            break;
        }
        let mut cands: Vec<Cand> = vec![];
        let mut scores: Vec<f32> = vec![];
        for (pi, node) in frontier.iter_mut().enumerate() {
            batch.clear();
            for a in actions(&mut node.env)? {
                if node.first == NO_ACTION && cfg.root_only.as_ref().is_some_and(|keep| !keep.contains(&a)) {
                    continue;
                }
                expanded += 1;
                let (child, _) = node.env.fork_step(a as usize).map_err(|_| step_fail(node.env.core.turn(), a))?;
                let first = if node.first == NO_ACTION { a } else { node.first };
                if !forbidden.is_empty() && forbidden.contains(&public_key(&child, me)) {
                    continue;
                }
                let complete = done(&child, me);
                if !complete && !seen.insert(state_key(&child) ^ (first as u64).wrapping_mul(0x9E37_79B9)) {
                    continue;
                }
                if complete {
                    let mut seq = Vec::with_capacity(node.seq.len() + 1);
                    seq.extend_from_slice(&node.seq);
                    seq.push(a);
                    leaves.push(leaf_of(child, first, seq, me, sink)?);
                } else {
                    batch.push(child);
                    cands.push(Cand { parent: pi, action: a, first });
                }
            }
            // この親の子を採点したら、複製は捨てる
            if !batch.is_empty() {
                let nodes: Vec<(&Env, i64)> = batch.iter().map(|e| (e, me)).collect();
                score(&nodes, ev, win, false, &mut part)?;
                scores.extend_from_slice(&part);
            }
        }
        batch.clear();
        if cands.is_empty() || expanded >= cfg.node_cap {
            open = false;
            if !cands.is_empty() {
                cs.capped += 1;
            }
        }
        let child_of = |frontier: &mut Vec<PNode>, c: &Cand| -> Result<PNode, SearchFailure> {
            let p = &mut frontier[c.parent];
            let (env, _) = p.env.fork_step(c.action as usize).map_err(|_| step_fail(p.env.core.turn(), c.action))?;
            let mut seq = Vec::with_capacity(p.seq.len() + 1);
            seq.extend_from_slice(&p.seq);
            seq.push(c.action);
            Ok(PNode { env, first: c.first, seq })
        };
        if open {
            let firsts: Vec<u16> = cands.iter().map(|c| c.first).collect();
            let keep = select(&firsts, &scores, cfg.beam, cfg.per_root);
            let mut next = Vec::with_capacity(cfg.beam + 8);
            for (c, _) in cands.iter().zip(&keep).filter(|(_, k)| **k) {
                next.push(child_of(&mut frontier, c)?);
            }
            frontier = next;
        } else {
            // 打ち切り：残った子はすべてターン終了して葉にする（1 つずつ作っては捨てる）
            for c in &cands {
                let node = child_of(&mut frontier, c)?;
                close(node, me, sink, &mut leaves)?;
            }
            frontier.clear();
        }
    }
    for node in frontier {
        close(node, me, sink, &mut leaves)?;
    }
    cs.expanded += expanded as u64;
    cs.leaves += leaves.len() as u64;
    Ok(leaves)
}

fn paid_evolution(env: &Env, me: i64, action: u16) -> bool {
    let a = action as usize;
    (SUPER_EVOLVE_OFFSET..USE_EXTRA_PP).contains(&a)
        || ((EVOLVE_OFFSET..CHOICE_OFFSET).contains(&a)
            && env.core.p(me).board.get(a - EVOLVE_OFFSET).is_some_and(|b| b.as_unit().is_some()))
}

pub(crate) fn lethal_support<'a>(worlds: &[Env], me: i64, lines: &'a [Option<Vec<u16>>]) -> Vec<(&'a [u16], usize)> {
    let mut witnesses = Vec::new();
    let mut checked = HashSet::new();
    for line in lines.iter().filter_map(Option::as_deref) {
        let shorter = (line.len() > 1 && paid_evolution(&worlds[0], me, line[0])).then(|| &line[1..]);
        for proposal in shorter.into_iter().chain(std::iter::once(line)) {
            if !checked.insert(proposal) {
                continue;
            }
            let mut count = 0;
            for (root, known) in worlds.iter().zip(lines) {
                if known.as_deref() == Some(proposal) {
                    count += 1;
                    continue;
                }
                let mut e = root.clone();
                for &action in proposal {
                    if done(&e, me) || e.step(action as usize).is_err() {
                        break;
                    }
                }
                count += (e.core.state.winner() == Some(me)) as usize;
            }
            if count > 0 {
                witnesses.push((proposal, count));
            }
        }
        if witnesses.iter().any(|&(_, n)| n == worlds.len()) {
            break;
        }
    }
    witnesses
}

fn winning_paths<'a>(worlds: &[Env], me: i64, proposals: impl IntoIterator<Item = &'a [u16]>) -> BTreeMap<u16, Vec<Vec<u16>>> {
    let mut by_first: BTreeMap<u16, Vec<&[u16]>> = BTreeMap::new();
    for seq in proposals {
        if let Some(&first) = seq.first() {
            let group = by_first.entry(first).or_default();
            if !group.contains(&seq) {
                group.push(seq);
            }
        }
    }
    let mut paths = BTreeMap::new();
    if by_first.is_empty() {
        return paths;
    }
    let roots: Vec<_> = worlds.iter().enumerate().collect();
    for (first, lines) in by_first {
        let mut result = vec![vec![]; worlds.len()];
        if choose(&roots, me, &lines, &mut result) > 0 {
            for seq in &mut result {
                seq.reverse();
            }
            paths.insert(first, result);
        }
    }
    paths
}

fn choose(roots: &[(usize, &Env)], me: i64, lines: &[&[u16]], result: &mut [Vec<u16>]) -> usize {
    let mut moves: BTreeMap<u16, Vec<&[u16]>> = BTreeMap::new();
    for line in lines {
        if let Some((&a, tail)) = line.split_first() {
            let next = moves.entry(a).or_default();
            if !tail.is_empty() {
                next.push(tail);
            }
        }
    }
    let mut best = 0;
    'candidate: for (action, tails) in moves {
        let mut branches: BTreeMap<u64, Vec<(usize, Env)>> = BTreeMap::new();
        let mut wins = 0;
        for (j, &(_, root)) in roots.iter().enumerate() {
            let mut next = root.clone();
            if done(&next, me) || next.step(action as usize).is_err() {
                continue 'candidate;
            }
            if next.core.state.winner() == Some(me) {
                wins += 1;
            } else if !tails.is_empty() && !done(&next, me) {
                branches.entry(public_key(&next, me)).or_default().push((j, next));
            }
        }
        let mut paths = vec![vec![]; roots.len()];
        for branch in branches.values() {
            let group: Vec<_> = branch.iter().map(|(i, e)| (*i, e)).collect();
            wins += choose(&group, me, &tails, &mut paths);
        }
        if wins > best {
            best = wins;
            for (&(slot, _), mut suffix) in roots.iter().zip(paths) {
                suffix.push(action);
                result[slot] = suffix;
            }
            if wins == roots.len() {
                break;
            }
        }
    }
    best
}

/// `x` の手番を最後まで読んだときの、`x` から見た最良の値。葉が 1 つもなければ None。
///
/// `plies` が 0 なら葉の評価値の最大。1 以上なら、評価値の上位 `top` 個の葉について
/// 相手の手番を同じように読み（`plies - 1`）、その結果（符号を反転）の最大を返す。
/// 葉は手順だけで持っているので、先を読む葉だけ局面を作り直す。
fn deep_value(
    root: &Env,
    x: i64,
    ev: &dyn Evaluator,
    cfg: &PlanCfg,
    win: f32,
    plies: usize,
    top: usize,
    cs: &mut CompactStats,
) -> Result<Option<f32>, SearchFailure> {
    let none = HashSet::new();
    let mut sink = LeafSink::new(ev, win);
    let leaves = plan(root, x, ev, cfg, &none, &mut sink, cs)?;
    sink.flush()?;
    let values = std::mem::take(&mut sink.values);
    drop(sink);
    if leaves.is_empty() {
        return Ok(None);
    }
    let mut order: Vec<usize> = (0..leaves.len()).collect();
    order.sort_by(|&a, &b| {
        values[leaves[b].slot].partial_cmp(&values[leaves[a].slot]).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b))
    });
    if plies == 0 {
        return Ok(Some(values[leaves[order[0]].slot]));
    }
    let mut best: Option<f32> = None;
    let mut taken = 0usize;
    let mut seen: HashSet<u64> = HashSet::new();
    for &i in &order {
        if taken >= top.max(1) {
            break;
        }
        let l = &leaves[i];
        let stat = values[l.slot];
        let v = if let Some(t) = l.terminal {
            t
        } else if l.reply {
            let env = replay(root, &l.seq)?;
            // 手順の前後だけ違う同じ局面は 1 回だけ読む
            if !seen.insert(state_key(&env)) {
                continue;
            }
            deep_value(&env, 1 - x, ev, cfg, win, plies - 1, top, cs)?.map_or(stat, |o| -o)
        } else {
            stat
        };
        taken += 1;
        best = Some(best.map_or(v, |b| b.max(v)));
    }
    Ok(best)
}

struct WorldResult {
    q: HashMap<u16, f32>,
    lethal: bool,
    lines: HashMap<u16, Vec<u16>>,
}

fn consensus_line(results: &[WorldResult], action: u16) -> Vec<u16> {
    let lines: Vec<&Vec<u16>> = results.iter().filter_map(|r| r.lines.get(&action)).collect();
    let mut prefix = vec![action];
    if lines.is_empty() {
        return prefix;
    }
    let need = (2 * results.len()).div_ceil(3);
    loop {
        let k = prefix.len();
        let mut counts: HashMap<u16, usize> = HashMap::new();
        for l in &lines {
            if l.len() > k && l[..k] == prefix[..] {
                *counts.entry(l[k]).or_default() += 1;
            }
        }
        match counts.into_iter().max_by_key(|&(a, n)| (n, std::cmp::Reverse(a))) {
            Some((a, n)) if n >= need => prefix.push(a),
            _ => break,
        }
    }
    prefix
}

/// 世界の出発点から手順をたどって局面を作り直す。
fn replay(root: &Env, seq: &[u16]) -> Result<Env, SearchFailure> {
    let mut env = root.clone();
    for &a in seq {
        let turn = env.core.turn();
        env.step(a as usize).map_err(|_| step_fail(turn, a))?;
    }
    Ok(env)
}

/// `x` がこの手番で相手リーダーを倒し切る手順。
fn kill_line(env: &Env, x: i64, nodes: usize, stats: &mut Stats) -> Result<Option<Vec<u16>>, SearchFailure> {
    let mut st = Stats::default();
    let line = find_lethal(env, x, nodes, None, &mut st);
    let err = st.first_error.take();
    stats.add(&st);
    err.map_or(Ok(line), Err)
}

/// 手順をなぞって `x` が勝てるか。打てない手があればそこで終わる。
fn line_wins(env: &Env, x: i64, line: &[u16]) -> bool {
    let mut e = env.clone();
    for &a in line {
        if done(&e, x) || e.step(a as usize).is_err() {
            break;
        }
    }
    e.core.state.winner() == Some(x)
}

/// 相手の応手のあとの `me` から見た値。相手は、次の `me` の手番で倒し切られることも踏まえて一番良い応手を選ぶ。
///
/// 相手にとって良い応手から順に、次の手番で `me` が倒し切れるかを調べる。倒し切れるならその応手の値を
/// `next_weight` だけ勝ちに近づけて選び直し、倒し切れない応手が一番になったところで決める。
/// 応手どうしは似た局面が多いので、前の応手で見つかった手順をなぞって済むものは探し直さない。
#[allow(clippy::too_many_arguments)]
fn after_reply(
    world: &Env,
    seq: &[u16],
    replies: &[CLeaf],
    values: &[f32],
    me: i64,
    win: f32,
    race: &RaceCfg,
    stats: &mut Stats,
    cs: &mut CompactStats,
) -> Result<Option<f32>, SearchFailure> {
    if replies.is_empty() {
        return Ok(None);
    }
    // me から見た値。相手は小さいものを選ぶ
    let mut order: Vec<(f32, usize)> = replies.iter().enumerate().map(|(i, l)| (-values[l.slot], i)).collect();
    order.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal).then(a.1.cmp(&b.1)));
    let start = replay(world, seq)?;
    let mut known: HashMap<u64, bool> = HashMap::new();
    let mut lines: Vec<Vec<u16>> = vec![];
    let mut best = f32::INFINITY;
    let mut checks = 0usize;
    for (v, i) in order {
        if v >= best {
            break;
        }
        let l = &replies[i];
        if !l.reply {
            best = v;
            break;
        }
        let env = replay(&start, &l.seq)?;
        let key = state_key(&env);
        let kill = match known.get(&key) {
            Some(&k) => k,
            None => {
                let mut k = lines.iter().any(|line| line_wins(&env, me, line));
                if !k && checks < race.next_top {
                    checks += 1;
                    if let Some(line) = kill_line(&env, me, race.next_nodes, stats)? {
                        lines.push(line);
                        k = true;
                    }
                }
                cs.next_checks += 1;
                cs.next_lethal += k as u64;
                known.insert(key, k);
                k
            }
        };
        if !kill {
            best = v;
            break;
        }
        best = best.min(v + race.next_weight * (win - v));
    }
    Ok(Some(best))
}

fn worlds_values(
    root: &Env,
    cfg: &TeacherCfg,
    belief: &Belief,
    ev: &dyn Evaluator,
    seeds: &[u64],
    forbidden: &HashSet<u64>,
    stats: &mut Stats,
    cs: &mut CompactStats,
    deeper: Deeper,
    race: RaceCfg,
    hand: HandCfg,
) -> Result<(Vec<WorldResult>, bool), SearchFailure> {
    let win = win_value(root, ev)?;
    let me = root.decision_player();
    let worlds = seeds
        .iter()
        .map(|&s| sample_world(root, me, belief, &hand, s))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| fail(root, SearchIssue::InvalidWorld))?;
    let burst = cfg.burst.as_deref();
    let threads = cfg.threads.max(1);
    let mut lethal: Vec<Option<Vec<u16>>> = Vec::with_capacity(worlds.len());
    let found = share(
        worlds.len(),
        threads,
        ev,
        win,
        cs,
        |i, _, _| {
            let mut st = Stats::default();
            Ok((find_lethal(&worlds[i], me, cfg.lethal_budget, burst, &mut st), st))
        },
        |_, _| {},
    )?;
    for (line, st) in found {
        lethal.push(line);
        stats.add(&st);
    }
    if let Some(e) = stats.first_error {
        return Err(e);
    }
    let support = lethal_support(&worlds, me, &lethal);
    if let Some(&(seq, _)) = support.iter().find(|(_, n)| *n == worlds.len()) {
        let out = worlds
            .iter()
            .map(|_| WorldResult {
                q: HashMap::from([(seq[0], win)]),
                lethal: true,
                lines: HashMap::from([(seq[0], seq.to_vec())]),
            })
            .collect();
        return Ok((out, true));
    }

    // 自分の手番：世界ごとに探索し、葉は手順と値だけ残す（1 スレッドが同時に持つのは 1 世界）
    let own = |forbidden: &HashSet<u64>, cs: &mut CompactStats| {
        share(worlds.len(), threads, ev, win, cs, |i, sink, st| plan(&worlds[i], me, ev, &cfg.plan, forbidden, sink, st), |l, v| fill(l, v))
    };
    let mut leaves: Vec<Vec<CLeaf>> = own(forbidden, cs)?;
    if !forbidden.is_empty() && !leaves.is_empty() && leaves.iter().all(|l| l.is_empty()) {
        leaves = own(&HashSet::new(), cs)?;
    }
    let mut sink = LeafSink::new(ev, win);

    // 勝ち筋の突き合わせ（元の `reconcile_wins`）
    {
        let mut proposals: Vec<Vec<u16>> = support.iter().map(|&(seq, _)| seq.to_vec()).collect();
        for group in leaves.iter() {
            let mut found = HashSet::new();
            for l in group {
                if l.won && found.insert(l.first) {
                    proposals.push(l.seq.clone());
                }
            }
        }
        let paths = winning_paths(&worlds, me, proposals.iter().map(|p| p.as_slice()));
        for (a, routes) in paths {
            for (i, path) in routes.into_iter().enumerate() {
                let group = &mut leaves[i];
                group.retain(|l| l.first != a || l.seq.starts_with(&path));
                if group.iter().any(|l| l.first == a) {
                    continue;
                }
                let mut env = worlds[i].clone();
                if path.iter().all(|&step| env.step(step as usize).is_ok()) {
                    group.push(leaf_of(env, a, path, me, &mut sink)?);
                }
            }
        }
    }
    sink.flush()?;
    // 突き合わせで足した葉だけ、まだ値が入っていない
    for l in leaves.iter_mut().flatten().filter(|l| l.value.is_nan()) {
        l.value = sink.values[l.slot];
    }
    drop(sink);

    struct Ranked {
        by_first: HashMap<u16, Vec<usize>>,
        ranked: Vec<(u16, f32)>,
    }
    let mut ranks = vec![];
    let mut cands: Vec<(usize, u16, usize)> = vec![];
    for (w, ls) in leaves.iter().enumerate() {
        let mut by_first: HashMap<u16, Vec<usize>> = HashMap::new();
        for (i, l) in ls.iter().enumerate() {
            by_first.entry(l.first).or_default().push(i);
        }
        for v in by_first.values_mut() {
            v.sort_by(|&a, &b| ls[b].value.partial_cmp(&ls[a].value).unwrap_or(std::cmp::Ordering::Equal));
        }
        let mut ranked: Vec<(u16, f32)> = by_first.iter().map(|(&a, v)| (a, ls[v[0]].value)).collect();
        ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal).then(a.0.cmp(&b.0)));
        if cfg.reply {
            let mut budget = cfg.reply_cap;
            'outer: for round in 0..cfg.reply_per_first {
                for &(a, _) in ranked.iter().take(cfg.reply_firsts) {
                    if budget == 0 {
                        break 'outer;
                    }
                    if let Some(&i) = by_first[&a].get(round) {
                        budget -= 1;
                        cands.push((w, a, i));
                    }
                }
            }
        }
        ranks.push(Ranked { by_first, ranked });
    }

    // 相手の応手：読む葉だけ局面を作り直し、1 つずつ探索する
    let opp = 1 - me;
    let needs: Vec<usize> = (0..cands.len()).filter(|&k| leaves[cands[k].0][cands[k].2].reply).collect();
    let mut reply_of: HashMap<usize, f32> = HashMap::new();
    if !needs.is_empty() && deeper.plies > 0 {
        for &k in &needs {
            let (w, _, i) = cands[k];
            let env = replay(&worlds[w], &leaves[w][i].seq)?;
            if let Some(best) = deep_value(&env, opp, ev, &cfg.reply_plan, win, deeper.plies, deeper.top, cs)? {
                reply_of.insert(k, -best);
            }
        }
    } else if !needs.is_empty() && race.opp_nodes == 0 && race.next_nodes == 0 {
        let none = HashSet::new();
        let best = share(
            needs.len(),
            threads,
            ev,
            win,
            cs,
            |j, sink, st| {
                let (w, _, i) = cands[needs[j]];
                let env = replay(&worlds[w], &leaves[w][i].seq)?;
                plan(&env, opp, ev, &cfg.reply_plan, &none, sink, st)
            },
            |l, v| fill(l, v),
        )?;
        for (rl, &k) in best.iter().zip(&needs) {
            if let Some(b) = rl.iter().map(|l| l.value).fold(None, |m: Option<f32>, x| Some(m.map_or(x, |m| m.max(x)))) {
                reply_of.insert(k, -b);
            }
        }
    } else if !needs.is_empty() {
        let mut sink = LeafSink::new(ev, win);
        let mut slots: Vec<Vec<usize>> = Vec::with_capacity(needs.len());
        // 次の手番のリーサルを調べるときだけ、応手の手順も残す
        let mut replies: Vec<Vec<CLeaf>> = vec![];
        let none = HashSet::new();
        for &k in &needs {
            let (w, _, i) = cands[k];
            let env = replay(&worlds[w], &leaves[w][i].seq)?;
            let rl = plan(&env, opp, ev, &cfg.reply_plan, &none, &mut sink, cs)?;
            slots.push(rl.iter().map(|l| l.slot).collect());
            if race.opp_nodes > 0 {
                let t0 = Instant::now();
                cs.opp_checks += 1;
                let seen = rl.iter().any(|l| l.won);
                if seen || kill_line(&env, opp, race.opp_nodes, stats)?.is_some() {
                    cs.opp_lethal += 1;
                    cs.opp_missed += !seen as u64;
                    reply_of.insert(k, -win);
                }
                cs.race_micros += t0.elapsed().as_micros() as u64;
            }
            if race.next_nodes > 0 {
                replies.push(rl);
            }
        }
        sink.flush()?;
        for (j, &k) in needs.iter().enumerate() {
            if reply_of.contains_key(&k) {
                continue;
            }
            if race.next_nodes > 0 {
                let (w, _, i) = cands[k];
                let t0 = Instant::now();
                let v = after_reply(&worlds[w], &leaves[w][i].seq, &replies[j], &sink.values, me, win, &race, stats, cs)?;
                cs.race_micros += t0.elapsed().as_micros() as u64;
                if let Some(v) = v {
                    reply_of.insert(k, v);
                }
                continue;
            }
            if let Some(best) =
                slots[j].iter().map(|&s| sink.values[s]).fold(None, |m: Option<f32>, x| Some(m.map_or(x, |m| m.max(x))))
            {
                reply_of.insert(k, -best);
            }
        }
    }

    let mut out = vec![];
    for (w, r) in ranks.iter().enumerate() {
        let ls = &leaves[w];
        let mut lines: HashMap<u16, Vec<u16>> = r.by_first.iter().map(|(&a, v)| (a, ls[v[0]].seq.clone())).collect();
        let mut q: HashMap<u16, f32> = r.ranked.iter().cloned().collect();
        if cfg.reply {
            let mut drops = vec![];
            let mut replied: HashMap<u16, f32> = HashMap::new();
            for (k, &(cw, a, i)) in cands.iter().enumerate() {
                if cw != w {
                    continue;
                }
                let leaf = &ls[i];
                let rv = leaf.terminal.unwrap_or_else(|| {
                    let r = *reply_of.get(&k).unwrap_or(&leaf.value);
                    cfg.reply_weight * r + (1.0 - cfg.reply_weight) * leaf.value
                });
                drops.push(leaf.value - rv);
                let e = replied.entry(a).or_insert(f32::NEG_INFINITY);
                if rv > *e {
                    *e = rv;
                    lines.insert(a, leaf.seq.clone());
                }
            }
            let mean_drop = if drops.is_empty() { 0.0 } else { (drops.iter().sum::<f32>() / drops.len() as f32).max(0.0) };
            for &(a, v) in &r.ranked {
                q.insert(a, *replied.get(&a).unwrap_or(&(v - mean_drop)));
            }
        }
        if q.values().any(|v| !v.is_finite()) {
            return Err(fail(root, SearchIssue::NonFiniteScore));
        }
        out.push(WorldResult { q, lethal: lethal[w].is_some(), lines });
    }
    Ok((out, false))
}

fn abort(mut out: Analysis, cause: SearchFailure) -> Analysis {
    if out.stats.first_error.is_none() {
        out.stats.errors += 1;
        out.stats.first_error = Some(cause);
    }
    Analysis { action: NO_ACTION, stats: out.stats, ..Analysis::default() }
}

/// `analyze_with` と同じ探索を、局面を小さく持って行う。
///
/// 方策による絞り込み（prior_k・step_prior_k）と leaf_top は扱わないので、
/// それらが指定されているときは元の探索に任せる。
pub fn analyze_compact(
    env: &mut Env,
    cfg: &TeacherCfg,
    belief: &Belief,
    ev: &dyn Evaluator,
    seed: u64,
    visited: &HashSet<u64>,
    cs: &mut CompactStats,
    deeper: Deeper,
    race: RaceCfg,
    hand: HandCfg,
) -> Analysis {
    let unsupported = cfg.prior_k > 0
        || cfg.plan.step_prior_k > 0
        || cfg.reply_plan.step_prior_k > 0
        || cfg.plan.leaf_top > 0
        || cfg.reply_plan.leaf_top > 0
        || matches!(belief, Belief::Cheat);
    // 探索の要らない局面（終局、合法手が 1 つ以下、マリガン）と失敗の扱いは元の実装のまま
    let trivial = env.truncated
        || env.core.terminated()
        || ev.cancelled()
        || env.core.state.phase() == Phase::Mulligan
        || env.action_mask().map_or(true, |m| m.iter().filter(|&&b| b).count() <= 1)
        || !cfg.reply_weight.is_finite();
    if unsupported || trivial {
        return analyze_with(env, cfg, belief, ev, seed, visited);
    }
    let started = Instant::now();
    let mut out = Analysis { action: NO_ACTION, ..Analysis::default() };
    let acts = match actions(env) {
        Ok(a) => a,
        Err(e) => return abort(out, e),
    };
    let win = match win_value(env, ev) {
        Ok(v) => v,
        Err(e) => return abort(out, e),
    };
    let worlds = cfg.worlds.max(1);
    let mut seeder = Rng::new(seed);
    let seeds: Vec<u64> = (0..worlds).map(|_| seeder.next_u64()).collect();
    let root: &Env = env;
    let (results, all_lethal) = match worlds_values(root, cfg, belief, ev, &seeds, visited, &mut out.stats, cs, deeper, race, hand) {
        Ok(r) => r,
        Err(e) => return abort(out, e),
    };
    if ev.cancelled() {
        return abort(out, fail(root, SearchIssue::Cancelled));
    }
    let mut sum: HashMap<u16, (f32, usize)> = HashMap::new();
    for r in &results {
        out.lethal_worlds += r.lethal as usize;
        if r.q.is_empty() {
            continue;
        }
        let floor = if all_lethal { -win } else { r.q.values().cloned().fold(f32::INFINITY, f32::min) };
        for &a in &acts {
            let v = *r.q.get(&a).unwrap_or(&floor);
            let e = sum.entry(a).or_insert((0.0, 0));
            e.0 += v;
            e.1 += 1;
        }
    }
    out.all_lethal = all_lethal && !results.is_empty();
    let seen_any: HashSet<u16> = results.iter().flat_map(|r| r.q.keys().cloned()).collect();
    let mut q: Vec<(u16, f32)> =
        acts.iter().filter(|a| seen_any.contains(a)).filter_map(|a| sum.get(a).map(|(s, n)| (*a, s / *n as f32))).collect();
    if q.iter().any(|(_, v)| !v.is_finite()) {
        return abort(out, fail(root, SearchIssue::NonFiniteScore));
    }
    q.sort_by_key(|(a, _)| *a);
    let best = q.iter().cloned().fold(None, |m: Option<(u16, f32)>, x| match m {
        Some(b) if b.1 >= x.1 => Some(b),
        _ => Some(x),
    });
    out.action = best.map_or(acts[0], |b| b.0);
    out.q = q;
    out.worlds = worlds;
    out.line = consensus_line(&results, out.action);
    out.micros = started.elapsed().as_micros() as u64;
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use swb_core::search::eval::{Heuristic, Weights};
    use swb_core::search::scenario::{build, ScenarioSpec};

    /// me はナイトメア、相手はエルフ。どちらも手札なし、盤面はバニラ。
    fn position(me_hp: i64, opp_hp: i64, mine: serde_json::Value, theirs: serde_json::Value) -> Env {
        if !swb_core::bundle::is_loaded() {
            // ほかのテストと同時に読んだときは、先に読んだほうが残る
            let _ = swb_core::bundle::load_bundle(concat!(env!("CARGO_MANIFEST_DIR"), "/../../data/swb_bundle.json"));
        }
        let spec: ScenarioSpec = serde_json::from_value(json!({
            "turn": 9,
            "me": {"class_id": 5, "hp": me_hp, "pp": 0, "max_pp": 5, "board": mine},
            "opp": {"class_id": 1, "hp": opp_hp, "pp": 0, "max_pp": 4, "board": theirs},
        }))
        .unwrap();
        build(&spec).unwrap()
    }

    fn search(env: &mut Env, race: RaceCfg) -> (Analysis, CompactStats) {
        let vanilla = env.core.p(1).deck[0].card;
        let belief = Belief::Pool(HashMap::from([(1, vec![vanilla; 40])]));
        let plan = PlanCfg {
            beam: 16, per_root: 2, max_depth: 40, node_cap: 20000, root_only: None, leaf_top: 0, leaf_by_first: true, step_prior_k: 0,
        };
        let cfg = TeacherCfg {
            worlds: 2,
            reply_plan: PlanCfg { beam: 6, per_root: 1, leaf_by_first: false, ..plan.clone() },
            plan,
            reply: true,
            reply_firsts: 6,
            reply_per_first: 3,
            reply_cap: 14,
            lethal_budget: 3000,
            threads: 1,
            mulligan_keep_cost: 3,
            burst: None,
            pool: swb_core::search::teacher::make_pool(1),
            reuse_lines: true,
            prior_k: 0,
            reply_weight: 1.0,
        };
        let ev = Heuristic { w: Weights::default() };
        let mut cs = CompactStats::default();
        let out = analyze_compact(env, &cfg, &belief, &ev, 7, &HashSet::new(), &mut cs, Deeper::default(), race, HandCfg::default());
        assert!(out.error().is_none(), "{:?}", out.error());
        (out, cs)
    }

    fn face() -> u16 {
        ATTACK_OFFSET as u16
    }

    fn q(a: &Analysis, action: u16) -> f32 {
        a.q.iter().find(|x| x.0 == action).unwrap().1
    }

    const RACE: RaceCfg = RaceCfg { opp_nodes: 500, next_nodes: 500, next_weight: 0.5, next_top: 3 };

    #[test]
    fn kill_line_sees_ward() {
        let unit = json!([{"atk": 5, "hp": 5}]);
        let mut open = position(5, 20, json!([]), unit.clone());
        open.step(END_TURN).unwrap();
        let mut ward = position(5, 20, json!([{"atk": 1, "hp": 9, "kw": ["守护"]}]), unit);
        ward.step(END_TURN).unwrap();
        let mut st = Stats::default();
        assert!(kill_line(&open, 1, 500, &mut st).unwrap().is_some());
        assert!(kill_line(&ward, 1, 500, &mut st).unwrap().is_none());
    }

    /// 返しで死なないなら、次の手番で倒し切れる「顔」の評価が上がる。
    #[test]
    fn next_turn_lethal_raises_face_when_safe() {
        let mine = json!([{"atk": 6, "hp": 9}, {"atk": 6, "hp": 9}]);
        let theirs = json!([{"atk": 2, "hp": 6}]);
        let (base, _) = search(&mut position(20, 20, mine.clone(), theirs.clone()), RaceCfg::default());
        let (race, cs) = search(&mut position(20, 20, mine, theirs), RACE);
        assert_eq!(cs.opp_lethal, 0);
        assert!(cs.next_lethal > 0);
        assert!(q(&race, face()) > q(&base, face()) + 0.05, "{} {}", q(&race, face()), q(&base, face()));
        assert!(race.q.iter().all(|x| x.1 <= 1.0));
    }

    /// 返しで死ぬなら、次の手番で倒し切れる形でも顔には行かず、相手のフォロワーを倒す。
    #[test]
    fn defends_when_opponent_has_lethal() {
        let (race, cs) = search(
            &mut position(4, 20, json!([{"atk": 6, "hp": 9}]), json!([{"atk": 4, "hp": 6}])),
            RACE,
        );
        assert!(cs.opp_lethal > 0);
        assert_eq!(race.action, face() + 1);
        assert!(q(&race, END_TURN as u16) < q(&race, race.action));
    }
}
