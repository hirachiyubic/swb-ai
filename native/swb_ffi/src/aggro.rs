//! 顔を詰める方針（アグロ）の加点。評価値の上に「相手リーダーをどれだけ削ったか」と
//! 「次の自分の手番で倒し切れる形か（ターンをまたぐリーサル）」を足す。
//!
//! - `face`: 相手リーダーの減った体力の割合 × face（20 点削り切る手前で face に近づく）
//! - `setup`: 次の自分の手番に届く打点 ÷ 相手の体力（1 で頭打ち）の 2 乗 × setup。
//!   打点は、盤面のフォロワーの攻撃力（守護がいれば一番大きい 1 体ぶんを引く）、
//!   進化ポイントが残っていれば進化の +2（超進化なら +3）、
//!   手札の疾走フォロワーのうち次の手番の PP で出せる分（守護がいないときだけ）の合計。
//!
//! 葉は相手の応手の後の局面なので、「相手が処理しきれなかった盤面で次に倒せるか」を見ることになる。
//! 加点は探索を始めた側（root）のものとして扱い、相手視点の評価では同じ量を引く。
//! どちらも 0（既定）なら何もしない。

use swb_core::engine::Engine;
use swb_core::search::eval::{EvalPosition, Evaluator};
use swb_core::state::*;
use swb_core::kw::Rt;

#[derive(Clone, Copy, Debug, Default)]
pub struct AggroCfg {
    pub face: f32,
    pub setup: f32,
    /// 残している進化ポイント 1 つあたりの加点（使い急ぎを抑える）。
    pub ep_hold: f32,
    /// 残している超進化ポイント 1 つあたりの加点。
    pub sep_hold: f32,
    /// 後攻の 1〜3 ターン目に、エクストラPPをまだ使っていないときの加点（4〜5 ターン目まで残しやすくする）。
    pub xpp_hold: f32,
    /// 後攻のエクストラPPの方針。手番の初めの手札で決める（`second_xpp`）。0 なら使わない。
    pub second_plan: u8,
}

/// 後攻の 1〜3 ターン目に、エクストラPPを残す（正）・すぐ使う（負）ほうへ寄せる強さ。
const SECOND_WEIGHT: f32 = 0.3;

/// 人のナイトメアの後攻の打ち方をまねた、エクストラPPの加点（`xpp_hold` に足す）。`root` が後攻でなければ 0。
///
/// - 1（前のめり）: 1 ターン目に、2 コストのフォロワーと、2 ターン目に出す 2 コストの札がそろっていれば
///   すぐ使う。そろっていなければ 1 ターン目には使わない
/// - 2（ため）: 3 ターン目まで、タイトロープキャット（ビショップ相手はセレスも）を持っていれば残す
pub fn second_xpp(e: &Engine, root: i64, plan: u8) -> f32 {
    const CAT: i64 = 10752110;
    const CERES: i64 = 10854120;
    const CRYSTAL: i64 = 10952110; // 淵底の大佐（2 コストのアミュレットとして置ける）
    const BISHOP: i64 = 6;
    let me = &e.state.players[root as usize];
    if root == e.state.first_player() || me.extra_pp_uses > 0 || me.turns_started > 3 {
        return 0.0;
    }
    let count = |f: &dyn Fn(&HandCard) -> bool| me.hand.iter().filter(|h| f(h)).count();
    match plan {
        1 if me.turns_started <= 1 => {
            let two = count(&|h| h.definition.is_follower && h.current_cost() == 2);
            let crystal = count(&|h| h.definition.card_id == CRYSTAL);
            if two >= 1 && two + crystal >= 2 { -SECOND_WEIGHT } else { SECOND_WEIGHT }
        }
        2 => {
            let bishop = e.state.players[(1 - root) as usize].class_id == BISHOP;
            let keep = count(&|h| h.definition.card_id == CAT || (bishop && h.definition.card_id == CERES));
            if keep > 0 { SECOND_WEIGHT } else { 0.0 }
        }
        _ => 0.0,
    }
}

impl AggroCfg {
    pub fn active(&self) -> bool {
        self.face != 0.0 || self.setup != 0.0 || self.ep_hold != 0.0 || self.sep_hold != 0.0 || self.xpp_hold != 0.0
    }
}

/// 加点後の評価値の上限。勝ち（1.0）を超えないようにする。
const CAP: f32 = 0.95;

/// 次の自分の手番に相手リーダーへ届く打点の見積もり。
pub fn next_turn_reach(e: &Engine, mine: &PlayerState, theirs: &PlayerState) -> i64 {
    let ward = theirs.board.iter().filter_map(BoardCard::as_unit).any(|u| u.has_guard() && Engine::is_follower_attack_target(u));
    let mut total = 0;
    let mut blocked = 0;
    let mut can_evolve = false;
    for u in mine.board.iter().filter_map(BoardCard::as_unit) {
        if u.attack_restrictions.iter().any(|r| {
            r.lifetime == ModifierLifetime::PERMANENT
                && matches!(r.restriction, AttackRestriction::CannotAttack | AttackRestriction::CannotAttackLeader)
        }) {
            continue;
        }
        total += u.attack.max(0);
        if ward && !e.unit_ignores_ward(u) {
            blocked = blocked.max(u.attack);
        }
        if !u.evolved && !u.super_evolved {
            can_evolve = true;
        }
    }
    let mut reach = total - blocked;
    if can_evolve && reach > 0 {
        let next = mine.turns_started + 1;
        if mine.super_evolution_points > 0 && next >= 6 {
            reach += 3;
        } else if mine.evolution_points > 0 && next >= 4 {
            reach += 2;
        }
    }
    if !ward {
        // 手札の疾走を、次の手番の PP に収まる範囲で打点が最大になるように選ぶ
        let pp = (mine.max_mana + 1).clamp(0, 10) as usize;
        let room = 5usize.saturating_sub(mine.board.len());
        let mut storms: Vec<(usize, i64)> = mine
            .hand
            .iter()
            .filter(|h| h.definition.is_follower && h.effective_rt() & Rt::Storm.bit() != 0 && !h.cannot_be_played())
            .filter_map(|h| Some((h.current_cost() as usize, h.attack()?)))
            .filter(|&(c, a)| c <= pp && a > 0)
            .collect();
        storms.sort_by(|a, b| (b.1 * (a.0 as i64 + 1)).cmp(&(a.1 * (b.0 as i64 + 1))));
        storms.truncate(room.max(0));
        let mut best = vec![0i64; pp + 1];
        for (c, a) in storms {
            for p in (c..=pp).rev() {
                best[p] = best[p].max(best[p - c] + a);
            }
        }
        reach += best[pp];
    }
    reach
}

/// `root` 側から見た加点。
pub fn bonus(e: &Engine, root: i64, cfg: &AggroCfg) -> f32 {
    let mine = &e.state.players[root as usize];
    let theirs = &e.state.players[(1 - root) as usize];
    if theirs.health <= 0 || mine.health <= 0 {
        return 0.0;
    }
    let mut v = cfg.ep_hold * mine.evolution_points as f32 + cfg.sep_hold * mine.super_evolution_points as f32;
    if cfg.xpp_hold != 0.0 && root != e.state.first_player() && mine.extra_pp_uses == 0 {
        v += cfg.xpp_hold;
    }
    if cfg.face != 0.0 {
        let max = theirs.max_health.max(1) as f32;
        v += cfg.face * ((max - theirs.health as f32) / max).clamp(0.0, 1.0);
    }
    if cfg.setup != 0.0 {
        let r = (next_turn_reach(e, mine, theirs) as f32 / theirs.health as f32).clamp(0.0, 1.0);
        v += cfg.setup * r * r;
    }
    v
}

/// 元の評価に加点を足す評価器。
pub struct Aggro<'a> {
    pub inner: &'a dyn Evaluator,
    pub cfg: AggroCfg,
    pub root: i64,
}

impl Aggro<'_> {
    fn add(&self, e: &Engine, perspective: i64, v: &mut f32) {
        if !v.is_finite() || e.terminated() {
            return;
        }
        let b = bonus(e, self.root, &self.cfg);
        *v = (*v + if perspective == self.root { b } else { -b }).clamp(-CAP, CAP);
    }
}

impl Evaluator for Aggro<'_> {
    fn cancelled(&self) -> bool {
        self.inner.cancelled()
    }
    fn eval_batch(&self, items: &[(&Engine, i64)], out: &mut [f32]) {
        self.inner.eval_batch(items, out);
        for (i, (e, me)) in items.iter().enumerate() {
            self.add(e, *me, &mut out[i]);
        }
    }
    fn eval_leaves(&self, items: &[(&Engine, i64)], out: &mut [f32]) {
        self.inner.eval_leaves(items, out);
        for (i, (e, me)) in items.iter().enumerate() {
            self.add(e, *me, &mut out[i]);
        }
    }
    fn eval_positions(&self, items: &[EvalPosition<'_>], out: &mut [f32], leaves: bool) {
        self.inner.eval_positions(items, out, leaves);
        for (i, p) in items.iter().enumerate() {
            self.add(p.engine, p.perspective, &mut out[i]);
        }
    }
    fn win_value(&self) -> f32 {
        self.inner.win_value()
    }
    fn policy(&self, e: &Engine, view: i64) -> Option<Vec<f32>> {
        self.inner.policy(e, view)
    }
    fn policy_batch(&self, items: &[(&Engine, i64)]) -> Option<Vec<f32>> {
        self.inner.policy_batch(items)
    }
    fn policy_position(&self, p: EvalPosition<'_>) -> Option<Vec<f32>> {
        self.inner.policy_position(p)
    }
    fn policy_positions(&self, items: &[EvalPosition<'_>]) -> Option<Vec<f32>> {
        self.inner.policy_positions(items)
    }
}
