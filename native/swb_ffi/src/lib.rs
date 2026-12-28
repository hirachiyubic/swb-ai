//! swb-core を C# から呼ぶための C ABI。
//!
//! 使い方（C# 側 `SwbNative`）:
//! 1. `swb_load_bundle(path)` で swb-core の data/bundle.json を読む（プロセスで1回）。
//! 2. 自分の手番ごとに `swb_live_eval(spec_json, obs, mask)` を呼ぶ。spec_json は swb-core の
//!    LiveSpec（観察者が me、主フェーズで選択待ちがない局面）。obs に V4 観測 1792 バイト、
//!    mask に合法手 112 バイトを書き、各合法手の説明を JSON 文字列で返す。
//! 3. 返った文字列は `swb_free_string` で解放する。失敗時は null を返し、`swb_last_error` で理由を読める。
use std::cell::RefCell;
use std::ffi::{c_char, CStr, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};

use swb_core::env::ACTION_SIZE;
use swb_core::obs_v4::{self, OBS_V4_SIZE};
use swb_core::search::live;
use swb_core::env::Env;
use swb_core::search::arena::TurnMemory;
use swb_core::search::determinize::Belief;
use swb_core::search::eval::{EvalPosition, Evaluator, Heuristic, Weights};
use swb_core::engine::Engine;
use swb_core::search::plan::PlanCfg;
use swb_core::search::teacher::{analyze_with, make_pool, Analysis, LineCache, TeacherCfg};
use std::collections::HashMap;
use std::sync::Arc;

mod compact;
pub mod rollout;
use rollout::{Policy, PolicyFn, RolloutCfg};
pub use compact::{analyze_compact, CompactStats, Deeper, HandCfg, RaceCfg};
mod aggro;
pub use aggro::AggroCfg;
mod lethal;
pub use lethal::{LethalCfg, LethalStats};

thread_local! {
    static LAST_ERROR: RefCell<String> = const { RefCell::new(String::new()) };
}

fn set_error(msg: impl Into<String>) {
    LAST_ERROR.with(|e| *e.borrow_mut() = msg.into());
}

unsafe fn read_str<'a>(p: *const c_char) -> Result<&'a str, String> {
    if p.is_null() {
        return Err("null string".into());
    }
    CStr::from_ptr(p).to_str().map_err(|e| format!("not UTF-8: {e}"))
}

fn into_raw(s: String) -> *mut c_char {
    match CString::new(s) {
        Ok(c) => c.into_raw(),
        Err(_) => {
            set_error("string contains NUL");
            std::ptr::null_mut()
        }
    }
}

fn guarded<T>(fallback: T, f: impl FnOnce() -> Result<T, String>) -> T {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(v)) => v,
        Ok(Err(e)) => {
            set_error(e);
            fallback
        }
        Err(p) => {
            let msg = p
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()))
                .unwrap_or_else(|| "panic".into());
            set_error(format!("panic: {msg}"));
            fallback
        }
    }
}

/// swb-core のバージョン（静的文字列。解放しない）。
#[no_mangle]
pub extern "C" fn swb_version() -> *const c_char {
    static V: &[u8] = concat!("swb_ffi ", env!("CARGO_PKG_VERSION"), "\0").as_bytes();
    V.as_ptr() as *const c_char
}

/// V4 観測のバイト数（1792）。
#[no_mangle]
pub extern "C" fn swb_obs_size() -> i32 {
    OBS_V4_SIZE as i32
}

/// 行動空間の大きさ（112）。
#[no_mangle]
pub extern "C" fn swb_action_size() -> i32 {
    ACTION_SIZE as i32
}

/// data/bundle.json を読む。成功で 0、失敗で -1。
#[no_mangle]
pub unsafe extern "C" fn swb_load_bundle(path: *const c_char) -> i32 {
    guarded(-1, || {
        let path = read_str(path)?;
        if swb_core::bundle::is_loaded() {
            return Ok(0);
        }
        swb_core::env::install_quiet_panic_hook();
        swb_core::bundle::load_bundle(path)?;
        Ok(0)
    })
}

/// LiveSpec JSON から局面を作り、V4 観測（観察者視点）と合法手マスクを書く。
/// 戻り値は合法手ごとの説明の JSON 配列 `[{"action":n,"desc":{...}},...]`（`swb_free_string` で解放）。
#[no_mangle]
pub unsafe extern "C" fn swb_live_eval(spec_json: *const c_char, obs_out: *mut u8, mask_out: *mut u8) -> *mut c_char {
    guarded(std::ptr::null_mut(), || {
        if obs_out.is_null() || mask_out.is_null() {
            return Err("null output buffer".into());
        }
        if !swb_core::bundle::is_loaded() {
            return Err("call swb_load_bundle first".into());
        }
        let spec: live::LiveSpec = serde_json::from_str(read_str(spec_json)?).map_err(|e| format!("LiveSpec: {e}"))?;
        let mut env = live::build(&spec)?;
        let me = env.decision_player();
        let obs = std::slice::from_raw_parts_mut(obs_out, OBS_V4_SIZE);
        obs.fill(0);
        let unknown = env.v4_unknown.clone().unwrap_or_default();
        obs_v4::encode_v4_with_unknown(&mut env, me, &unknown, obs).map_err(|e| format!("encode_v4: {e:?}"))?;
        let mask = env.action_mask().map_err(|e| format!("action_mask: {e:?}"))?;
        let mask_buf = std::slice::from_raw_parts_mut(mask_out, ACTION_SIZE);
        let mut descs = Vec::new();
        for (i, &legal) in mask.iter().enumerate().take(ACTION_SIZE) {
            mask_buf[i] = legal as u8;
            if legal {
                descs.push(serde_json::json!({"action": i, "desc": live::describe(&mut env, i)}));
            }
        }
        Ok(into_raw(serde_json::Value::Array(descs).to_string()))
    })
}

/// 直近の失敗理由（`swb_free_string` で解放）。
#[no_mangle]
pub extern "C" fn swb_last_error() -> *mut c_char {
    into_raw(LAST_ERROR.with(|e| e.borrow().clone()))
}

/// この DLL が返した文字列を解放する。
#[no_mangle]
pub unsafe extern "C" fn swb_free_string(p: *mut c_char) {
    if !p.is_null() {
        drop(CString::from_raw(p));
    }
}

// ---- 局面ハンドル（効果の選択まで同じ局面で進めるため） ----

/// LiveSpec JSON から局面を作ってハンドルを返す。失敗で null。`swb_env_free` で解放。
#[no_mangle]
pub unsafe extern "C" fn swb_env_open(spec_json: *const c_char) -> *mut Env {
    guarded(std::ptr::null_mut(), || {
        if !swb_core::bundle::is_loaded() {
            return Err("call swb_load_bundle first".into());
        }
        let spec: live::LiveSpec = serde_json::from_str(read_str(spec_json)?).map_err(|e| format!("LiveSpec: {e}"))?;
        Ok(Box::into_raw(Box::new(live::build(&spec)?)))
    })
}

#[no_mangle]
pub unsafe extern "C" fn swb_env_free(env: *mut Env) {
    if !env.is_null() {
        drop(Box::from_raw(env));
    }
}

/// ハンドルの局面の V4 観測・合法手マスクを書き、合法手の説明 JSON を返す（swb_live_eval と同じ形）。
#[no_mangle]
pub unsafe extern "C" fn swb_env_eval(env: *mut Env, obs_out: *mut u8, mask_out: *mut u8) -> *mut c_char {
    guarded(std::ptr::null_mut(), || {
        let env = env.as_mut().ok_or("null env")?;
        eval_env(env, obs_out, mask_out)
    })
}

/// 合法手 action で1手進める。成功で 0、失敗で -1。
#[no_mangle]
pub unsafe extern "C" fn swb_env_step(env: *mut Env, action: i32) -> i32 {
    guarded(-1, || {
        let env = env.as_mut().ok_or("null env")?;
        let a = usize::try_from(action).map_err(|_| "negative action")?;
        let m = env.action_mask().map_err(|e| format!("action_mask: {e:?}"))?;
        if a >= ACTION_SIZE || !m[a] {
            return Err(format!("action {a} is not legal"));
        }
        env.step(a).map_err(|e| format!("step: {e:?}"))?;
        Ok(0)
    })
}

unsafe fn eval_env(env: &mut Env, obs_out: *mut u8, mask_out: *mut u8) -> Result<*mut c_char, String> {
    if !obs_out.is_null() {
        let me = env.decision_player();
        let obs = std::slice::from_raw_parts_mut(obs_out, OBS_V4_SIZE);
        obs.fill(0);
        let unknown = env.v4_unknown.clone().unwrap_or_default();
        obs_v4::encode_v4_with_unknown(env, me, &unknown, obs).map_err(|e| format!("encode_v4: {e:?}"))?;
    }
    let mask = env.action_mask().map_err(|e| format!("action_mask: {e:?}"))?;
    let mut descs = Vec::new();
    for (i, &legal) in mask.iter().enumerate().take(ACTION_SIZE) {
        if !mask_out.is_null() {
            *mask_out.add(i) = legal as u8;
        }
        if legal {
            descs.push(serde_json::json!({"action": i, "desc": live::describe(env, i)}));
        }
    }
    Ok(into_raw(serde_json::Value::Array(descs).to_string()))
}

// ---- 探索 Bot（swb-core 付属の教師） ----

/// 葉の局面の価値をホスト（C# の ONNX など）に問い合わせるコールバック。
/// obs は n 行 × 1792 バイト（V4 観測、手番側の視点）。out に n 個の価値（手番側から見た -1〜1）を書き、成功で 0 を返す。
/// 価値コールバック1回に渡す局面数の上限。
pub const VALUE_BATCH: usize = 4096;

pub type ValueFn = extern "C" fn(ctx: *mut std::ffi::c_void, obs: *const u8, n: i32, out: *mut f32) -> i32;

struct CallbackEval {
    f: ValueFn,
    ctx: usize,
    alpha: f32,
    /// 手番の途中の局面（ビームの絞り込み）で、価値に掛ける重み。0 なら手書き評価だけで絞る。
    step_alpha: f32,
    /// 相手視点の観測を採点するモデル（swb_teacher_set_opp_value_fn）。None なら f を使う。
    opp: Option<(ValueFn, usize)>,
    /// 探索を始めた側（swb_teacher_act が手番ごとに書く）。
    root: std::sync::atomic::AtomicI64,
    heur: Heuristic,
    failed: std::sync::atomic::AtomicBool,
    /// 同じ観測（1792 バイト）の価値は一度だけ問い合わせる。手順の前後だけ違って同じ局面に着く葉が多いため。
    cache: std::sync::Mutex<ValueCache>,
}

/// 観測のハッシュ（128 ビット）→ コールバックの価値。
#[derive(Default)]
struct ValueCache {
    map: HashMap<u128, f32>,
    hits: u64,
    asked: u64,
}

/// 価値のキャッシュに持つ件数の上限（超えたら空にする。1 件 30 バイトほど）。
pub const VALUE_CACHE_MAX: usize = 200_000;

fn obs_key(obs: &[u8]) -> u128 {
    use std::hash::Hasher;
    let mut a = std::collections::hash_map::DefaultHasher::new();
    a.write(obs);
    let mut b = std::collections::hash_map::DefaultHasher::new();
    b.write_u64(0x9E37_79B9_7F4A_7C15);
    b.write(obs);
    ((a.finish() as u128) << 64) | b.finish() as u128
}

// threads=1（既定）なら、コールバックは常に呼び出し元のスレッドから呼ばれる。
// threads を 2 以上にするのは、f と ctx が複数のスレッドから同時に呼べるとき（libfasttoken の ft_value など）だけにすること
unsafe impl Sync for CallbackEval {}

impl Evaluator for CallbackEval {
    fn cancelled(&self) -> bool {
        self.failed.load(std::sync::atomic::Ordering::Relaxed)
    }
    fn eval_batch(&self, items: &[(&Engine, i64)], out: &mut [f32]) {
        self.heur.eval_batch(items, out)
    }
    fn eval_leaves(&self, items: &[(&Engine, i64)], out: &mut [f32]) {
        let ps: Vec<_> = items.iter().map(|(e, me)| EvalPosition::first_page(e, *me)).collect();
        self.eval_positions(&ps, out, true)
    }
    fn eval_positions(&self, items: &[EvalPosition<'_>], out: &mut [f32], leaves: bool) {
        if !leaves {
            if self.step_alpha > 0.0 {
                return self.run(self.f, self.ctx, items, out, self.step_alpha);
            }
            return self.heur.eval_positions(items, out, false);
        }
        let Some((f2, ctx2)) = self.opp else {
            return self.run(self.f, self.ctx, items, out, self.alpha);
        };
        // 観測の視点（次に手を選ぶ側）が探索を始めた側なら自分用のモデル、相手側なら相手用のモデルに問い合わせる
        let root = self.root.load(std::sync::atomic::Ordering::Relaxed);
        let (mut mine, mut theirs): (Vec<usize>, Vec<usize>) = (vec![], vec![]);
        for (i, p) in items.iter().enumerate() {
            let view = if p.engine.terminated() { p.perspective } else { p.engine.decision_player() };
            if view == root { mine.push(i) } else { theirs.push(i) }
        }
        for (idx, f, ctx) in [(mine, self.f, self.ctx), (theirs, f2, ctx2)] {
            if idx.is_empty() {
                continue;
            }
            let sub: Vec<EvalPosition<'_>> = idx.iter().map(|&i| items[i]).collect();
            let mut vals = vec![0f32; sub.len()];
            self.run(f, ctx, &sub, &mut vals, self.alpha);
            for (k, &i) in idx.iter().enumerate() {
                out[i] = vals[k];
            }
        }
    }
    fn win_value(&self) -> f32 {
        1.0
    }
}

impl CallbackEval {
    /// 葉の局面を 1 つのモデル（コールバック f）で採点し、手書き評価と混ぜる。
    fn run(&self, f: ValueFn, fctx: usize, items: &[EvalPosition<'_>], out: &mut [f32], alpha: f32) {
        let n = items.len();
        if n == 0 {
            return;
        }
        let osz = swb_core::obs_v4::OBS_V4_SIZE;
        let mut heur = vec![0f32; n];
        if alpha < 1.0 {
            self.heur.eval_positions(items, &mut heur, true);
        }
        // 観測を作ってキャッシュを引き、初めての観測だけをコールバックに VALUE_BATCH 局面ずつ渡す
        // （一度に渡す量で受け側のメモリのピークが決まるため）
        // 鍵を持ったままコールバックを呼ばない（threads が 2 以上のとき、ほかのスレッドの採点を待たせないため）。
        // 同じ局面を 2 つのスレッドが同時に問い合わせることはあるが、値は同じになる
        let lock = || self.cache.lock().unwrap_or_else(|e| e.into_inner());
        {
            let mut cache = lock();
            if cache.map.len() > VALUE_CACHE_MAX {
                cache.map.clear();
            }
        }
        let cap = n.min(VALUE_BATCH);
        let mut buf = vec![0u8; cap * osz];
        let mut vals = vec![0f32; cap];
        // (out の添字, 視点の反転, キー)。同じ呼び出しの中の重複は先に出たものを待つ
        let mut asked: Vec<(usize, bool, u128)> = Vec::with_capacity(cap);
        let mut later: Vec<(usize, bool, u128)> = vec![];
        let mut row = vec![0u8; osz];
        // この呼び出しで問い合わせた局面。値が決まるまでは NaN（表はほかのスレッドが空にすることがあるので、ここにも持つ）
        let mut pending: HashMap<u128, f32> = HashMap::new();
        let fail = |out: &mut [f32]| {
            self.failed.store(true, std::sync::atomic::Ordering::Relaxed);
            out.fill(f32::NAN);
        };
        let mix = |v: f32, flip: bool, h: f32| alpha * (if flip { -v } else { v }) + (1.0 - alpha) * h;
        for (i, p) in items.iter().enumerate() {
            let flip = match p.encode_value(&mut row) {
                Ok(f) => f,
                Err(_) => return fail(out),
            };
            let key = obs_key(&row);
            let known = {
                let mut cache = lock();
                cache.asked += 1;
                let v = cache.map.get(&key).copied();
                cache.hits += (v.is_some() || pending.contains_key(&key)) as u64;
                v
            };
            if let Some(v) = known {
                // 同じ呼び出しの中で先に出た局面が、ほかのスレッドで採点されたときもここを通る
                out[i] = mix(v, flip, heur[i]);
                continue;
            }
            if let std::collections::hash_map::Entry::Vacant(e) = pending.entry(key) {
                e.insert(f32::NAN);
            } else {
                later.push((i, flip, key));
                continue;
            }
            let k = asked.len();
            buf[k * osz..(k + 1) * osz].copy_from_slice(&row);
            asked.push((i, flip, key));
            if asked.len() == cap || i + 1 == n {
                if (f)(fctx as *mut std::ffi::c_void, buf.as_ptr(), asked.len() as i32, vals.as_mut_ptr()) != 0 {
                    return fail(out);
                }
                let mut cache = lock();
                for (j, &(slot, flip, key)) in asked.iter().enumerate() {
                    pending.insert(key, vals[j]);
                    cache.map.insert(key, vals[j]);
                    out[slot] = mix(vals[j], flip, heur[slot]);
                }
                asked.clear();
            }
        }
        if !asked.is_empty() {
            if (f)(fctx as *mut std::ffi::c_void, buf.as_ptr(), asked.len() as i32, vals.as_mut_ptr()) != 0 {
                return fail(out);
            }
            let mut cache = lock();
            for (j, &(slot, flip, key)) in asked.iter().enumerate() {
                pending.insert(key, vals[j]);
                cache.map.insert(key, vals[j]);
                out[slot] = mix(vals[j], flip, heur[slot]);
            }
        }
        for (slot, flip, key) in later {
            match pending.get(&key) {
                Some(&v) if v.is_finite() => out[slot] = mix(v, flip, heur[slot]),
                _ => return fail(out),
            }
        }
    }
}

pub struct TeacherHandle {
    cfg: TeacherCfg,
    belief: Arc<Belief>,
    ev: Heuristic,
    net: Option<CallbackEval>,
    memory: TurnMemory,
    lines: LineCache,
    seed: u64,
    calls: u64,
    /// 一度に探索する世界の数（0 で分けない）。探索が同時に抱える局面数、つまりメモリのピークを抑える。
    world_chunk: usize,
    /// 局面を小さく持つ探索（compact.rs）を使う。既定で有効。
    compact: bool,
    /// 直近の探索の規模（compact のときだけ）。
    last: CompactStats,
    /// 相手の応手のさらに先を読む設定（compact のときだけ）。
    deeper: Deeper,
    /// 相手のリーサルと次の自分の手番のリーサルを読む設定（compact のときだけ）。
    race: RaceCfg,
    /// 相手の伏せ札の推定のしかた（compact のときだけ）。
    hand: HandCfg,
    /// 手番の途中の絞り込みに価値を混ぜる重み。swb_teacher_set_value_fn の前に設定しておく。
    step_alpha: f32,
    /// マリガンを価値で選ぶときの世界の数。0 なら表かコスト基準。
    mull_worlds: usize,
    /// 方策（手の選び方）と、その組み込み方（rollout.rs）。
    policy: Option<Policy>,
    roll: RolloutCfg,
    /// 探索とリーサル計算をせず、方策の点数が一番高い手をそのまま打つ。
    policy_only: bool,
    /// policy_only で、この手番に打った局面と手（同じ局面に戻ったら別の手にする）。
    tried: rollout::Tried,
    /// 直近の手で、続きを打って比べた候補と平均の形勢。
    last_roll: Vec<(u16, f32)>,
    /// 探索の前に行うリーサル計算（lethal.rs）。nodes が 0 なら行わない。
    lethal: LethalCfg,
    lethal_stats: LethalStats,
    /// 顔を詰める方針の加点（aggro.rs）。どちらも 0 なら何もしない。
    aggro: AggroCfg,
    /// マリガンで残す札（カード番号 → 残す最大枚数）。空なら従来のコスト基準。
    mulligan: HashMap<i64, usize>,
    /// 手ごとの加点（行動番号順、swb_teacher_set_prior）。空なら加点しない。
    prior: Vec<f32>,
    /// 直近の探索での、手ごとの平均評価値（加点前）。リーサル計算や手順の使い回しで決めたときは空。
    last_q: Vec<(u16, f32)>,
}

/// 探索 Bot を作る（Python の swb_core.Teacher(worlds, beam, seed) と同じ既定値）。`swb_teacher_free` で解放。
#[no_mangle]
pub extern "C" fn swb_teacher_new(worlds: i32, beam: i32, seed: u64) -> *mut TeacherHandle {
    guarded(std::ptr::null_mut(), || {
        if !swb_core::bundle::is_loaded() {
            return Err("call swb_load_bundle first".into());
        }
        let cfg = TeacherCfg {
            worlds: worlds.max(1) as usize,
            plan: PlanCfg {
                beam: beam.max(1) as usize,
                per_root: 2,
                max_depth: 40,
                node_cap: 20000,
                root_only: None,
                leaf_top: 0,
                leaf_by_first: true,
                step_prior_k: 0,
            },
            reply: true,
            reply_plan: PlanCfg {
                beam: 6,
                per_root: 1,
                max_depth: 30,
                node_cap: 4000,
                root_only: None,
                leaf_top: 0,
                leaf_by_first: false,
                step_prior_k: 0,
            },
            reply_firsts: 6,
            reply_per_first: 3,
            reply_cap: 14,
            lethal_budget: 3000,
            threads: 1,
            mulligan_keep_cost: 3,
            burst: None,
            pool: make_pool(1),
            reuse_lines: true,
            prior_k: 0,
            reply_weight: 1.0,
        };
        Ok(Box::into_raw(Box::new(TeacherHandle {
            cfg,
            belief: Arc::new(Belief::Pool(HashMap::new())),
            ev: Heuristic { w: Weights::default() },
            net: None,
            memory: TurnMemory::default(),
            lines: LineCache::default(),
            seed,
            calls: 0,
            world_chunk: DEFAULT_WORLD_CHUNK,
            compact: true,
            last: CompactStats::default(),
            deeper: Deeper::default(),
            race: RaceCfg::default(),
            hand: HandCfg::default(),
            step_alpha: 0.0,
            mull_worlds: 0,
            policy: None,
            roll: RolloutCfg::default(),
            policy_only: false,
            tried: rollout::Tried::default(),
            last_roll: vec![],
            lethal: LethalCfg::default(),
            lethal_stats: LethalStats::default(),
            aggro: AggroCfg::default(),
            mulligan: HashMap::new(),
            prior: vec![],
            last_q: vec![],
        })))
    })
}

#[no_mangle]
pub unsafe extern "C" fn swb_teacher_free(t: *mut TeacherHandle) {
    if !t.is_null() {
        drop(Box::from_raw(t));
    }
}

/// 相手の伏せ札の推定に使うカード（相手の登録デッキ）を設定する。class_id ごとのカード一覧（重複込み）。成功で 0。
#[no_mangle]
pub unsafe extern "C" fn swb_teacher_set_pool(t: *mut TeacherHandle, class_id: i64, ids: *const i64, n: i32) -> i32 {
    guarded(-1, || {
        let t = t.as_mut().ok_or("null teacher")?;
        let ids = if n <= 0 { &[][..] } else { std::slice::from_raw_parts(ids, n as usize) };
        let mut cards = Vec::with_capacity(ids.len());
        for &id in ids {
            cards.push(swb_core::bundle::bundle().card(id).ok_or_else(|| format!("unknown card {id}"))?);
        }
        let mut m = HashMap::new();
        m.insert(class_id, cards);
        t.belief = Arc::new(Belief::Pool(m));
        Ok(0)
    })
}

/// 評価関数の重みや探索の設定を名前で変える（Python の Teacher.set_heuristic / reply_weight と同じ意味）。成功で 0、未知の名前で -1。
#[no_mangle]
pub unsafe extern "C" fn swb_teacher_set_param(t: *mut TeacherHandle, name: *const c_char, value: f32) -> i32 {
    guarded(-1, || {
        let t = t.as_mut().ok_or("null teacher")?;
        let name = read_str(name)?;
        if !value.is_finite() {
            return Err(format!("{name} must be finite"));
        }
        if name == "world_chunk" {
            if value < 0.0 {
                return Err("world_chunk must be >= 0".into());
            }
            t.world_chunk = value as usize;
            t.lines.invalidate();
            return Ok(0);
        }
        // 探索の作りに関わる設定
        match name {
            // 探索を分担するスレッドの数（compact のときだけ）。結果はスレッドの数によらず同じ。
            // 2 以上にすると、価値のコールバックは複数のスレッドから同時に呼ばれる
            "threads" => {
                if !(1.0..=64.0).contains(&value) {
                    return Err("threads must be in 1..=64".into());
                }
                t.cfg.threads = value as usize;
                return Ok(0);
            }
            "compact" => {
                t.compact = value != 0.0;
                t.lines.invalidate();
                return Ok(0);
            }
            "lethal_nodes" | "lethal_worlds" | "lethal_ms" => {
                if value < 0.0 || (name == "lethal_worlds" && value < 1.0) {
                    return Err(format!("{name} is out of range"));
                }
                match name {
                    "lethal_nodes" => t.lethal.nodes = value as usize,
                    "lethal_worlds" => t.lethal.worlds = value as usize,
                    _ => t.lethal.ms = value as u64,
                }
                t.lines.invalidate();
                return Ok(0);
            }
            "opp_lethal" | "next_lethal" | "next_weight" | "next_top" => {
                if value < 0.0 || (name == "next_weight" && value > 1.0) || (name == "next_top" && value < 1.0) {
                    return Err(format!("{name} is out of range"));
                }
                match name {
                    "opp_lethal" => t.race.opp_nodes = value as usize,
                    "next_lethal" => t.race.next_nodes = value as usize,
                    "next_weight" => t.race.next_weight = value,
                    _ => t.race.next_top = value as usize,
                }
                t.lines.invalidate();
                return Ok(0);
            }
            "face" | "setup" | "ep_hold" | "sep_hold" | "xpp_hold" => {
                if !(0.0..=1.0).contains(&value) {
                    return Err(format!("{name} is out of range"));
                }
                match name {
                    "face" => t.aggro.face = value,
                    "setup" => t.aggro.setup = value,
                    "ep_hold" => t.aggro.ep_hold = value,
                    "xpp_hold" => t.aggro.xpp_hold = value,
                    _ => t.aggro.sep_hold = value,
                }
                t.lines.invalidate();
                return Ok(0);
            }
            "roll_worlds" | "roll_depth" | "roll_q" | "roll_p" | "roll_mix" | "policy_prior" => {
                if value < 0.0 || (name == "roll_mix" && value > 1.0) || (name == "roll_depth" && value < 1.0) {
                    return Err(format!("{name} is out of range"));
                }
                match name {
                    "roll_worlds" => t.roll.worlds = value as usize,
                    "roll_depth" => t.roll.depth = value as i64,
                    "roll_q" => t.roll.top_q = value as usize,
                    "roll_p" => t.roll.top_p = value as usize,
                    "roll_mix" => t.roll.mix = value,
                    _ => t.roll.prior = value,
                }
                t.lines.invalidate();
                return Ok(0);
            }
            "peek_hand" | "idle_pp" | "idle_tries" | "step_alpha" | "mull_worlds" => {
                if value < 0.0 || (name == "step_alpha" && value > 1.0) || (name == "idle_tries" && value < 1.0) {
                    return Err(format!("{name} is out of range"));
                }
                match name {
                    "peek_hand" => t.hand.peek = value != 0.0,
                    "idle_pp" => t.hand.idle = value,
                    "idle_tries" => t.hand.tries = value as usize,
                    "step_alpha" => {
                        t.step_alpha = value;
                        if let Some(n) = &mut t.net {
                            n.step_alpha = value;
                        }
                    }
                    _ => t.mull_worlds = value as usize,
                }
                t.lines.invalidate();
                return Ok(0);
            }
            "policy_only" => {
                t.policy_only = value != 0.0;
                t.lines.invalidate();
                return Ok(0);
            }
            "second_plan" => {
                if ![0.0, 1.0, 2.0].contains(&value) {
                    return Err(format!("{name} must be 0, 1 or 2"));
                }
                t.aggro.second_plan = value as u8;
                t.lines.invalidate();
                return Ok(0);
            }
            "extra_plies" | "deep_top" => {
                if value < 0.0 || (name == "deep_top" && value < 1.0) {
                    return Err(format!("{name} is out of range"));
                }
                if name == "extra_plies" {
                    t.deeper.plies = value as usize;
                } else {
                    t.deeper.top = value as usize;
                }
                t.lines.invalidate();
                return Ok(0);
            }
            "node_cap" | "reply_node_cap" | "reply_beam" | "max_depth" | "reply_firsts" | "reply_per_first" | "reply_cap" => {
                if value < 1.0 {
                    return Err(format!("{name} must be >= 1"));
                }
                let v = value as usize;
                match name {
                    "node_cap" => t.cfg.plan.node_cap = v,
                    "reply_node_cap" => t.cfg.reply_plan.node_cap = v,
                    "reply_beam" => t.cfg.reply_plan.beam = v,
                    "max_depth" => t.cfg.plan.max_depth = v,
                    "reply_firsts" => t.cfg.reply_firsts = v,
                    "reply_per_first" => t.cfg.reply_per_first = v,
                    _ => t.cfg.reply_cap = v,
                }
                t.lines.invalidate();
                return Ok(0);
            }
            _ => {}
        }
        let w = &mut t.ev.w;
        match name {
            "hand_card" => w.hand_card = value,
            "hand_power" => w.hand_power = value,
            "hand_power_cap" => w.hand_power_cap = value,
            "evo_point" => w.evo_point = value,
            "super_evo_point" => w.super_evo_point = value,
            "ephemeral" => w.ephemeral = value,
            "threat" => w.threat = value,
            "leader" => w.leader = value,
            "unit_attack" => w.unit_attack = value,
            "unit_health" => w.unit_health = value,
            "amulet" => w.amulet = value,
            "reply_weight" => t.cfg.reply_weight = value.clamp(0.0, 1.0),
            other => return Err(format!("unknown param {other}")),
        }
        t.lines.invalidate();
        Ok(0)
    })
}

/// 探索の葉の評価をコールバックの価値に差し替える（alpha: 価値の重み、1 で価値だけ、残りは手書き評価）。f を NULL にすると手書き評価に戻す。
/// 手書き評価の重み（swb_teacher_set_param）は呼ぶ前に設定しておく。成功で 0。
#[no_mangle]
pub unsafe extern "C" fn swb_teacher_set_value_fn(t: *mut TeacherHandle, f: Option<ValueFn>, ctx: *mut std::ffi::c_void, alpha: f32) -> i32 {
    guarded(-1, || {
        let t = t.as_mut().ok_or("null teacher")?;
        if !alpha.is_finite() {
            return Err("alpha must be finite".into());
        }
        t.net = f.map(|f| CallbackEval {
            f,
            ctx: ctx as usize,
            alpha: alpha.clamp(0.0, 1.0),
            step_alpha: t.step_alpha,
            opp: None,
            root: std::sync::atomic::AtomicI64::new(0),
            heur: Heuristic { w: t.ev.w.clone() },
            failed: std::sync::atomic::AtomicBool::new(false),
            cache: Default::default(),
        });
        t.lines.invalidate();
        Ok(0)
    })
}

/// 方策（形勢と手の点数を返すコールバック）を設定する。使い方は `roll_*` と `policy_prior` で決める。f を NULL にすると外す。成功で 0。
#[no_mangle]
pub unsafe extern "C" fn swb_teacher_set_policy_fn(t: *mut TeacherHandle, f: Option<PolicyFn>, ctx: *mut std::ffi::c_void) -> i32 {
    guarded(-1, || {
        let t = t.as_mut().ok_or("null teacher")?;
        t.policy = f.map(|f| Policy { f, ctx: ctx as usize });
        t.lines.invalidate();
        Ok(0)
    })
}

/// 探索の評価値 `q` と方策から手を選び直す。設定がなければ None。
fn with_policy(t: &mut TeacherHandle, env: &mut Env, q: &[(u16, f32)], seed: u64) -> Result<Option<u16>, String> {
    let Some(p) = t.policy else { return Ok(None) };
    if (t.roll.worlds == 0 && t.roll.prior <= 0.0) || q.len() < 2 {
        return Ok(None);
    }
    let lp = p.log_probs(env)?;
    // 同じ札の重複の手には点数が付かない（-1e9）。加点は下限で切る
    let bonus = |a: u16| t.roll.prior * lp[a as usize].max(-10.0);
    let pick = |v: &[(u16, f32)]| v.iter().copied().fold(None, |m: Option<(u16, f32)>, x| if m.is_some_and(|b| b.1 >= x.1) { m } else { Some(x) }).map(|b| b.0);
    let scored: Vec<(u16, f32)> = q.iter().map(|&(a, v)| (a, v + bonus(a))).collect();
    if t.roll.worlds == 0 {
        return Ok(pick(&scored));
    }
    let mut by_q = scored.clone();
    by_q.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    let mut cands: Vec<u16> = by_q.iter().take(t.roll.top_q).map(|x| x.0).collect();
    for a in rollout::best_actions(&lp, t.roll.top_p) {
        // 探索が外した手（前と同じ局面に戻る手など）は候補にしない
        if !cands.contains(&a) && q.iter().any(|x| x.0 == a) {
            cands.push(a);
        }
    }
    if cands.len() < 2 {
        return Ok(cands.first().copied());
    }
    let v = rollout::rollout(&p, env, &t.belief, &t.hand, &cands, t.roll.worlds, t.roll.depth, seed, t.cfg.threads)?;
    t.last_roll = cands.iter().copied().zip(v).collect();
    let mixed: Vec<(u16, f32)> = t
        .last_roll
        .iter()
        .map(|&(a, v)| {
            let s = q.iter().find(|x| x.0 == a).map_or(v, |x| x.1);
            (a, (1.0 - t.roll.mix) * v + t.roll.mix * s + bonus(a))
        })
        .collect();
    Ok(pick(&mixed))
}

/// マリガンで残す札を決める。ids[i] を counts[i] 枚まで残し、ほかは全部戻す。n が 0 なら従来のコスト基準（3 以下を残す）。成功で 0。
#[no_mangle]
pub unsafe extern "C" fn swb_teacher_set_mulligan(t: *mut TeacherHandle, ids: *const i64, counts: *const i32, n: i32) -> i32 {
    guarded(-1, || {
        let t = t.as_mut().ok_or("null teacher")?;
        t.mulligan.clear();
        if n > 0 {
            if ids.is_null() || counts.is_null() {
                return Err("null mulligan table".into());
            }
            for i in 0..n as usize {
                t.mulligan.insert(*ids.add(i), (*counts.add(i)).max(0) as usize);
            }
        }
        Ok(0)
    })
}

/// 方策にマリガンを選ばせる。学習と同じマリガンの局面を作り、配られた札が `hand` と同じになる種を探して、そこで一番高い手を選ぶ。
/// `me` は 0 が先攻、1 が後攻。`decks` は先攻・後攻の順に 40 枚ずつ。
/// 返り値は、下から順に `hand[i]` を戻すかどうかのビット。失敗で -1。
#[no_mangle]
pub unsafe extern "C" fn swb_teacher_policy_mulligan(t: *mut TeacherHandle, class_a: i64, class_b: i64, decks: *const i64, me: i32, hand: *const i64, n: i32) -> i32 {
    guarded(-1, || {
        let t = t.as_mut().ok_or("null teacher")?;
        let p = t.policy.ok_or("mulligan needs a model with policy weights")?;
        if decks.is_null() || hand.is_null() || !(0..=1).contains(&me) || !(1..=4).contains(&n) {
            return Err("bad mulligan input".into());
        }
        let (all, want) = (std::slice::from_raw_parts(decks, 80), std::slice::from_raw_parts(hand, n as usize));
        let card = |ids: &[i64]| swb_core::env::deck_from_ids(ids).map_err(|e| e.to_string());
        let mut env = Env::new(card(&all[..40])?, class_a, card(&all[40..])?, class_b, 0);
        env.core.cfg.starting_player = Some(0);
        let sorted = |v: &[i64]| {
            let mut v = v.to_vec();
            v.sort_unstable();
            v
        };
        let goal = sorted(want);
        for seed in 0..3_000_000u64 {
            env.reset(seed).map_err(|e| format!("{e:?}"))?;
            let dealt: Vec<i64> = env.core.state.players[me as usize].hand.iter().take(want.len()).map(|c| c.definition.card_id).collect();
            if sorted(&dealt) != goal {
                continue;
            }
            if me == 1 {
                env.step(swb_core::env::CHOICE_OFFSET).map_err(|e| format!("{e:?}"))?;
            }
            if env.decision_player() != i64::from(me) {
                return Err("not my mulligan".into());
            }
            let a = p.act(&mut env, &mut rollout::Tried::default())? as usize;
            let mask = a.checked_sub(swb_core::env::CHOICE_OFFSET).filter(|&m| m < 1 << want.len()).ok_or("not a mulligan action")?;
            // 並びが違うことがあるので、同じ札どうしを対応させる
            let mut used = vec![false; dealt.len()];
            let mut out = 0;
            for (i, id) in want.iter().enumerate() {
                let j = (0..dealt.len()).find(|&j| !used[j] && dealt[j] == *id).ok_or("hand mismatch")?;
                used[j] = true;
                out |= ((mask >> j & 1) as i32) << i;
            }
            return Ok(out);
        }
        Err("no seed deals this hand".into())
    })
}

/// 残す札の表に従ったマリガンの手。表が空か、マリガンの手番でなければ None。
fn mulligan_by_table(env: &mut Env, table: &HashMap<i64, usize>) -> Option<usize> {
    if table.is_empty() || env.core.state.phase() != swb_core::state::Phase::Mulligan {
        return None;
    }
    let hand = &env.core.state.players[env.decision_player() as usize].hand;
    let n = env.core.cfg.starting_hand.min(hand.len());
    let mut kept: HashMap<i64, usize> = HashMap::new();
    let mut mask = 0usize;
    for (i, c) in hand.iter().take(n).enumerate() {
        let id = c.definition.card_id;
        let k = kept.entry(id).or_insert(0);
        if *k < table.get(&id).copied().unwrap_or(0) {
            *k += 1;
        } else {
            mask |= 1 << i;
        }
    }
    let a = swb_core::env::CHOICE_OFFSET + mask;
    env.action_mask().is_ok_and(|m| m.get(a).copied().unwrap_or(false)).then_some(a)
}

/// マリガンのあと、自分が手を選べる局面まで進める。
/// 価値は次に手を選ぶ側の視点で計算するので、相手の番のままだと自分の手札が入力に入らず、どの残し方も同じ値になる。
/// 相手はコスト 3 以下を残し、先攻の 1 ターン目は何もしないとみなす。
fn until_my_turn(env: &mut Env, me: i64) -> Result<(), String> {
    for _ in 0..4 {
        if env.core.terminated() || env.decision_player() == me {
            break;
        }
        let a = if env.core.state.phase() == swb_core::state::Phase::Mulligan {
            let hand = &env.core.p(1 - me).hand;
            let n = env.core.cfg.starting_hand.min(hand.len());
            swb_core::env::CHOICE_OFFSET
                + hand.iter().take(n).enumerate().filter(|(_, c)| c.definition.cost > 3).map(|(i, _)| 1 << i).sum::<usize>()
        } else {
            swb_core::env::END_TURN
        };
        env.step(a).map_err(|e| format!("opponent {a}: {e:?}"))?;
    }
    Ok(())
}

/// マリガンの手を価値で選ぶ：残し方（最大 16 通り）ごとに、同じ `worlds` 個の世界で引き直したあとの価値を平均する。
/// 価値だけで比べ、手書き評価は混ぜない。最良の手と、手ごとの平均を返す。マリガンの手番でなければ None。
fn mulligan_by_value(env: &mut Env, belief: &Belief, net: &CallbackEval, worlds: usize, seed: u64) -> Result<Option<(u16, Vec<(u16, f32)>)>, String> {
    if worlds == 0 || env.core.terminated() || env.core.state.phase() != swb_core::state::Phase::Mulligan {
        return Ok(None);
    }
    let me = env.decision_player();
    let acts: Vec<u16> =
        env.action_mask().map_err(|e| format!("{e:?}"))?.iter().enumerate().filter(|(_, &b)| b).map(|(i, _)| i as u16).collect();
    let mut rng = swb_core::search::rng::Rng::new(seed);
    let mut sum = vec![0f64; acts.len()];
    for _ in 0..worlds {
        let w = compact::sample_world(env, me, belief, &HandCfg::default(), rng.next_u64()).map_err(|e| format!("{e:?}"))?;
        let next = acts
            .iter()
            .map(|&a| {
                let mut e = w.clone();
                e.step(a as usize).map_err(|e| format!("mulligan {a}: {e:?}"))?;
                until_my_turn(&mut e, me)?;
                Ok::<_, String>(e)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let items: Vec<_> = next.iter().map(|e| swb_core::search::eval::EvalPosition::new(e, me)).collect();
        let mut v = vec![0f32; items.len()];
        net.run(net.f, net.ctx, &items, &mut v, 1.0);
        for (s, x) in sum.iter_mut().zip(&v) {
            *s += f64::from(*x);
        }
    }
    let q: Vec<(u16, f32)> = acts.iter().zip(&sum).map(|(&a, s)| (a, (s / worlds as f64) as f32)).collect();
    let best = q.iter().copied().fold(None, |m: Option<(u16, f32)>, x| if m.is_some_and(|b| b.1 >= x.1) { m } else { Some(x) });
    Ok(best.map(|b| (b.0, q)))
}

/// 相手視点の観測（相手が次に手を選ぶ局面）だけを別のコールバックで採点する。`swb_teacher_set_value_fn` の後に呼ぶ。
/// 自分のデッキに特化したモデルと、相手のクラスも学習したモデルを使い分けるためのもの。f を NULL にすると元に戻す。成功で 0。
#[no_mangle]
pub unsafe extern "C" fn swb_teacher_set_opp_value_fn(t: *mut TeacherHandle, f: Option<ValueFn>, ctx: *mut std::ffi::c_void) -> i32 {
    guarded(-1, || {
        let t = t.as_mut().ok_or("null teacher")?;
        let net = t.net.as_mut().ok_or("set the value function first")?;
        net.opp = f.map(|f| (f, ctx as usize));
        net.cache = Default::default();
        t.lines.invalidate();
        Ok(0)
    })
}

/// 既定では世界を 4 つずつ探索する。
pub const DEFAULT_WORLD_CHUNK: usize = 4;

/// `analyze_with` を世界 `chunk` 個ずつに分けて呼び、行動ごとの平均値を世界数で重みづけて合わせる。
///
/// swb-core は全世界の葉（局面の複製）を同時に持つので、メモリのピークは世界数に比例する
/// （16 世界・ビーム 64 で数 GB、32 世界・ビーム 128 で 16GB 超）。分けて探索するとピークは `chunk` 世界ぶんで済む。
/// 各世界の探索と採点は独立なので、合わせた平均は一度に探索したときと同じ推定になる（世界の乱数だけが変わる）。
/// `chunk` が 0 か世界数以上なら、これまでどおり 1 回で探索する。
fn analyze_chunked(
    env: &mut Env,
    cfg: &TeacherCfg,
    belief: &Belief,
    ev: &dyn Evaluator,
    seed: u64,
    visited: &std::collections::HashSet<u64>,
    chunk: usize,
) -> Analysis {
    if chunk == 0 || cfg.worlds <= chunk {
        return analyze_with(env, cfg, belief, ev, seed, visited);
    }
    let mut parts: Vec<(usize, Analysis)> = vec![];
    let mut left = cfg.worlds;
    let mut i = 0u64;
    while left > 0 {
        let n = left.min(chunk);
        let mut c = cfg.clone();
        c.worlds = n;
        let out = analyze_with(env, &c, belief, ev, seed ^ i.wrapping_mul(0xD1B5_4A32_D192_ED03), visited);
        // 失敗、または探索の要らない局面（合法手が 1 つ、マリガン）はそのまま返す
        if out.error().is_some() || out.trivial {
            return out;
        }
        parts.push((n, out));
        left -= n;
        i += 1;
    }
    let scored: Vec<&(usize, Analysis)> = parts.iter().filter(|(_, a)| !a.q.is_empty()).collect();
    if scored.is_empty() {
        return parts.swap_remove(0).1;
    }
    let mut actions: Vec<u16> = scored.iter().flat_map(|(_, a)| a.q.iter().map(|(x, _)| *x)).collect();
    actions.sort_unstable();
    actions.dedup();
    let total: f32 = scored.iter().map(|(n, _)| *n as f32).sum();
    let mut q: Vec<(u16, f32)> = Vec::with_capacity(actions.len());
    for &a in &actions {
        let mut sum = 0f32;
        for (n, part) in &scored {
            // その世界群で評価されなかった行動は最悪値で数える（全世界リーサルの世界群では負け扱い）
            let floor = if part.all_lethal {
                -part.q.iter().map(|(_, v)| *v).fold(f32::NEG_INFINITY, f32::max)
            } else {
                part.q.iter().map(|(_, v)| *v).fold(f32::INFINITY, f32::min)
            };
            let v = part.q.iter().find(|(x, _)| *x == a).map_or(floor, |(_, v)| *v);
            sum += *n as f32 * v;
        }
        q.push((a, sum / total));
    }
    let best = q.iter().cloned().fold(None, |m: Option<(u16, f32)>, x| match m {
        Some(b) if b.1 >= x.1 => Some(b),
        _ => Some(x),
    });
    let action = best.map_or(parts[0].1.action, |b| b.0);
    let line = parts
        .iter()
        .find(|(_, a)| a.action == action && !a.line.is_empty())
        .map(|(_, a)| a.line.clone())
        .unwrap_or_else(|| vec![action]);
    // 読み筋をそのまま再利用できるのは、どの世界群でも同じ手順でリーサルが確定しているときだけ
    let all_lethal = parts.iter().all(|(_, a)| a.all_lethal && a.line == line);
    Analysis {
        action,
        q,
        lethal_worlds: parts.iter().map(|(_, a)| a.lethal_worlds).sum(),
        worlds: parts.iter().map(|(_, a)| a.worlds).sum(),
        micros: parts.iter().map(|(_, a)| a.micros).sum(),
        line,
        all_lethal,
        ..Analysis::default()
    }
}

/// 評価値に手ごとの加点を足して最大の手を選ぶ（同点は番号の小さい手）。加点がなければ None。
fn with_prior(q: &[(u16, f32)], prior: &[f32]) -> Option<u16> {
    if prior.is_empty() {
        return None;
    }
    let mut best: Option<(u16, f32)> = None;
    for &(a, v) in q {
        let s = v + prior.get(a as usize).copied().unwrap_or(0.0);
        if best.map_or(true, |b| s > b.1) {
            best = Some((a, s));
        }
    }
    best.map(|b| b.0)
}

/// 次からの探索で、手ごとの評価値に足す加点（行動番号順に n 個）。n が 0 なら外す。成功で 0。
#[no_mangle]
pub unsafe extern "C" fn swb_teacher_set_prior(t: *mut TeacherHandle, bonus: *const f32, n: i32) -> i32 {
    guarded(-1, || {
        let t = t.as_mut().ok_or("null teacher")?;
        if n < 0 || n as usize > ACTION_SIZE || (n > 0 && bonus.is_null()) {
            return Err("bad prior".into());
        }
        let v = if n == 0 { vec![] } else { std::slice::from_raw_parts(bonus, n as usize).to_vec() };
        if v.iter().any(|x| !x.is_finite()) {
            return Err("prior must be finite".into());
        }
        t.prior = v;
        Ok(0)
    })
}

/// 直近の `swb_teacher_act` の、手ごとの平均評価値（加点前）を書く。書いた個数を返す。
#[no_mangle]
pub unsafe extern "C" fn swb_teacher_last_q(t: *mut TeacherHandle, actions: *mut i32, values: *mut f32, cap: i32) -> i32 {
    guarded(-1, || {
        let t = t.as_ref().ok_or("null teacher")?;
        if actions.is_null() || values.is_null() || cap < 0 {
            return Err("bad buffer".into());
        }
        let n = t.last_q.len().min(cap as usize);
        for (i, &(a, v)) in t.last_q.iter().take(n).enumerate() {
            *actions.add(i) = i32::from(a);
            *values.add(i) = v;
        }
        Ok(n as i32)
    })
}

/// 探索して手を選ぶ。戻り値は行動番号（0..112）、失敗で -1。局面は進めない。
#[no_mangle]
pub unsafe extern "C" fn swb_teacher_act(t: *mut TeacherHandle, env: *mut Env) -> i32 {
    guarded(-1, || {
        let t = t.as_mut().ok_or("null teacher")?;
        let env = env.as_mut().ok_or("null env")?;
        t.last_q.clear();
        t.last_roll.clear();
        // 探索せずに手を返すときに、前の手の記録が残らないようにする
        t.last = CompactStats::default();
        if t.policy_only {
            let p = t.policy.ok_or("policy_only needs a model with policy weights")?;
            return Ok(i32::from(p.act(env, &mut t.tried)?));
        }
        if t.cfg.reuse_lines {
            if let Some(a) = t.lines.take(env) {
                t.memory.visit(env);
                return Ok(i32::from(a));
            }
        }
        if let Some(net) = t.net.as_ref().filter(|_| t.mull_worlds > 0) {
            let seed = t.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x3A11;
            if let Some((a, q)) = mulligan_by_value(env, &t.belief, net, t.mull_worlds, seed)? {
                if net.failed.swap(false, std::sync::atomic::Ordering::Relaxed) {
                    return Err("value callback failed".into());
                }
                t.memory.visit(env);
                t.last_q = q;
                return Ok(i32::from(a));
            }
        }
        if let Some(a) = mulligan_by_table(env, &t.mulligan) {
            t.memory.visit(env);
            return Ok(a as i32);
        }
        let seed = t.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ t.calls.wrapping_add(1);
        // リーサル計算：全世界で勝てる手順があれば、本体の探索をせずにその手順を打つ
        if t.lethal.nodes > 0 {
            if let Some(line) = lethal::solve(env, &t.belief, &t.lethal, seed ^ 0x1E7A1, &mut t.lethal_stats) {
                t.memory.visit(env);
                t.calls = t.calls.wrapping_add(1);
                if t.cfg.reuse_lines {
                    t.lines.store(env, &line, line[0]);
                }
                return Ok(i32::from(line[0]));
            }
        }
        let visited = t.memory.visit(env);
        if let Some(n) = &t.net {
            n.root.store(env.decision_player(), std::sync::atomic::Ordering::Relaxed);
        }
        let base: &dyn Evaluator = match &t.net {
            Some(n) => n,
            None => &t.ev,
        };
        let mut acfg = t.aggro;
        // 葉では次の自分のターンが始まっていることがあるので、温存するかどうかは探索を始めた局面のターンで決める
        if env.core.state.players[env.decision_player() as usize].turns_started > 3 {
            acfg.xpp_hold = 0.0;
        }
        acfg.xpp_hold += aggro::second_xpp(&env.core, env.decision_player(), t.aggro.second_plan);
        let aggro = aggro::Aggro { inner: base, cfg: acfg, root: env.decision_player() };
        let ev: &dyn Evaluator = if acfg.active() { &aggro } else { base };
        let out = if t.compact {
            analyze_compact(env, &t.cfg, &t.belief, ev, seed, &visited, &mut t.last, t.deeper, t.race, t.hand)
        } else {
            analyze_chunked(env, &t.cfg, &t.belief, ev, seed, &visited, t.world_chunk)
        };
        if let Some(n) = &t.net {
            if n.failed.swap(false, std::sync::atomic::Ordering::Relaxed) {
                return Err("value callback failed".into());
            }
        }
        if let Some(e) = out.error() {
            return Err(e.to_string());
        }
        t.calls = t.calls.wrapping_add(1);
        t.last_q = out.q.clone();
        // 倒し切れる手順があるときは加点で手を変えない
        let action = if out.all_lethal {
            out.action
        } else if let Some(a) = with_policy(t, env, &out.q, seed ^ 0x5011)? {
            a
        } else {
            with_prior(&out.q, &t.prior).unwrap_or(out.action)
        };
        if t.cfg.reuse_lines {
            let line: &[u16] = if out.all_lethal { &out.line } else { &[] };
            t.lines.store(env, line, action);
        }
        Ok(i32::from(action))
    })
}

/// 直近の `swb_teacher_act` の探索の規模を out に書く（compact のときだけ意味がある）。
/// 順に: 葉の数、展開した手の数、node_cap で打ち切られた探索の数、探索の数、価値の問い合わせ数（累計）、うちキャッシュで済んだ数（累計）、
/// 相手のリーサルを調べた数、見つかった数、うち応手のビームが見落としていた数、次の自分の手番を調べた数、倒し切れた数、リーサル読みの時間（マイクロ秒）。
/// 書いた個数を返す。
#[no_mangle]
pub unsafe extern "C" fn swb_teacher_stats(t: *mut TeacherHandle, out: *mut u64, n: i32) -> i32 {
    guarded(-1, || {
        let t = t.as_mut().ok_or("null teacher")?;
        if out.is_null() {
            return Err("null output buffer".into());
        }
        let (asked, hits) = match &t.net {
            Some(net) => {
                let c = net.cache.lock().unwrap_or_else(|e| e.into_inner());
                (c.asked, c.hits)
            }
            None => (0, 0),
        };
        let l = &t.last;
        let vals = [
            l.leaves, l.expanded, l.capped, l.searches, asked, hits,
            l.opp_checks, l.opp_lethal, l.opp_missed, l.next_checks, l.next_lethal, l.race_micros,
        ];
        let k = vals.len().min(n.max(0) as usize);
        std::slice::from_raw_parts_mut(out, k).copy_from_slice(&vals[..k]);
        Ok(k as i32)
    })
}

/// リーサル計算の記録（累計）を out に書く。順に: 計算した回数、見つかった回数、展開した手の数、
/// かかった時間（マイクロ秒）、直近の計算の時間（マイクロ秒）、時間切れの回数。書いた個数を返す。
#[no_mangle]
pub unsafe extern "C" fn swb_teacher_lethal_stats(t: *mut TeacherHandle, out: *mut u64, n: i32) -> i32 {
    guarded(-1, || {
        let t = t.as_mut().ok_or("null teacher")?;
        if out.is_null() {
            return Err("null output buffer".into());
        }
        let s = &t.lethal_stats;
        let vals = [s.checks, s.found, s.nodes, s.micros, s.last_micros, s.timeouts];
        let k = vals.len().min(n.max(0) as usize);
        std::slice::from_raw_parts_mut(out, k).copy_from_slice(&vals[..k]);
        Ok(k as i32)
    })
}

// ---- 対局そのもの（設定どうしの直接対決用。両者の伏せ札を含む本当の局面） ----

/// 40 枚ずつのデッキで対局を始める。first は先攻（0 か 1）。失敗で null。`swb_env_free` で解放。
/// 探索 Bot は手番側から見える情報だけを使って伏せ札を推定するので、この局面をそのまま `swb_teacher_act` に渡してよい。
#[no_mangle]
pub unsafe extern "C" fn swb_game_new(
    deck_a: *const i64,
    class_a: i64,
    deck_b: *const i64,
    class_b: i64,
    seed: u64,
    first: i64,
) -> *mut Env {
    guarded(std::ptr::null_mut(), || {
        if !swb_core::bundle::is_loaded() {
            return Err("call swb_load_bundle first".into());
        }
        if deck_a.is_null() || deck_b.is_null() {
            return Err("null deck".into());
        }
        let n = swb_core::env::CONSTRUCTED_DECK_SIZE;
        let spec = swb_core::search::arena::GameSpec {
            deck_a: std::slice::from_raw_parts(deck_a, n).to_vec(),
            class_a,
            deck_b: std::slice::from_raw_parts(deck_b, n).to_vec(),
            class_b,
            seed,
            first,
        };
        Ok(Box::into_raw(Box::new(swb_core::search::arena::new_env(&spec)?)))
    })
}

/// 手番側から見える情報だけの局面の伏せ札を、t の推定（登録デッキ）で seed ごとに埋めた局面を新しく作る。
/// 実戦の局面から続きを打つためのもの。失敗で null。`swb_env_free` で解放。
#[no_mangle]
pub unsafe extern "C" fn swb_env_sample(t: *mut TeacherHandle, env: *const Env, seed: u64) -> *mut Env {
    guarded(std::ptr::null_mut(), || {
        let t = t.as_ref().ok_or("null teacher")?;
        let env = env.as_ref().ok_or("null env")?;
        let world = compact::sample_world(env, env.decision_player(), &t.belief, &t.hand, seed).map_err(|e| format!("determinize: {e:?}"))?;
        Ok(Box::into_raw(Box::new(world)))
    })
}

/// viewer（0 か 1）から見える情報だけの LiveSpec JSON。`swb_free_string` で解放。失敗で null。
#[no_mangle]
pub unsafe extern "C" fn swb_env_view(env: *const Env, viewer: i64, seed: u64) -> *mut c_char {
    guarded(std::ptr::null_mut(), || {
        let env = env.as_ref().ok_or("null env")?;
        let spec = live::view(env, viewer, seed).map_err(|e| format!("view: {e:?}"))?;
        Ok(into_raw(serde_json::to_string(&spec).map_err(|e| e.to_string())?))
    })
}

/// 局面の状態。0: p0 の番、1: p1 の番、2: p0 の勝ち、3: p1 の勝ち、4: 引き分けか打ち切り。失敗で -1。
#[no_mangle]
pub unsafe extern "C" fn swb_env_status(env: *mut Env) -> i32 {
    guarded(-1, || {
        let env = env.as_mut().ok_or("null env")?;
        if env.core.terminated() || env.truncated {
            return Ok(match env.core.state.winner() {
                Some(0) => 2,
                Some(1) => 3,
                _ => 4,
            });
        }
        Ok(env.decision_player() as i32)
    })
}

/// 局面のターン数。
#[no_mangle]
pub unsafe extern "C" fn swb_env_turn(env: *mut Env) -> i64 {
    guarded(-1, || Ok(env.as_ref().ok_or("null env")?.core.turn()))
}

/// 局面を複製する。`swb_env_free` で解放。失敗で null。
#[no_mangle]
pub unsafe extern "C" fn swb_env_clone(env: *const Env) -> *mut Env {
    guarded(std::ptr::null_mut(), || Ok(Box::into_raw(Box::new(env.as_ref().ok_or("null env")?.clone()))))
}

/// n 個の局面の観測（n×1792）と合法手（n×112）をまとめて書く。合法手は本番のエクストラPPの使い方に合わせて減らす（rollout::arena_mask）。手の説明は作らない。成功で 0。
#[no_mangle]
pub unsafe extern "C" fn swb_envs_obs(envs: *const *mut Env, n: i32, obs: *mut u8, mask: *mut u8) -> i32 {
    guarded(-1, || {
        if envs.is_null() || obs.is_null() || mask.is_null() || n < 0 {
            return Err("bad buffer".into());
        }
        let osz = swb_core::obs_v4::OBS_V4_SIZE;
        for i in 0..n as usize {
            let env = (*envs.add(i)).as_mut().ok_or("null env")?;
            let row = std::slice::from_raw_parts_mut(obs.add(i * osz), osz);
            let me = env.decision_player();
            swb_core::search::eval::EvalPosition::new(env, me).encode_policy(row).map_err(|e| format!("{e:?}"))?;
            let m = env.action_mask().map_err(|e| format!("{e:?}"))?;
            for (a, &legal) in m.iter().enumerate().take(ACTION_SIZE) {
                *mask.add(i * ACTION_SIZE + a) = legal as u8;
            }
            rollout::arena_mask(env, row, std::slice::from_raw_parts_mut(mask.add(i * ACTION_SIZE), ACTION_SIZE))?;
        }
        Ok(0)
    })
}

/// 直近の `swb_teacher_act` で、続きを方策で打って比べた候補と平均の形勢を書く。書いた個数を返す（比べていなければ 0）。
#[no_mangle]
pub unsafe extern "C" fn swb_teacher_last_roll(t: *mut TeacherHandle, actions: *mut i32, values: *mut f32, cap: i32) -> i32 {
    guarded(-1, || {
        let t = t.as_ref().ok_or("null teacher")?;
        if actions.is_null() || values.is_null() || cap < 0 {
            return Err("bad buffer".into());
        }
        let n = t.last_roll.len().min(cap as usize);
        for (i, &(a, v)) in t.last_roll.iter().take(n).enumerate() {
            *actions.add(i) = i32::from(a);
            *values.add(i) = v;
        }
        Ok(n as i32)
    })
}

/// 指定した手 `actions`（n 個）ごとに、同じ `worlds` 個の世界で打ち、続きを両者とも方策で `depth` 手番先まで進めた形勢の平均（手番の側から見た -1〜1）を `out` に書く。
/// 候補の絞り込みをせず、どの手も同じ条件で比べるためのもの（候補から漏れた手の調査、学習の教師作り）。`swb_teacher_set_policy_fn` が必要。成功で 0。
#[no_mangle]
pub unsafe extern "C" fn swb_teacher_rollout(t: *mut TeacherHandle, env: *mut Env, actions: *const i32, n: i32, worlds: i32, depth: i32, seed: u64, out: *mut f32) -> i32 {
    guarded(-1, || {
        let t = t.as_mut().ok_or("null teacher")?;
        let env = env.as_mut().ok_or("null env")?;
        if actions.is_null() || out.is_null() || n <= 0 || worlds <= 0 || depth <= 0 {
            return Err("bad rollout arguments".into());
        }
        let p = t.policy.ok_or("no policy")?;
        let mask = env.action_mask().map_err(|e| format!("mask: {e:?}"))?;
        let acts = std::slice::from_raw_parts(actions, n as usize);
        if acts.iter().any(|&a| a < 0 || !mask.get(a as usize).copied().unwrap_or(false)) {
            return Err("illegal action".into());
        }
        let acts: Vec<u16> = acts.iter().map(|&a| a as u16).collect();
        let v = rollout::rollout(&p, env, &t.belief, &t.hand, &acts, worlds as usize, i64::from(depth), seed, t.cfg.threads)?;
        std::slice::from_raw_parts_mut(out, n as usize).copy_from_slice(&v);
        Ok(0)
    })
}
