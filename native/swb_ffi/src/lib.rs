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
    heur: Heuristic,
    failed: std::sync::atomic::AtomicBool,
}

// 探索は threads=1 で回すので、コールバックは常に呼び出し元のスレッドから呼ばれる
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
            return self.heur.eval_positions(items, out, false);
        }
        let n = items.len();
        if n == 0 {
            return;
        }
        let osz = swb_core::obs_v4::OBS_V4_SIZE;
        let mut heur = vec![0f32; n];
        if self.alpha < 1.0 {
            self.heur.eval_positions(items, &mut heur, true);
        }
        // コールバックには VALUE_BATCH 局面ずつ渡す（一度に渡す量で受け側のメモリのピークが決まるため）
        let mut buf = vec![0u8; n.min(VALUE_BATCH) * osz];
        let mut vals = vec![0f32; n.min(VALUE_BATCH)];
        for (start, part) in items.chunks(VALUE_BATCH).enumerate().map(|(i, c)| (i * VALUE_BATCH, c)) {
            let m = part.len();
            let mut flips = Vec::with_capacity(m);
            for (p, dst) in part.iter().zip(buf.chunks_exact_mut(osz)) {
                match p.encode_value(dst) {
                    Ok(f) => flips.push(f),
                    Err(_) => {
                        self.failed.store(true, std::sync::atomic::Ordering::Relaxed);
                        out.fill(f32::NAN);
                        return;
                    }
                }
            }
            if (self.f)(self.ctx as *mut std::ffi::c_void, buf.as_ptr(), m as i32, vals.as_mut_ptr()) != 0 {
                self.failed.store(true, std::sync::atomic::Ordering::Relaxed);
                out.fill(f32::NAN);
                return;
            }
            for j in 0..m {
                let v = if flips[j] { -vals[j] } else { vals[j] };
                out[start + j] = self.alpha * v + (1.0 - self.alpha) * heur[start + j];
            }
        }
    }
    fn win_value(&self) -> f32 {
        1.0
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
            heur: Heuristic { w: t.ev.w.clone() },
            failed: std::sync::atomic::AtomicBool::new(false),
        });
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

/// 探索して手を選ぶ。戻り値は行動番号（0..112）、失敗で -1。局面は進めない。
#[no_mangle]
pub unsafe extern "C" fn swb_teacher_act(t: *mut TeacherHandle, env: *mut Env) -> i32 {
    guarded(-1, || {
        let t = t.as_mut().ok_or("null teacher")?;
        let env = env.as_mut().ok_or("null env")?;
        if t.cfg.reuse_lines {
            if let Some(a) = t.lines.take(env) {
                t.memory.visit(env);
                return Ok(i32::from(a));
            }
        }
        let seed = t.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ t.calls.wrapping_add(1);
        let visited = t.memory.visit(env);
        let ev: &dyn Evaluator = match &t.net {
            Some(n) => n,
            None => &t.ev,
        };
        let out = analyze_chunked(env, &t.cfg, &t.belief, ev, seed, &visited, t.world_chunk);
        if let Some(n) = &t.net {
            if n.failed.swap(false, std::sync::atomic::Ordering::Relaxed) {
                return Err("value callback failed".into());
            }
        }
        if let Some(e) = out.error() {
            return Err(e.to_string());
        }
        t.calls = t.calls.wrapping_add(1);
        if t.cfg.reuse_lines {
            let line: &[u16] = if out.all_lethal { &out.line } else { &[] };
            t.lines.store(env, line, out.action);
        }
        Ok(i32::from(out.action))
    })
}
