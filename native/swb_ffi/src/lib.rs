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
