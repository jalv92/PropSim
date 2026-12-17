//! The tick loop of `engine.resolve`, compiled.
//!
//! engine.py holds the same loop in Python, and that one is the reference: the
//! reasons behind every rule are written there. The order of the tests is part
//! of the rules, and so is the order of every sum and product, because the two
//! loops have to agree to the last bit. `test_kernel.py` checks that they do.
//!
//! After any change here: `python3 kernel.py --build`, then `python3 test_kernel.py`.

/// Layout of `Scan` and meaning of the codes below. kernel.py carries the same number.
const VERSION: i64 = 1;

const BAD_INPUT: i64 = -1;
const RAN_OUT: i64 = 0;
const GAP: i64 = 1;
const STOP: i64 = 2;
const TARGET: i64 = 3;
const GOVERNOR: i64 = 4;
/// Not an exit: a bar closed, and Python has to ask the strategy for its bracket.
const BAR: i64 = 5;

/// One open trade. Every field is 8 bytes, so Python and Rust agree on the layout.
#[repr(C)]
pub struct Scan {
    // the tape and the limits of the scan
    n: i64,
    end: i64,
    gap_limit: i64,
    next_open: i64,
    // the trade
    direction: i64,
    fill: f64,
    be: f64,
    be_stop: f64,
    target_through: i64,
    // the daily governor
    governed: i64,
    day_pnl: f64,
    day_target: f64,
    day_loss: f64,
    point_value: f64,
    contracts: f64,
    // carried from one call to the next
    i: i64,
    resumed: i64,
    armed: i64,
    moved: i64,
    stop: f64,
    target: f64,
    lo: f64,
    hi: f64,
    mdd: f64,
    // the answer
    exit_i: i64,
    exit_px: f64,
}

fn scan<T: Copy + Into<f64>>(ts: &[i64], px: &[T], s: &mut Scan) -> i64 {
    let up = s.direction > 0;
    let d = s.direction as f64;
    let mut resumed = s.resumed != 0;
    for i in s.i as usize..s.end.max(s.i) as usize {
        if !resumed {
            if ts[i].wrapping_sub(ts[i - 1]) > s.gap_limit {
                s.exit_i = i as i64 - 1;
                s.exit_px = px[i - 1].into();
                return GAP;
            }
            if i as i64 == s.next_open {
                s.i = i as i64;
                s.resumed = 1;
                return BAR;
            }
        }
        resumed = false;
        let p: f64 = px[i].into();
        if p < s.lo {
            s.lo = p;
        }
        if p > s.hi {
            s.hi = p;
        }
        let drop = if up { s.hi - p } else { p - s.lo };
        if drop > s.mdd {
            s.mdd = drop;
        }
        if s.armed != 0 && (if up { p >= s.be } else { p <= s.be }) {
            s.stop = s.be_stop;
            s.armed = 0;
            s.moved = 1;
        }
        if if up { p <= s.stop } else { p >= s.stop } {
            s.exit_i = i as i64;
            // Python's min() and max(): on a tie the stop wins, even 0.0 against -0.0.
            let beyond = if up { p < s.stop } else { p > s.stop };
            s.exit_px = if beyond { p } else { s.stop };
            return STOP;
        }
        let reached = match (s.target_through != 0, up) {
            (true, true) => p > s.target,
            (true, false) => p < s.target,
            (false, true) => p >= s.target,
            (false, false) => p <= s.target,
        };
        if reached {
            s.exit_i = i as i64;
            s.exit_px = s.target;
            return TARGET;
        }
        if s.governed != 0 {
            let total = s.day_pnl + (p - s.fill) * d * s.point_value * s.contracts;
            if (s.day_target > 0.0 && total >= s.day_target)
                || (s.day_loss > 0.0 && total <= -s.day_loss)
            {
                s.exit_i = i as i64;
                s.exit_px = p;
                return GOVERNOR;
            }
        }
    }
    RAN_OUT
}

/// # Safety
/// `ts` and `px` must point to `s.n` values each, and `s` to a `Scan`.
unsafe fn enter<T: Copy + Into<f64>>(ts: *const i64, px: *const T, s: *mut Scan) -> i64 {
    let s = &mut *s;
    if ts.is_null() || px.is_null() || s.i < 1 || s.end > s.n {
        return BAD_INPUT;
    }
    let n = s.n as usize;
    scan(
        std::slice::from_raw_parts(ts, n),
        std::slice::from_raw_parts(px, n),
        s,
    )
}

/// # Safety
/// See `enter`.
#[no_mangle]
pub unsafe extern "C" fn propsim_scan_f32(ts: *const i64, px: *const f32, s: *mut Scan) -> i64 {
    enter(ts, px, s)
}

/// # Safety
/// See `enter`.
#[no_mangle]
pub unsafe extern "C" fn propsim_scan_f64(ts: *const i64, px: *const f64, s: *mut Scan) -> i64 {
    enter(ts, px, s)
}

#[no_mangle]
pub extern "C" fn propsim_version() -> i64 {
    VERSION
}

/// FNV-1a of this file, so a binary older than its source can be told apart.
#[no_mangle]
pub extern "C" fn propsim_source() -> u64 {
    const HASH: u64 = {
        let text = include_bytes!("lib.rs");
        let (mut hash, mut k) = (0xcbf2_9ce4_8422_2325u64, 0);
        while k < text.len() {
            hash = (hash ^ text[k] as u64).wrapping_mul(0x0100_0000_01b3);
            k += 1;
        }
        hash
    };
    HASH
}
