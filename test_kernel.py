#!/usr/bin/env python3
"""The compiled fill loop and the Python one must be the same function.

    python3 test_kernel.py                  # 4,000 random cases, a few seconds
    python3 test_kernel.py --cases 100000
    python3 test_kernel.py --tape           # your own ticks and strategies instead

`engine.resolve` runs every case twice, once on each loop, and the two trade
lists have to match in every field, to the last bit and down to the type. There
is no tolerance on purpose: a verdict hangs on these numbers, and "almost the
same fill" is a different fill.
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import time

import numpy as np

import engine
import kernel
import tape as tp

REASONS = ("stop", "be", "target", "timeout", "close", "flatten", "gap", "governor")


# Bracket managers, including the ones that ask for what the engine refuses.
def _identity(b, eb, d, f, s, t, p): return s, t
def _nothing(b, eb, d, f, s, t, p): return None
def _loosen(b, eb, d, f, s, t, p): return s - d * 3.0, t
def _through(b, eb, d, f, s, t, p): return s, f - d * 50.0
def _trail(b, eb, d, f, s, t, p): return float(b["c"][-1]) - d * 2.0, t
def _wander(b, eb, d, f, s, t, p):
    k = len(b["c"])
    return None if k % 3 == 0 else (s + d * 0.25 * (k % 4), t + d * 0.25 * (k % 5 - 2))


MANAGERS = (_identity, _nothing, _loosen, _through, _trail, _wander)


def random_case(rng):
    """One made-up tape and one call to `resolve` with a random set of features."""
    n = int(rng.integers(2, 1200))
    hour = int(rng.choice([9, 15, 18]))
    start = tp.to_net(dt.datetime(2026, 7, int(rng.integers(6, 10)), hour, 30))
    step_s = rng.exponential(rng.choice([0.02, 0.5, 5.0, 30.0]), n)
    step_s[rng.random(n) < 0.1] = 0.0                           # prints on the same instant
    step_s[rng.random(n) < rng.choice([0.0, 0.004])] += rng.uniform(100, 400)
    ts = start + np.cumsum((step_s * tp.TPS).astype(np.int64))
    for cut in rng.integers(0, n, int(rng.integers(0, 3))):     # the next session
        ts[cut:] += int(rng.integers(8, 20)) * 3600 * tp.TPS
    tick = float(rng.choice([0.25, 0.1, 1.0]))
    base = 80_000 if rng.random() < 0.9 else 0                  # now and then, a market around zero
    walk = rng.integers(-2, 3, n)
    walk[rng.random(n) < 0.01] *= int(rng.integers(5, 40))      # price jumps through levels
    px = ((base + np.cumsum(walk)) * tick).astype(rng.choice([np.float32, np.float64]))
    px[(px == 0) & (rng.random(n) < 0.5)] = -0.0                # equal to 0.0, and still not the same float
    tape = dict(ts=ts, px=px, vol=np.ones(n, np.int32), side=np.zeros(n, np.int8))

    m = int(rng.integers(1, 20))
    idx = np.sort(rng.integers(0, n + 2, m))                    # a couple past the end
    d = rng.choice([-1, 1], m)
    ref = px[np.minimum(idx, n - 1)].astype(float)
    off = (lambda: rng.integers(-1, 40, m) * tick + rng.choice([0.0, 0.0, 0.013]))
    stop, target = ref - d * off(), ref + d * off()
    costs = engine.Costs(commission=float(rng.choice([0.0, 4.36])),
                         slippage_ticks=float(rng.choice([0, 1, 2, 2.5])), tick_size=tick,
                         point_value=float(rng.choice([2.0, 20.0, 50.0])))
    # Half the calls carry numpy's own numbers and booleans, as research scripts do.
    raw = rng.random() < 0.5
    num, yes = (lambda v: v if raw else float(v)), (np.True_ if raw else True)
    kw = dict(cooldown_min=rng.choice([0.0, 0.0, 0.5, 5.0]), timeout_min=num(rng.choice([0.2, 3, 60, 1440])),
              contracts=num(rng.choice([1, 1, 4])))
    maybe = (lambda p: rng.random() < p)
    if maybe(.2): kw["limit_px"] = ref + rng.integers(-3, 4, m) * tick
    if maybe(.4): kw.update(be_trigger=ref + d * rng.integers(0, 15, m) * tick,
                            be_offset_ticks=num(rng.choice([0, 0, 2, 5])))
    elif maybe(.1): kw["be_offset_ticks"] = None                # unused without a trigger
    if maybe(.3): kw.update(day_target=num(rng.choice([0, 50, 400])), day_loss=num(rng.choice([0, 40, 300])))
    if maybe(.1): kw["gov_day"] = tp.day_index(ts - 18 * 3600 * tp.TPS)
    if maybe(.3): kw.update(flatten_hhmm=hour * 100 + 30 + int(rng.integers(1, 29)),
                            flatten_offset_s=int(rng.choice([0, 0, 18 * 3600])))
    if maybe(.2): kw["target_trade_through"] = yes
    if maybe(.2): kw["timeout_at_or_after"] = yes
    if maybe(.2): kw["fast_static"] = True
    if maybe(.15): kw["max_gap_s"] = float(rng.choice([20.0, 1e13]))   # or no limit at all
    if maybe(.35):
        kw.update(on_bar_close=MANAGERS[int(rng.integers(len(MANAGERS)))], params={},
                  bars=tp.build_bars(tape, int(rng.choice([5, 60, 300]))))
    return (tape, idx, d, stop, target, costs), kw


def both(args, kw):
    """The same call on each loop: (python, compiled)."""
    lib = kernel.LIB
    kernel.LIB = None
    try:
        python = engine.resolve(*args, **kw)
    finally:
        kernel.LIB = lib
    return python, engine.resolve(*args, **kw)


def test_same_trades(cases, seed=1):
    seen, features = collections.Counter(), collections.Counter()
    for k in range(cases):
        args, kw = random_case(np.random.default_rng((seed, k)))
        python, compiled = both(args, kw)
        # repr, not ==: it also tells 0.0 from -0.0 and a float from a np.float64.
        for a, b in zip(python, compiled):
            assert repr(a) == repr(b), f"case {k} {sorted(kw)}\n  python   {a}\n  compiled {b}"
        assert len(python) == len(compiled), (k, len(python), len(compiled))
        seen.update(t.reason for t in python)
        features.update(list(kw) if python else ())
    # Agreement on cases that never happen proves nothing.
    for r in REASONS:
        assert seen[r] >= cases // 200, f"only {seen[r]} exits by {r!r}: {dict(seen)}"
    for f in ("limit_px", "be_trigger", "day_target", "gov_day", "flatten_hhmm", "target_trade_through",
              "timeout_at_or_after", "on_bar_close", "max_gap_s"):
        assert features[f] >= cases // 40, f"{f} was hardly tried: {dict(features)}"
    return seen


def test_the_compiled_loop_is_the_one_running():
    args, _ = random_case(np.random.default_rng(5))
    calls, real = [], kernel.scanner
    def spy(ts, px):
        scan = real(ts, px)
        return lambda s: calls.append(1) or scan(s)
    kernel.scanner = spy
    try:
        engine.resolve(*args)
    finally:
        kernel.scanner = real
    assert calls, "engine.resolve never called the compiled loop"


def test_what_it_cannot_take_goes_to_python():
    """Whole-number prices and strided arrays are legal tapes the kernel has no code for."""
    (tape, *rest), kw = random_case(np.random.default_rng(5))
    whole = dict(tape, px=np.round(tape["px"]).astype(np.int64))
    strided = {k: np.repeat(v, 2)[::2] for k, v in tape.items()}
    assert kernel.scanner(whole["ts"], whole["px"]) is None
    assert kernel.scanner(strided["ts"], strided["px"]) is None
    for t in (whole, strided):
        python, other = both((t, *rest), kw)
        assert repr(python) == repr(other)


def test_a_negative_entry_is_refused():
    """numpy would read it as "from the end": a trade on a tick nobody chose."""
    (tape, _, *rest), _ = random_case(np.random.default_rng(5))
    lib = kernel.LIB
    for kernel.LIB in (None, lib):
        try:
            engine.resolve(tape, [-1], *(v[:1] for v in rest[:3]), rest[3])
        except ValueError:
            continue
        raise AssertionError("entry index -1 was filled")


def test_the_binary_was_built_from_this_source():
    """A lib.rs edited without rebuilding would ship yesterday's fills."""
    assert kernel.LIB.propsim_source() == kernel.source_hash(), \
        "kernel/src/lib.rs changed after this binary was built -- run: python3 kernel.py --build"


def compare_on_tape(contract):
    """Every strategy on this machine, yours included, on real ticks and on both loops."""
    import plugins
    contract = contract or tp.sample_contract()
    if contract is None:
        raise SystemExit("no ticks prepared on this machine: python3 tape.py --build 'NQ 09-26'")
    plugins.register_all()
    total, spent, lib, ctx = 0, [0.0, 0.0], kernel.LIB, None
    # Most of a backtest is the strategy finding its entries, the same work on either
    # loop, so the time inside `resolve` is counted apart.
    resolve, loop = engine.resolve, [0.0, 0.0]
    def timed(*a, **k):
        t0 = time.perf_counter()
        out = resolve(*a, **k)
        loop[kernel.LIB is not None] += time.perf_counter() - t0
        return out
    engine.resolve = timed
    # There are only two tapes, regular hours and the full session. Grouped, so each
    # is prepared once and only one is held at a time.
    for name in sorted(engine.LIBRARY, key=lambda s: bool(engine.LIBRARY[s].full_session)):
        if ctx is None or ctx["rth_only"] == bool(engine.LIBRARY[name].full_session):
            ctx = None
            ctx = engine.prepare(contract, 300, strategy=name)
        trades, secs = [], []
        for kernel.LIB in (None, lib):
            t0 = time.perf_counter()
            trades.append(engine.backtest(contract, name, 300, ctx=ctx)[0])
            secs.append(time.perf_counter() - t0)
        for a, b in zip(*trades):
            assert repr(a) == repr(b), f"{name}\n  python   {a}\n  compiled {b}"
        assert len(trades[0]) == len(trades[1]), (name, len(trades[0]), len(trades[1]))
        total += len(trades[0])
        spent = [a + b for a, b in zip(spent, secs)]
        print(f"{name:<20}{len(trades[0]):>7,} trades identical   python {secs[0]:7.3f}s   "
              f"compiled {secs[1]:7.3f}s   {secs[0] / secs[1]:5.1f}x")
    print(f"kernel OK on {contract}: {total:,} trades identical in both loops, "
          f"python {spent[0]:.1f}s, compiled {spent[1]:.1f}s; inside resolve "
          f"python {loop[0]:.2f}s, compiled {loop[1]:.2f}s ({loop[0] / loop[1]:.0f}x)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--tape", nargs="?", const="", metavar="CONTRACT",
                    help="compare on prepared ticks instead of random cases")
    a = ap.parse_args()
    if kernel.LIB is None:
        raise SystemExit(f"nothing to compare: {kernel.STATUS}")
    if a.tape is not None:
        return compare_on_tape(a.tape)
    test_the_binary_was_built_from_this_source()
    test_the_compiled_loop_is_the_one_running()
    test_what_it_cannot_take_goes_to_python()
    test_a_negative_entry_is_refused()
    seen = test_same_trades(a.cases, a.seed)
    print(f"kernel OK: {a.cases:,} random cases, {sum(seen.values()):,} trades identical in both loops "
          f"({', '.join(f'{r} {seen[r]:,}' for r in REASONS)})")


if __name__ == "__main__":
    main()
