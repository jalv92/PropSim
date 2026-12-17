#!/usr/bin/env python3
"""Backtest engine: run a strategy over the tick tape at any timeframe.

    python3 engine.py --list
    python3 engine.py --strategy ma_cross --contract "NQ 09-26" --tf 5m
    python3 engine.py --strategy sweep_follow --contract "NQ 09-26" --tf 30s \
                      --start 2026-06-15 --end 2026-07-20

Three inputs define a run, and all three are explicit here because leaving any
of them implicit is how incomparable results get compared:

    contract + date range   which market data
    strategy + parameters   what is being tested
    timeframe               what the strategy actually sees

Timeframe is a first-class input rather than a property of the data: bars are
built from ticks on demand, so 1m and 5m runs of the same strategy are measured
against *identical* ticks. It is carried in SECONDS (`tf_secs`) so that a
30-second bar and a 2-minute bar are the same kind of number; NinjaTrader's
Type/Value pair is rebuilt only for display, by `tape.tf_label`.

ARCHITECTURE, and it follows a measurement. Signal generation is
path-independent and vectorises over bars. Fill resolution is path-dependent
and cannot -- but it only has to run between entry and exit, which at a few
trades per day is 1-2% of ticks. Running a scalar loop over every tick, as the
obvious implementation does, is roughly 50x more work than the problem needs.

FILLS ARE PESSIMISTIC BY CONSTRUCTION. Entries pay slippage; when a stop and a
target both fall inside the same unresolved window the stop is taken. This is
deliberate: a backtest that flatters itself is worse than no backtest, and
measured on real trades a 0-to-5-tick slippage assumption moved a t-statistic
from +2.19 to +0.45 -- the assumption decides the answer, so it is a parameter
and never a hidden constant.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field, replace

import numpy as np

import kernel
import tape as tp

TICK_SIZE = 0.25            # NQ. Only the `Costs` defaults and the plugin
POINT_VALUE = 20.0          # sandbox; `backtest` resolves the real pair.

# WHAT ONE POINT IS WORTH, and the minimum increment, per root symbol. This
# used to be the two constants above with a comment saying the caller overrides
# them per instrument, and NO CALLER EVER DID: every contract this project can
# be pointed at was priced as NQ. On an MNQ tape -- a tenth the size, same
# ticks, same prices, so nothing on screen looks wrong -- that reported ten
# times the P&L, ten times the drawdown, and a prop-firm verdict for an account
# that was never traded. NinjaTrader's own MasterInstruments table is the
# source of truth (see `instrument`); this table is the fallback for when that
# database cannot be read, and the place to add anything it does not list.
INSTRUMENTS = {
    "NQ": (20.0, 0.25),  "MNQ": (2.0, 0.25),
    "ES": (50.0, 0.25),  "MES": (5.0, 0.25),
    "YM": (5.0, 1.0),    "MYM": (0.5, 1.0),
    "RTY": (50.0, 0.10), "M2K": (5.0, 0.10),
}


def instrument(contract: str) -> tuple[float, float]:
    """(point value, tick size) for a tape contract, e.g. 'MNQ 09-26'.

    Raises rather than guessing: a wrong multiplier is invisible in every
    number it corrupts, so an unknown symbol has to stop the run.
    """
    if contract == "ALL":
        # Local import for the same reason `prepare` does it: `continuous`
        # imports `tape`, and a module-scope import here makes that circular.
        import continuous as _c
        root = _c.ROOT
    else:
        root = contract.split()[0]
    import nttrades                    # local: pulls in sqlite, and only this needs it
    pair = nttrades.master_instruments().get(root) or INSTRUMENTS.get(root)
    if not pair:
        raise SystemExit(
            f"{contract}: no point value for {root!r}. NinjaTrader's database does "
            f"not list it and it is not in engine.INSTRUMENTS — add it there rather "
            f"than letting the backtest price it as some other instrument.")
    return pair


# --------------------------------------------------------------------------
# strategy library
# --------------------------------------------------------------------------

@dataclass
class Param:
    default: float
    lo: float
    hi: float
    desc: str
    # A DECISION, NOT A DIAL. A session window is a statement about when you are
    # willing to trade; sweeping it answers "which hours of these 27 days paid
    # best", which is fitting the calendar and charges the ledger for the
    # privilege. The optimizer leaves these at their default and says so, the
    # same way it already does for a flag.
    fixed: bool = False


class Strategy:
    """A strategy turns bars (and optionally the raw tape) into entries.

    `entries` returns parallel arrays: the TICK index to enter at, the
    direction, and the stop/target prices. The engine resolves the outcome; a
    strategy never decides its own fill, which keeps the pessimism in one place.

    A setup that enters on a resting limit (a retrace to a level) may return a
    fifth array of limit prices; the engine then fills there instead of at the
    tick that reached it.
    """
    name = "base"
    label = "Base"
    uses_ticks = False
    # A strategy whose session is not RTH says so HERE rather than relying on the
    # caller to remember. An overnight setup handed an RTH-filtered tape does not
    # fail -- it silently finds nothing, which reads exactly like "no edge".
    full_session = False
    # Seconds past midnight ET at which this setup's TRADING day starts. It is 0
    # -- the calendar day -- for everything that trades one RTH session, and it
    # matters only to the daily governor: `tape.day_index` cuts at midnight, so a
    # setup whose session opens at 18:00 would otherwise have its evening windows
    # and the next morning's 09:30 window counted as two different days, while
    # NinjaTrader resets its daily P&L once, at the session begin.
    session_offset_s = 0
    # THE INSTRUMENT'S MINIMUM PRICE INCREMENT, set on the instance by
    # `backtest` from the contract that is actually running. Every setup here
    # sizes its stops, targets and filters in TICKS, and until this existed they
    # multiplied by the module constant -- NQ's 0.25 -- on every tape. So a
    # 40-tick stop on MYM (tick 1.00) was placed 10 points away and the engine
    # then charged slippage and measured risk at 1.00 a tick: the strategy and
    # the engine disagreed about what a tick was, silently, and the two numbers
    # only ever matched because NQ, MNQ, ES and MES all happen to be 0.25.
    # The class default keeps a strategy constructed directly -- a selfcheck, a
    # plugin's own fixtures -- working exactly as before.
    tick = TICK_SIZE
    # Same contract, same reason: a setup that sizes anything in DOLLARS -- a
    # daily governor, a risk cap -- needs the running instrument's multiplier
    # and not NQ's. Set beside `tick` by `backtest`.
    point_value = POINT_VALUE
    params: dict[str, Param] = {}
    # BAR-CLOSE BRACKET MANAGEMENT. `None` means the bracket is placed once and
    # never moves -- every strategy written before this existed. A setup that
    # wants a trailing stop or a moving target defines the method instead, and
    # `backtest` finds it here:
    #
    #   def on_bar_close(self, bars, entry_b, direction, fill, stop, target, p):
    #       """Reprice the bracket at the close of the last bar in `bars`.
    #
    #       `bars` is the engine's own bar dict TRUNCATED to the bars that have
    #       closed: `bars["c"][-1]` is the close that just printed and there is
    #       no bar after it to read. The hook cannot look ahead because the
    #       future is not in the object it was handed, not merely because a
    #       comment forbids it.
    #
    #       `entry_b` indexes the bar the entry tick fell in, so "since entry"
    #       is a slice the callback can take itself. `fill` is the ACTUAL fill
    #       including slippage -- the engine's number, not the signal price,
    #       which is the whole reason this cannot be precomputed in `entries`.
    #
    #       Returns `(new_stop, new_target)`, or None to leave both alone.
    #       """
    #
    # The engine owns the mechanism (when it fires, what it refuses); the
    # strategy owns the arithmetic. Same split as `limit_px` and `be_trigger`.
    on_bar_close = None

    def entries(self, bars, tape, p):
        raise NotImplementedError

    def risk_ticks(self, p) -> float:
        """Widest this setup may place its stop from the entry, ticks.

        The selfcheck bounds every stop-out against it, so a strategy whose stop
        is structural rather than a fixed distance has to say how wide that can
        get -- otherwise the check either crashes or silently stops checking.
        """
        return p.get("stop_ticks", 200)


class MACross(Strategy):
    name, label = "ma_cross", "Moving-average cross"
    params = {
        "fast": Param(20, 3, 100, "fast MA, bars"),
        "slow": Param(60, 10, 400, "slow MA, bars"),
        "stop_ticks": Param(40, 4, 200, "stop distance, ticks"),
        "rr": Param(2.0, 0.5, 6.0, "target as a multiple of the stop"),
    }

    def entries(self, bars, tape, p):
        c = bars["c"].astype(np.float64)
        f, s = int(p["fast"]), int(p["slow"])
        if len(c) < s + 2:
            return _empty()
        fa = _sma(c, f)
        sl = _sma(c, s)
        up = fa > sl
        cross = np.zeros(len(c), bool)
        cross[1:] = up[1:] != up[:-1]
        idx = np.flatnonzero(cross)
        idx = idx[idx >= s]
        if not len(idx):
            return _empty()
        direc = np.where(up[idx], 1, -1).astype(np.int8)
        # enter on the first tick of the NEXT bar: acting on the signal bar's
        # own close would be lookahead. And that next bar has to be in the SAME
        # session -- a cross detected at 16:00 must not open a position at 09:30
        # the following morning on a stale signal, across an unseen overnight gap.
        day = tp.day_index(bars["t"])
        nxt = idx + 1
        ok = (nxt < len(bars["start"])) & (day[np.minimum(nxt, len(day) - 1)] == day[idx])
        idx, direc, nxt = idx[ok], direc[ok], nxt[ok]
        entry_tick = bars["start"][nxt]
        px = bars["o"][nxt].astype(np.float64)
        stop = px - direc * p["stop_ticks"] * self.tick
        target = px + direc * p["stop_ticks"] * p["rr"] * self.tick
        return entry_tick, direc, stop, target


class ORB(Strategy):
    name, label = "orb", "Opening-range breakout"
    params = {
        "range_min": Param(15, 5, 90, "opening range, minutes"),
        "stop_ticks": Param(40, 4, 200, "stop distance, ticks"),
        "rr": Param(2.0, 0.5, 6.0, "target as a multiple of the stop"),
        "one_per_day": Param(1, 0, 1, "at most one trade per day"),
    }

    def entries(self, bars, tape, p):
        """NOT ONE DECISION HERE IS TAKEN FROM A BAR, and that is the whole point.

        The bars are used for exactly one thing -- finding where each session
        starts and ends in the tape -- because everything else this setup needs
        is a property of the tape and the clock. Reading any of it off the bar
        grid was two separate bugs, both silent, both found by the timeframe
        invariant in `selfcheck` failing:

        1. LOOKAHEAD IN THE DIRECTION. The break used to be detected as
           `bars.h[i] > hi` -> long, `bars.l[i] < lo` -> short, with `up`
           winning when a bar did both. A bar's high and low are only known at
           its close, so on any bar that traded through BOTH sides the direction
           was chosen with end-of-bar information about a trade that started
           earlier -- and always chosen long. On 2025-12-16 the tape crossed
           DOWN at 09:46:01; on 15-minute bars this booked a LONG at 09:50:49
           for +$370 where the 30-second run took the real short for -$230.
           Coarser bars produce more such bars (0 at 30s and 60s, 1 at 5m, 5 at
           15m) and the P&L rose with them: -4,700 / -4,700 / -4,100 / -2,900.
           This is the same trap the entry PRICE was fixed for long ago; the
           direction was left behind. `RangeBreak` already resolves it from the
           ticks, first crossing wins, and this now does it the same way.

        2. THE OPENING RANGE SNAPPED TO THE BAR GRID. `sod < range_end` on the
           bar's START time makes the window whatever bars happen to begin
           inside it, so on 15-minute bars a `range_min` of 20 measured 09:30 to
           10:00 rather than 09:30 to 09:50. It agreed with the finer runs only
           when `range_min` was a multiple of the bar size, and `range_min` is
           swept from 5 to 90 -- so most of a sweep at 15m was measuring a range
           it was not asked for. Cut on the tape's own clock instead.
        """
        t = bars["t"]
        if not len(t):
            return _empty()
        px, ts = tape["px"], tape["ts"]
        day = tp.day_index(t)
        range_end = 9 * 3600 + 30 * 60 + int(round(p["range_min"] * 60))
        stop = p["stop_ticks"] * self.tick
        et, dr, st, tg = [], [], [], []
        for d in np.unique(day):
            # The session's tick span, off the bars -- the one thing they are
            # authoritative about, since bucketing is by (day, slot) so the
            # first bar of a day starts on that day's first tick.
            m = np.flatnonzero(day == d)
            d0, d1 = int(bars["start"][m[0]]), int(bars["end"][m[-1]])
            # Where the window ends, as a timestamp rather than as a bar. Exact
            # and O(log n): `day_index` and `sec_of_day` are floor-divide and
            # modulo of the same quantity, so the second the window closes on
            # day `d` is a number, and the tape is sorted.
            cut = (tp.NET_EPOCH_S + int(d) * 86400 + range_end) * tp.TPS
            r1 = d0 + int(np.searchsorted(ts[d0:d1], cut, "left"))
            if r1 <= d0 or r1 >= d1:
                continue          # no ticks in the window, or none after it
            hi, lo = float(px[d0:r1].max()), float(px[d0:r1].min())

            # WHERE EACH TICK STANDS RELATIVE TO THE RANGE, and the whole setup
            # falls out of it. A breakout is a tick outside the range whose
            # predecessor was inside -- so the marks are one shifted comparison,
            # the direction is the side it left by, and both are read off the
            # tape without a bar or a loop.
            #
            # RE-ARMING IS A PROPERTY OF THE TAPE TOO. The old loop offered one
            # entry per BAR still outside the range, which on 30-second bars is
            # thirty candidates for the move that gives one on 15 minutes: the
            # `one_per_day=0` mode was never timeframe-independent either. It
            # re-arms when price has been back INSIDE and left again, which is
            # what the setup means and what the shift below says.
            sub = px[r1:d1]
            state = np.zeros(len(sub), np.int8)
            state[sub > hi] = 1
            state[sub < lo] = -1
            out = state != 0
            mark = out.copy()
            mark[1:] &= ~out[:-1]      # [0] stands: already outside at the open
            idx = np.flatnonzero(mark)
            if not len(idx):
                continue
            if p["one_per_day"]:
                idx = idx[:1]
            for j in idx:
                direc = int(state[j])
                level = hi if direc > 0 else lo
                et.append(r1 + int(j)); dr.append(direc)
                st.append(level - direc * stop)
                tg.append(level + direc * stop * p["rr"])
        if not et:
            return _empty()
        return (np.array(et, np.int64), np.array(dr, np.int8),
                np.array(st), np.array(tg))


class RangeBreak(Strategy):
    """Break out of a consolidation: a tight range, then the first tick through it.

    The range is the last `lookback_bars` CLOSED bars, and it only counts as an
    accumulation if its width sits between `min_range_ticks` and
    `max_range_ticks` -- a floor as well as a ceiling, because a two-tick range
    in dead tape is not a coiled market, it is an empty one, and its stop is
    thinner than the slippage it pays to get in.

    An armed range is good for the NEXT bar only. That is not a restriction:
    if price stays inside, the window slides one bar and re-arms itself with the
    updated levels, so there is nothing for an expiry parameter to do.

    THE LOOKAHEAD TRAP IS ORB'S, and the same fix. The range is known at bar i's
    close, but the trade happens the instant price crosses the level, mid-bar.
    Entering at the next bar's open would buy at a price chosen with knowledge of
    where that bar ended up. So the entry is the first tick in the tape that
    actually trades through the level.

    STOP, TARGET AND BREAKEVEN ARE ALL IN ATR, so the trade is priced in what
    the market is currently doing rather than in a tick count that was right on
    some other week. ATR is read at the SIGNAL bar, which has closed; the entry
    happens in the next one.

    `max_stop_ticks` is not a preference. An ATR stop has no upper bound of its
    own, and on NQ 1m the ATR(14) runs 45 ticks at its 10th percentile and 398
    at its worst -- a volatility spike would otherwise silently size a $2,000
    stop into a $50K evaluation. A trade whose stop would exceed it is skipped,
    not shrunk: shrinking it would keep the trade and quietly change the setup.
    """
    name, label = "range_break", "Consolidation breakout"
    uses_ticks = True
    params = {
        # The width defaults come from the WIDTH DISTRIBUTION of the tape, not
        # from a backtest: over 27 days of NQ 1m, a 10-bar window spans 109
        # ticks at its 10th percentile, 146 at its 25th and 218 at its median.
        # So "consolidation" is set at roughly the quietest quartile, and the
        # floor sits below the 10th -- narrower than that on NQ is dead tape,
        # not a coil. Picking these by which pair made money would be fitting
        # the defaults to 27 days; that is what the sweep is for, on data you
        # then hold back.
        "lookback_bars": Param(10, 3, 60, "bars that form the range"),
        "min_range_ticks": Param(30, 1, 200, "narrowest range worth trading, ticks"),
        "max_range_ticks": Param(140, 4, 400, "widest range still a consolidation, ticks"),
        "atr_period": Param(14, 2, 100, "bars in the ATR"),
        "atr_stop": Param(1.0, 0.1, 5.0, "stop distance, in ATRs"),
        "atr_target": Param(2.0, 0.2, 10.0, "target distance, in ATRs"),
        "max_stop_ticks": Param(160, 8, 800, "skip the trade if the ATR stop is wider"),
        # Percent of the run from the entry to the TARGET, not of the risk: at
        # the defaults (stop 1 ATR, target 2) half the run is 1 ATR, which is
        # exactly 1R. Zero turns it off.
        "be_trigger_pct": Param(50, 0, 100, "move the stop to breakeven after "
                                            "this % of the way to the target"),
        # Minutes after midnight, the same unit the session parameters already
        # use elsewhere. HHMM reads nicer and is a trap: a step of 465 turns 930
        # into 1395, and 13:95 is not a time.
        "session_start": Param(570, 0, 1439, "no entries before this minute "
                                             "(570 = 09:30)", fixed=True),
        "last_entry": Param(900, 1, 1440, "no entries after this minute "
                                          "(900 = 15:00)", fixed=True),
        "one_per_day": Param(0, 0, 1, "at most one trade per day"),
    }

    def risk_ticks(self, p) -> float:
        return p["max_stop_ticks"]          # the trade is skipped past this

    def entries(self, bars, tape, p):
        h, l = bars["h"], bars["l"]
        n = len(h)
        N = int(p["lookback_bars"])
        if n < N + 2:
            return _empty()
        day = tp.day_index(bars["t"])
        px, ts = tape["px"], tape["ts"]
        t0, t1 = int(p["session_start"]) * 60, int(p["last_entry"]) * 60
        lo_w = p["min_range_ticks"] * self.tick
        hi_w = p["max_range_ticks"] * self.tick
        atr = _atr(bars, int(p["atr_period"]), day)
        max_stop = p["max_stop_ticks"] * self.tick
        be_pct = p["be_trigger_pct"] / 100.0

        top = _roll(h, N, np.max)
        bot = _roll(l, N, np.min)
        # A window that straddles the overnight break is not a range: it spans a
        # gap nobody traded through, which is exactly the thing this strategy is
        # supposed to find INSIDE a session.
        same = np.zeros(n, bool)
        same[N - 1:] = day[N - 1:] == day[:n - N + 1]
        armed = same & (top - bot >= lo_w) & (top - bot <= hi_w)

        et, dr, st, tg, be = [], [], [], [], []
        used_days = set()
        i = N - 1
        while i < n - 1:
            j = i + 1                       # the bar the breakout may happen in
            if not armed[i] or not np.isfinite(atr[i]) or day[j] != day[i]:
                i += 1
                continue
            a, b = int(bars["start"][j]), int(bars["end"][j])
            seg = px[a:b]
            up = np.flatnonzero(seg > top[i])
            dn = np.flatnonzero(seg < bot[i])
            # Both sides can print inside one bar; the first one is the trade.
            k_up = int(up[0]) if len(up) else len(seg)
            k_dn = int(dn[0]) if len(dn) else len(seg)
            if k_up == k_dn == len(seg):
                i += 1
                continue
            direc = 1 if k_up <= k_dn else -1
            e = a + min(k_up, k_dn)
            # The time window is tested on the ENTRY TICK, not on the bar: the
            # entry is intrabar, and a 14:59 bar can break at 15:00:20.
            sod = int(tp.sec_of_day(ts[e:e + 1])[0])
            d = day[j]
            if not (t0 <= sod < t1) or (p["one_per_day"] and d in used_days):
                i += 1
                continue
            risk = p["atr_stop"] * float(atr[i])
            if risk > max_stop:             # a spike-wide stop is not this setup
                i += 1
                continue
            ref = float(px[e])
            reward = p["atr_target"] * float(atr[i])
            et.append(e); dr.append(direc)
            st.append(ref - direc * risk)
            tg.append(ref + direc * reward)
            be.append(ref + direc * be_pct * reward if be_pct > 0 else ref)
            used_days.add(d)
            # Resume AFTER the breakout bar, so one consolidation fires once: the
            # sliding window would otherwise re-detect the same range from every
            # remaining bar of it and queue a stack of stale entries behind the
            # first, each one opening as the previous position closed.
            i = j + 1
        if not et:
            return _empty()
        # Sixth array: the breakeven trigger. Fifth is the limit price, which
        # this setup does not use -- it crosses the spread on a breakout -- so
        # `None` there says "market order" and keeps the positions meaningful.
        return (np.array(et, np.int64), np.array(dr, np.int8),
                np.array(st), np.array(tg), None, np.array(be))


class SweepFollow(Strategy):
    """Trade with large aggressive sweeps on the tape.

    The order-flow class NinjaTrader cannot backtest correctly at all: it needs
    Tick Replay for the aggressor side AND intrabar fill resolution for the
    stop, and those two are mutually exclusive there. Here both come from the
    same tick stream.
    """
    name, label = "sweep_follow", "Aggressive-sweep follow"
    uses_ticks = True
    params = {
        "min_volume": Param(150, 20, 1000, "contracts in a sweep to signal"),
        "cluster_ms": Param(150, 20, 1000, "max gap folded into one sweep"),
        "cooldown_min": Param(5, 0, 60, "rest after a trade closes, minutes"),
        "stop_ticks": Param(40, 4, 200, "stop distance, ticks"),
        "rr": Param(2.0, 0.5, 6.0, "target as a multiple of the stop"),
    }

    def entries(self, bars, tape, p):
        ts, px, vol, side = tape["ts"], tape["px"], tape["vol"], tape["side"]
        good = side != 0
        ts, px, vol, side = ts[good], px[good], vol[good], side[good]
        if not len(ts):
            return _empty()
        gap = int(p["cluster_ms"]) * (tp.TPS // 1000)
        newcl = np.empty(len(ts), bool)
        newcl[0] = True
        newcl[1:] = (side[1:] != side[:-1]) | (np.diff(ts) > gap)
        starts = np.flatnonzero(newcl)
        ends = np.append(starts[1:], len(ts))
        csum = np.concatenate(([0], np.cumsum(vol.astype(np.int64))))
        clvol = csum[ends] - csum[starts]
        hit = clvol >= p["min_volume"]
        last = ends[hit] - 1                      # the sweep's final print
        if not len(last):
            return _empty()
        direc = side[last].astype(np.int8)
        fill = px[last].astype(np.float64)
        stop = fill - direc * p["stop_ticks"] * self.tick
        target = fill + direc * p["stop_ticks"] * p["rr"] * self.tick
        # map back to indices in the FULL tape (the caller resolves there)
        full_idx = np.flatnonzero(good)[last]
        return full_idx, direc, stop, target


class FVG(Strategy):
    """Fair-value gap: trade the retrace back into a three-bar imbalance.

    A bullish gap exists when bar i's low sits ABOVE bar i-2's high -- price
    left a band nobody traded through. The trade is the pullback into that band.

    THE LOOKAHEAD TRAP IS THE SAME ONE ORB FELL INTO, and it bites harder here:
    the gap is only known once bar i has closed, and the entry is a LIMIT level
    that price touches mid-bar. Entering at a bar's open because that bar's low
    reached the level would fill at a price the market never offered on the way
    in. So the entry tick is found by scanning the tape for the first print that
    actually trades at or through the level.
    """
    name, label = "fvg", "Fair-value gap retrace"
    uses_ticks = True
    params = {
        "min_ticks": Param(8, 1, 200, "smallest gap worth trading, ticks"),
        "expiry_bars": Param(12, 1, 200, "bars the gap stays valid"),
        "stop_ticks": Param(40, 4, 200, "stop distance, ticks"),
        "rr": Param(2.0, 0.5, 6.0, "target as a multiple of the stop"),
        "one_per_day": Param(0, 0, 1, "at most one trade per day"),
    }

    def entries(self, bars, tape, p):
        h, l = bars["h"], bars["l"]
        n = len(h)
        if n < 4:
            return _empty()
        gap = p["min_ticks"] * self.tick
        px, ts = tape["px"], tape["ts"]
        exp = int(p["expiry_bars"])
        day = tp.day_index(bars["t"])
        # last bar of each bar's own session, so a retrace window cannot wait for
        # the level overnight and get filled by tomorrow's opening gap
        last_bar = np.searchsorted(day, day, "right") - 1
        et, dr, st, tg, lim = [], [], [], [], []
        used_days = set()

        # i indexes the third bar of the pattern, so everything below is known at
        # its close. A gap needs the two bars NOT to overlap at all:
        #   bullish   low[i]  >  high[i-2]
        #   bearish   high[i] <  low[i-2]
        # The first version tested |low[i] - high[i-2]| and called the negative
        # side a bearish gap, which is simply "bar i's low is below bar i-2's
        # high" -- true of almost every ordinary overlapping bar. It generated 43
        # trades a day and +$85K over 23 days, which is what a definition error
        # looks like from the outside: not a crash, a fantastic result.
        bull_gap = l[2:] - h[:-2]
        bear_gap = l[:-2] - h[2:]
        cand = np.flatnonzero((bull_gap >= gap) | (bear_gap >= gap))
        for k in cand:
            i = k + 2
            if i + 1 >= n:
                continue
            d = day[i]
            if p["one_per_day"] and d in used_days:
                continue
            bull = bull_gap[k] >= gap
            level = l[i] if bull else h[i]         # near edge of the gap
            a = int(bars["start"][i + 1])
            b = int(bars["end"][min(i + exp, int(last_bar[i]), n - 1)])
            seg = px[a:b]
            if not len(seg):
                continue
            hit = np.flatnonzero(seg <= level) if bull else np.flatnonzero(seg >= level)
            if not len(hit):
                continue
            j = a + int(hit[0])
            direc = 1 if bull else -1
            et.append(j); dr.append(direc)
            st.append(level - direc * p["stop_ticks"] * self.tick)
            tg.append(level + direc * p["stop_ticks"] * p["rr"] * self.tick)
            lim.append(level)
            used_days.add(d)
        if not et:
            return _empty()
        order = np.argsort(np.asarray(et))
        return (np.asarray(et, np.int64)[order], np.asarray(dr, np.int8)[order],
                np.asarray(st)[order], np.asarray(tg)[order],
                # the entry IS the level: a limit resting in the gap
                np.asarray(lim)[order])


class VWAPRevert(Strategy):
    """Fade a stretch away from the session VWAP.

    VWAP is computed from the ticks of the CURRENT session only -- carrying it
    across the overnight break would anchor the morning to yesterday's business
    and quietly turn a mean-reversion signal into a gap-continuation one.

    The stretch is measured in ticks rather than in standard deviations: a
    rolling sigma of the distance is itself a function of the distance, which
    makes the threshold move with the thing it is supposed to be measuring.
    """
    name, label = "vwap_revert", "VWAP reversion"
    uses_ticks = True
    params = {
        "stretch_ticks": Param(60, 4, 600, "distance from VWAP to fade, ticks"),
        "min_bar": Param(6, 0, 78, "skip this many bars after the open"),
        "cooldown_min": Param(15, 0, 240, "rest after a trade closes, minutes"),
        "stop_ticks": Param(40, 4, 200, "stop distance, ticks"),
        "rr": Param(1.0, 0.3, 6.0, "target as a multiple of the stop"),
    }

    def entries(self, bars, tape, p):
        t = bars["t"]
        if len(t) < 3:
            return _empty()
        px, vol = tape["px"].astype(np.float64), tape["vol"].astype(np.float64)
        starts, ends = bars["start"], bars["end"]
        pv = np.add.reduceat(px * vol, starts)
        vv = np.add.reduceat(vol, starts)
        day = tp.day_index(t)
        new_day = np.empty(len(t), bool)
        new_day[0] = True
        new_day[1:] = day[1:] != day[:-1]
        # per-session cumulative sums, restarted at each new day
        cpv = np.zeros(len(t))
        cvv = np.zeros(len(t))
        acc_pv = acc_vv = 0.0
        bar_of_day = np.zeros(len(t), np.int32)
        cnt = 0
        for i in range(len(t)):
            if new_day[i]:
                acc_pv = acc_vv = 0.0
                cnt = 0
            acc_pv += pv[i]
            acc_vv += vv[i]
            cpv[i], cvv[i] = acc_pv, acc_vv
            bar_of_day[i] = cnt
            cnt += 1
        vwap = cpv / np.maximum(cvv, 1.0)

        stretch = p["stretch_ticks"] * self.tick
        far = bars["c"] - vwap
        sig = np.flatnonzero((np.abs(far) >= stretch)
                             & (bar_of_day >= int(p["min_bar"])))
        # act on the NEXT bar's first tick: the signal uses this bar's close. Same
        # session only -- a stretch measured at the close is not a reason to buy
        # tomorrow's open.
        nxt = sig + 1
        ok = (nxt < len(starts)) & (day[np.minimum(nxt, len(day) - 1)] == day[sig])
        sig, nxt = sig[ok], nxt[ok]
        if not len(sig):
            return _empty()
        direc = np.where(far[sig] > 0, -1, 1).astype(np.int8)   # fade the stretch
        entry_tick = starts[nxt]
        fill = px[entry_tick]
        stop = fill - direc * p["stop_ticks"] * self.tick
        target = fill + direc * p["stop_ticks"] * p["rr"] * self.tick
        return entry_tick.astype(np.int64), direc, stop, target


class LatigoBreak(Strategy):
    """LatigoBreak: opening-candle breakout with a whipsaw veto, per session window.

    A 1:1 port of `LatigoBreakStrategy.cs` (v3 core -- the v4 big-print flow gate
    is deliberately NOT here, see below). At each enabled window it freezes the
    first `candle_seconds` of tape as an opening range, watches for the first
    print at least one tick beyond it, and refuses the break unless it SURVIVES:
    `hold_seconds` outside with a cumulative excursion of at least
    `extension_r30` x the opening range. A re-entry of one tick back inside
    before that is a whipsaw -- the break is vetoed, the window re-arms, and a
    print already through the OPPOSITE level opens the other side at once.

    THE THREE WINDOWS ARE FIXED OFFSETS FROM THE 18:00 ET GLOBEX REOPEN, exactly
    as in NT8 where they are offsets from `ActualSessionBegin`: +0 (18:00),
    +7200 (20:00), +55800 (09:30 the next morning). Wall-clock offsets are exact
    because every DST change falls inside the closed weekend. Two of the three
    live outside RTH, hence `full_session`.

    DELTAS FROM THE NT8 STRATEGY, all of them forced by the architecture and none
    of them silent:

    1. Brackets are priced off the SIGNAL print, not off the actual fill. NT8
       prices them in `OnExecutionUpdate`; here the fill is the engine's business
       and it adds slippage afterwards, which makes the effective stop slightly
       tighter than NT8's. That is the same convention every other strategy here
       uses, and it errs pessimistic.
    2. (was a delta, now matched) The ATR is Wilder's, extended with the bar in
       formation up to the entry tick -- what `Calculate.OnEachTick` hands NT8 at
       that instant. See `_emit`. It is not lookahead: nothing after the entry
       tick is read.
    3. NT8 skips a whole window it was not already flat at, and re-arms only when
       a trade CLOSES. Entry generation here is path-independent -- it cannot know
       when a position closes -- so the window emits its candidates and the
       engine's one-position-at-a-time rule drops the ones that land while a
       trade is open. With the default `max_trades_per_window=1` the two are the
       same thing.
    4. `_SANITY_STOP_TICKS` is a data-integrity guard, NOT a parameter, and it is
       deliberately not exposed: a tunable that silently drops trades is a second
       strategy wearing the first one's name. It sat at 200 ticks as a dial once
       and threw away 188 of 340 signals over 47 days -- the median ATR stop here
       is 215 ticks -- which made every comparison against NinjaTrader a
       comparison of two different trade sets. The constant sits above the
       measured maximum (799 ticks) and far below what a fill resolved across a
       hole in the tape produces, so on real data it never fires.
    5. The v4 flow gate (big-print support) is out of scope by request. It needs
       aggressor-classified clusters and its own corpus, and the offline scan has
       not cleared it -- porting it here would put an unvalidated filter in the
       optimizer's search space.
    """
    name, label = "latigo_break", "LatigoBreak (opening-candle break, whipsaw veto)"
    uses_ticks = True
    full_session = True                 # 18:00 and 20:00 ET are outside RTH
    session_offset_s = 18 * 3600        # the daily governor resets at the reopen

    # See delta 4. Above the measured maximum, below tape-hole nonsense.
    _SANITY_STOP_TICKS = 1200

    # Seconds from the 18:00 ET session begin, in TRADING-DAY order: the third
    # window lands at 09:30 of the following calendar morning.
    _OFFSETS = (0, 7200, 55800, 57600, 61200, 78600)
    _FLAGS = ("trade_globex_reopen", "trade_evening", "trade_us_open", "trade_ten_am",
              "trade_eleven_am", "trade_three_fifty")
    _SESSION_BEGIN = 18 * 3600

    # PARAMETER NAMES ARE THE NT8 PROPERTY NAMES, in snake_case, AND THE LIST IS
    # CLOSED: every dial here exists in LatigoBreakStrategy.cs and every dial
    # there exists here. That is not tidiness, it is the only way a PropSim run
    # and a Market Replay run are the same experiment -- an extra parameter on
    # this side silently makes them two. The three NT8 properties with no
    # counterpart are the ones with nothing to simulate: "Account-wide (all
    # markets)" governs OTHER instances on other instruments, "Show drawings" is
    # chart furniture, and the "07. Flow gate" group is the v4 filter left out of
    # scope by delta 5.
    params = {
        # Windows are DECISIONS, not dials -- flags, so the sweep leaves them be.
        "trade_globex_reopen": Param(1, 0, 1, "hunt the 18:00 ET Globex reopen"),
        "trade_evening": Param(0, 0, 1, "hunt the 20:00 ET window"),
        "trade_us_open": Param(0, 0, 1, "hunt the 09:30 ET US open"),
        "trade_ten_am": Param(0, 0, 1, "hunt the 10:00 ET window"),
        "trade_eleven_am": Param(0, 0, 1, "hunt the 11:00 ET window"),
        "trade_three_fifty": Param(0, 0, 1, "hunt the 15:50 ET window"),
        # MANDATORY wall (Javier 2026-09-12): everything flat at 16:15 ET. Fixed:
        # a decision, not a dial. `backtest` hands it to `resolve` as flatten_hhmm
        # with this strategy's session offset, so the 18:00 trades are cut the
        # NEXT afternoon and not treated as "entered past the cut".
        "flatten_hhmm": Param(1615, 1, 2359, "hard flatten, HHMM ET", fixed=True),
        "entry_window_minutes": Param(5, 1, 480, "hunt breaks/entries only this "
                                                  "long after a window opens",
                                      fixed=True),
        "use_whipsaw_filter": Param(1, 0, 1, "0 = naive chase at the break print"),
        "hold_seconds": Param(30, 0, 300, "seconds the break must survive outside"),
        "extension_r30": Param(0.25, 0, 3, "excursion beyond the level required to "
                                           "confirm, as a fraction of the range"),
        "candle_seconds": Param(30, 5, 300, "opening candle, seconds"),
        "min_r30_ticks": Param(4, 0, 400, "skip the window if the opening range is "
                                          "narrower, ticks"),
        "contracts": Param(1, 1, 100, "position size, contracts", fixed=True),
        "atr_period": Param(14, 2, 100, "bars in the ATR"),
        "atr_stop_mult": Param(2.0, 0.25, 10, "stop distance, in ATRs"),
        "atr_target_mult": Param(2.0, 0.25, 10, "target distance, in ATRs"),
        "max_trades_per_window": Param(1, 1, 10, "re-arm this many times per window"),
        "use_breakeven": Param(0, 0, 1, "move the stop to the entry once the run is "
                                        "covered"),
        # Kept out of the DEFAULT grid because it is inert while `use_breakeven`
        # is off: sweeping it there would multiply every combination by four and
        # charge the ledger for cells that cannot differ. Pass a range for it
        # explicitly once breakeven is on.
        "breakeven_percent": Param(50, 1, 99, "percent of the entry->target run that "
                                              "arms breakeven", fixed=True),
        "breakeven_offset_ticks": Param(0, 0, 100, "ticks past the entry the "
                                                   "breakeven stop sits", fixed=True),
        # Zero = off, as in NT8. Both are DOLLAR thresholds and therefore depend
        # on `contracts`: one four-lot LatigoBreak trade is worth $3-4k here, so
        # a $3,000 target is in practice "one trade a day" and a $2,000 loss
        # limit is narrower than the stop it is supposed to bound.
        # 0/0 because that is NT8's SetDefaults since 2026-09-12 (they were
        # 500/300 before): the defaults here track SetDefaults, never taste, so
        # anyone who does not touch the panel runs the strategy NinjaTrader runs.
        # Same date, same reason: 18:00 only, 5-minute hunt (MinR30 stays 4) -- the
        # settings pre-registered in LatigoBreak/docs/research/tape-report-2026-09-12.md.
        "daily_profit_target": Param(0, 0, 100_000, "flatten and stop for the day "
                                                      "at this profit, USD; 0 = off",
                                     fixed=True),
        "daily_loss_limit": Param(0, 0, 100_000, "flatten and stop for the day at "
                                                   "this loss, USD; 0 = off",
                                  fixed=True),
    }

    def risk_ticks(self, p) -> float:
        # Not a parameter any more: the widest stop the guard below will pass.
        return self._SANITY_STOP_TICKS

    def entries(self, bars, tape, p):
        ts, px = tape["ts"], tape["px"]
        if len(ts) < 2 or len(bars["t"]) < 3:
            return _empty()
        enabled = [bool(p[f]) for f in self._FLAGS]
        if not any(enabled):
            return _empty()

        day = tp.day_index(bars["t"])
        atr = _atr_wilder(bars, int(p["atr_period"]), day)
        bstart = bars["start"]
        half = self.tick * 0.5
        filt = bool(p["use_whipsaw_filter"])
        hold_ticks = int(p["hold_seconds"] * tp.TPS)
        max_stop = self._SANITY_STOP_TICKS * self.tick
        max_trades = int(p["max_trades_per_window"])
        be_frac = p["breakeven_percent"] / 100.0 if p["use_breakeven"] else 0.0
        candle_s = float(p["candle_seconds"])
        # Floored so the candle can never starve the hunt, and capped below at
        # the next enabled window's open so one window cannot swallow the next.
        want = max(p["entry_window_minutes"] * 60.0, candle_s + 60.0)

        et, dr, st, tg, be = [], [], [], [], []
        for d in np.unique(day):
            base = (int(d) * 86400 + tp.NET_EPOCH_S + self._SESSION_BEGIN)
            for wi in range(len(self._OFFSETS)):
                if not enabled[wi]:
                    continue
                deadline = want
                for j in range(wi + 1, len(self._OFFSETS)):
                    if enabled[j]:
                        deadline = min(deadline, self._OFFSETS[j] - self._OFFSETS[wi])
                        break
                w0 = (base + self._OFFSETS[wi]) * tp.TPS
                a = int(np.searchsorted(ts, w0))
                cend = int(np.searchsorted(ts, w0 + int(candle_s * tp.TPS)))
                b = int(np.searchsorted(ts, w0 + int(deadline * tp.TPS), "right"))
                if cend <= a or b <= cend:
                    continue                    # empty candle, or no hunt left
                h = float(px[a:cend].max())
                l = float(px[a:cend].min())
                r30 = int(round((h - l) / self.tick))
                if r30 < p["min_r30_ticks"]:
                    continue                    # degenerate candle, window skipped
                # ceil, as in NT8: a fractional tick of extension is a whole tick
                need_ext = int(np.ceil(p["extension_r30"] * r30))

                seg = px[cend:b].astype(np.float64)
                tseg = ts[cend:b]
                up = seg >= h + half
                dn = seg <= l - half
                inside = ~up & ~dn

                k, armed_inside, taken = 0, True, 0
                while k < len(seg) and taken < max_trades:
                    # A break needs an inside->outside transition. After a
                    # re-arm the state machine is not inside yet, so find that
                    # first -- otherwise the tick after an entry would re-break
                    # the level it is already through.
                    if not armed_inside:
                        ins = np.flatnonzero(inside[k:])
                        if not len(ins):
                            break
                        k += int(ins[0])
                        armed_inside = True
                    out = np.flatnonzero(up[k:] | dn[k:])
                    if not len(out):
                        break
                    i = k + int(out[0])
                    side = 1 if up[i] else -1

                    while True:                 # one break episode
                        level = h if side > 0 else l
                        # Whipsaw: the first print back inside by a full tick.
                        rei = (np.flatnonzero(seg[i + 1:] <= h - half) if side > 0
                               else np.flatnonzero(seg[i + 1:] >= l + half))
                        j_w = i + 1 + int(rei[0]) if len(rei) else len(seg)
                        if not filt:
                            m = i                       # naive chase at the break
                        else:
                            # Both conditions are monotone once true, so the
                            # confirmation is simply the later of the two: the
                            # tick that completes the hold, and the tick whose
                            # excursion first reaches the required extension.
                            i_t = int(np.searchsorted(tseg, tseg[i] + hold_ticks))
                            if need_ext <= 0:
                                i_e = i
                            else:
                                thr = level + side * (need_ext - 0.5) * self.tick
                                hit = (np.flatnonzero(seg[i:] >= thr) if side > 0
                                       else np.flatnonzero(seg[i:] <= thr))
                                i_e = i + int(hit[0]) if len(hit) else len(seg)
                            m = max(i_t, i_e)
                        # A tie goes to the whipsaw: NT8 tests the re-entry first
                        # on the tick, and only then the confirmation.
                        if m < j_w and m < len(seg):
                            e = cend + m
                            if self._emit(e, side, seg[m], atr, bars, px, p,
                                          max_stop, be_frac, et, dr, st, tg, be):
                                taken += 1
                            k, armed_inside = m + 1, False
                            break
                        if j_w >= len(seg):
                            k = len(seg)
                            break               # window ran out mid-episode
                        # Gap-through: the same print that vetoed this break is
                        # already past the opposite level, which opens it now.
                        if dn[j_w] if side > 0 else up[j_w]:
                            side, i = -side, j_w
                            continue
                        k, armed_inside = j_w + 1, True
                        break
        if not et:
            return _empty()
        return (np.array(et, np.int64), np.array(dr, np.int8),
                np.array(st), np.array(tg), None, np.array(be))

    def _emit(self, e, side, ref, atr, bars, px, p, max_stop, be_frac,
              et, dr, st, tg, be) -> bool:
        """Price one entry off the ATR NT8 HELD AT THAT TICK. False = skipped.

        NinjaTrader runs `Calculate.OnEachTick`, so `ComputeAtr()` reads
        `TrueRange(0)` of the bar STILL FORMING and folds it into Wilder's
        smoothing. Reading the previous closed bar instead was the single
        largest remaining difference against Market Replay: on the 2026-07-27
        18:01 trade NT8 priced its target off an ATR of 6.90 points where this
        read 6.35, which put the target 2.00 points nearer and cost $160 on four
        contracts -- and, because the same ATR sets the stop, quietly changed
        which trades stopped out at all.

        THE FORMING BAR IS BUILT ONLY FROM TICKS UP TO AND INCLUDING `e`, which
        is the whole point: it is what NT8 could see at that instant, not what
        the bar turned out to be. Taking the finished bar's high and low would
        be lookahead wearing the same numbers.
        """
        bstart = bars["start"]
        bi = int(np.searchsorted(bstart, e, "right")) - 1
        if bi < 1:
            return False
        prev = atr[bi - 1]              # Wilder's value at the last CLOSED bar
        if not np.isfinite(prev) or prev <= 0:
            return False               # ATR not formed; NT8's chart fallback has
        seg = px[int(bstart[bi]):e + 1]                  # no meaning on a full tape
        if not len(seg):
            return False
        h, l = float(seg.max()), float(seg.min())
        pc = float(bars["c"][bi - 1])   # previous close, as NinjaTrader's TrueRange
        tr = max(h - l, abs(h - pc), abs(l - pc))
        a = prev + (tr - prev) / int(p["atr_period"])
        if not np.isfinite(a) or a <= self.tick:
            return False
        risk = p["atr_stop_mult"] * float(a)
        if risk > max_stop:
            return False               # a spike-wide stop is not this setup
        reward = p["atr_target_mult"] * float(a)
        ref = float(ref)
        et.append(e)
        dr.append(side)
        st.append(_round_tick(ref - side * risk, self.tick))
        tg.append(_round_tick(ref + side * reward, self.tick))
        be.append(ref + side * be_frac * reward if be_frac > 0 else ref)
        return True


def _round_tick(px: float, tick: float) -> float:
    return round(px / tick) * tick


LIBRARY = {s.name: s for s in (MACross, ORB, RangeBreak, SweepFollow, FVG,
                               VWAPRevert, LatigoBreak)}


def _empty():
    return (np.array([], np.int64), np.array([], np.int8),
            np.array([]), np.array([]))


def _atr(bars, n, day):
    """Average true range over `n` closed bars, aligned on the last one.

    A simple mean rather than Wilder's smoothing: the difference is a lag
    constant, and this one can be read off the chart you are looking at.

    THE TRUE RANGE RESETS AT THE SESSION BOUNDARY. Reaching for "the previous
    close" across the overnight break measures the gap, not the bar, and the
    first bar of the morning would carry the whole of last night into the stop
    it sizes.
    """
    h, l, c = bars["h"], bars["l"], bars["c"]
    prev = np.concatenate(([c[0]], c[:-1]))
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev), np.abs(l - prev)))
    new_day = np.empty(len(c), bool)
    new_day[0] = True
    new_day[1:] = day[1:] != day[:-1]
    tr[new_day] = (h - l)[new_day]
    return _roll(tr, n, np.mean)


def _atr_wilder(bars, n, day):
    """Wilder's ATR over CLOSED bars, aligned on the last one.

    NinjaTrader's recursion exactly, seeding included: a plain mean of the true
    ranges seen so far until `n` bars exist, then
    `atr += (tr - atr) / n` (`LatigoBreakStrategy.cs:1009-1021`). The seed
    matters more than it looks -- Wilder's smoothing never forgets its first
    value, so seeding it differently is a permanent offset, not a warm-up.

    Wilder against the simple mean is worth about 1% here and it is not why the
    two systems disagreed; the forming bar, folded in by the caller, is. This
    exists so that the recursion the caller extends is the one NT8 extends.

    The session reset of `_atr` is deliberately NOT copied: NinjaTrader's
    `TrueRange` reaches across the break, and for this strategy the two never
    differ anyway -- `day` cuts at midnight, which is nine hours from the 09:30
    window and in the future for the 18:00 and 20:00 ones, so the boundary never
    lands inside the 15 bars any entry averages.
    """
    h, l, c = bars["h"], bars["l"], bars["c"]
    prev = np.concatenate(([c[0]], c[:-1]))
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev), np.abs(l - prev)))
    tr[0] = h[0] - l[0]                 # no previous close to reach for
    out = np.empty(len(tr))
    run = 0.0
    for i in range(len(tr)):
        if i < n:
            run = (run * i + tr[i]) / (i + 1)
        else:
            run += (tr[i] - run) / n
        out[i] = run
    return out


def _roll(x, n, fn):
    """`fn` over every window of `n`, aligned on the window's LAST bar."""
    out = np.full(len(x), np.nan)
    out[n - 1:] = fn(np.lib.stride_tricks.sliding_window_view(x, n), axis=1)
    return out


def _sma(x, n):
    c = np.concatenate(([0.0], np.cumsum(x)))
    out = np.full(len(x), np.nan)
    out[n - 1:] = (c[n:] - c[:-n]) / n
    return out


# --------------------------------------------------------------------------
# fill resolution
# --------------------------------------------------------------------------

@dataclass
class Costs:
    commission: float = 5.0        # per round trip, currency
    slippage_ticks: float = 2.0    # each way; swept, never assumed away
    tick_size: float = TICK_SIZE
    point_value: float = POINT_VALUE


@dataclass
class Trade:
    entry_time: object
    exit_time: object
    direction: int
    entry_price: float
    exit_price: float
    pnl: float
    mae: float
    mfe: float
    reason: str
    # Worst fall from the RUNNING peak inside this trade, currency, >= 0. This
    # is what an intraday trailing floor actually tests, and neither excursion
    # nor both together can stand in for it: a trade that ran +1500, fell to
    # -600, then ran +1800 has MAE -600 and MFE +1800 with the low arriving
    # FIRST, so any model built on the two extremes and their order says the
    # floor had not ratcheted yet and the account lived. It did not -- the peak
    # at +1500 had already moved the floor and the fall to -600 is 2100 deep.
    #
    # With this, the breach test inside a trade is exact for ANY path shape:
    #
    #     breach  <=>  max(hwm - balance - mae, intra_mdd) >= max_dd
    #
    # (the first term is the fall from a peak the ACCOUNT already held, the
    # second the fall from a peak set inside this trade). `None` means UNKNOWN
    # -- a source reporting two magnitudes and no path, i.e. the NinjaTrader
    # database and the add-on export -- and the simulator then substitutes
    # `mfe - mae`, its upper bound, rather than believing a number nobody
    # measured.
    intra_mdd: float | None = None

    # Exact source indices for research path audits. Datetime rounds 100 ns tape
    # timestamps to microseconds, so recovering an index from it is ambiguous.
    # Optional defaults preserve callers constructing trades from external fills.
    entry_tick_index: int | None = None
    exit_tick_index: int | None = None

    @property
    def date(self):
        return self.entry_time.date().isoformat()


MAX_GAP_S = 120.0           # a longer silence inside a session is missing data


def _reprice(on_bar_close, bars, nb, entry_b, d, fill, st, tg, params, print_px):
    """Ask a bar-close manager for its bracket. Returns the (stop, target) it gets.

    One copy, for the Python tick loop and for the compiled one: what the engine
    refuses a strategy cannot depend on which loop is running.
    """
    # THE MANAGER SEES CLOSED BARS AND NOTHING ELSE. It is handed a
    # VIEW ending at the bar that just closed, so "it cannot look
    # ahead" is a property of the object rather than a rule someone
    # has to keep remembering. It runs before this tick's high, low
    # and exit tests: NinjaTrader reprices at the close and its new
    # orders are resting before the next print, and a manager that
    # got to see the tick it acts on would be reading a price the
    # real one has not been shown yet.
    r = on_bar_close({key: v[:nb] for key, v in bars.items()},
                     entry_b, d, fill, st, tg, params)
    if r is None:
        return st, tg
    ns, nt = float(r[0]), float(r[1])
    # A STOP MAY ONLY EVER TIGHTEN. This is the engine's rule and
    # not the strategy's: a manager that loosens a stop is
    # printing an escape the market never offered, and the
    # cheapest place to make that impossible is here, once, for
    # every strategy that will ever use this hook.
    st = max(st, ns) if d > 0 else min(st, ns)
    # AND A TARGET MAY NOT LAND THROUGH THE MARKET. A limit moved
    # past the current print is marketable: it fills AT the
    # market, not at the level it was written on. Clamping to
    # the print is exactly what a real cancel-replace gets -- and it
    # makes the exit tests book that fill on this same
    # tick, which is the honest outcome rather than a free one.
    tg = max(nt, print_px) if d > 0 else min(nt, print_px)
    return st, tg


def resolve(tape, entry_idx, direc, stop, target, costs: Costs,
            cooldown_min=0.0, timeout_min=240.0, limit_px=None,
            max_gap_s=MAX_GAP_S, day=None, be_trigger=None, contracts=1,
            be_offset_ticks=0.0, day_target=0.0, day_loss=0.0,
            gov_day=None, flatten_hhmm=0, flatten_offset_s=0,
            on_bar_close=None, bars=None, params=None,
            target_trade_through=False, fast_static=False,
            timeout_at_or_after=False) -> list[Trade]:
    """Walk ticks from each entry to its exit. One position at a time.

    Bounded forward scans, deliberately: an unbounded per-trade scan to the end
    of the array measured 329s against 2.7s for a plain loop -- 120x SLOWER
    while looking vectorised.

    `target_trade_through=True` requires a print strictly beyond the target,
    while the fill remains at the target less exit slippage. Default False
    preserves existing callers. Use True for conservative limit-target research.
    `fast_static=True` vectorizes the bounded scan for static brackets only;
    management, breakeven and governors retain the scalar path. Fill priority,
    gap handling, excursions and output accounting are otherwise identical.
    It only matters where the compiled loop (kernel.py) is missing: that one is
    faster than both and takes every case.

    `timeout_at_or_after=True` books a timeout exit on the FIRST print at or
    after entry + timeout (a scheduled market order sent at the deadline, filled
    at the next observation), instead of the last print before it. Default
    False preserves existing callers. (BookModel, 2026-11-05.)

    `limit_px` models a RESTING LIMIT order instead of a market order: the fill
    is the limit price, not the price of the tick that reached it. A retrace
    entry is a limit by nature, and the difference is not cosmetic -- filling at
    the touched tick in a fast move puts the entry far past the level the stop
    was measured from, which is how a stop-out came to book a +$17,635 profit
    before this existed.

    `be_trigger` is a price per trade: the first tick to reach it moves the stop
    to the entry fill, once, and an exit there is reported as `be` rather than
    `stop`. The engine holds the mechanism and the strategy chooses the price,
    the same split as `limit_px` -- and the separate reason matters because a
    stop-out ends at the worst price the trade ever saw while a breakeven exit
    does not, so several of the selfcheck's tightest invariants are true of one
    and false of the other.

    A breakeven exit still LOSES: it gives back the exit slippage and the
    commission. Modelling it as flat would be the same kind of free money the
    rest of this function exists to refuse. `be_offset_ticks` moves the stop to
    the entry plus that many ticks IN THE TRADE'S FAVOUR, as NinjaTrader does;
    at 0 it is the entry fill and nothing changes.

    `contracts` scales every currency figure -- P&L, both excursions, the fall
    from the running peak, and the commission, which is charged per contract
    because a broker charges per contract. It is here rather than at the account
    layer for one reason: the daily governor below is a DOLLAR threshold, and
    $3,000 on four contracts stops a trade that $3,000 on one would let run. A
    strategy that sizes itself must therefore be simulated at its own size.

    `day_target` / `day_loss` are that governor, and they are modelled the way
    NinjaTrader's is: tested on EVERY TICK against realized plus UNREALIZED P&L,
    flattening the open trade where it breaches and refusing every later entry
    that day. Testing it only on closed trades would be a different, kinder
    strategy -- the real one exits mid-trade, which is why a $3,000 target books
    $4,245 and a $2,000 limit books -$3,514. Days are counted on `gov_day`, the
    session-boundary day, not the calendar day.

    `on_bar_close` is a per-bar bracket manager (see `Strategy.on_bar_close`),
    called at the FIRST TICK OF THE NEXT BAR -- the earliest instant at which
    the previous bar is closed -- and before that tick's own high, low and exit
    tests are read. That is precisely what NinjaTrader's `Calculate.OnBarClose`
    sees, and it is why the mirror of a managed strategy can agree with it tick
    for tick. `bars` is the engine's bar dict and `params` the strategy's
    parameters, both passed straight through. All three default to None and a
    caller that omits them gets the pre-existing behaviour exactly.

    The engine keeps two refusals for itself, because they are properties of the
    market rather than of any strategy: a returned stop may only TIGHTEN, and a
    returned target may not land through the market -- it is clamped to the
    current print, which is what a real cancel-replace gets. Anything better
    would be the same free money the rest of this function exists to refuse.

    `flatten_hhmm` is a wall-clock cutoff in ET, `HHMM`, `0` meaning off: it
    additionally bounds the exit to the first tick of the trade's OWN SESSION
    at or after that time, reason `"flatten"`. The search is confined to the
    session's own slice on purpose -- `sec_of_day` is periodic, so a global
    search finds the first cut in the whole DATASET, which for any trade past
    day one lies in the past and would close every trade at its own entry.
    """
    ts, px = tape["ts"], tape["px"]
    n = len(ts)
    out: list[Trade] = []
    cool = cooldown_min * 60 * tp.TPS
    horizon = int(timeout_min * 60 * tp.TPS)
    free_at = -1
    slip = float(costs.slippage_ticks * costs.tick_size)

    # EVERY POSITION IS FLAT AT THE SESSION CLOSE, and this is not a preference.
    # The tape is RTH-filtered, so 16:00 of one day sits immediately next to 09:30
    # of the next IN THE ARRAY. A scan that ignores the boundary lets the next
    # session's opening gap "breach" today's stop: one FVG trade entered at
    # 30611.75 was filled out at 29718.50 -- 893 points, -$17,870 -- on a stop 40
    # ticks away. It also fed a 893-point overnight gap into the intraday drawdown
    # test, which is the number this whole product exists to get right.
    # A function of `ts` alone, so a sweep computes it once in `prepare` and
    # hands it down. Recomputing it here cost 34% of a sweep's wall clock: two
    # integer divisions over 12M ticks, per combination, for an answer that
    # cannot change while the tape does not.
    if day is None:
        day = tp.day_index(ts)
    gap_limit = int(max_gap_s * tp.TPS)
    nc = float(contracts)
    governed = day_target > 0 or day_loss > 0
    if governed and gov_day is None:
        gov_day = day
    gov_d, day_pnl, locked = None, 0.0, False
    # A function of the tape, so it is read once here rather than per trade.
    b_start = None if (on_bar_close is None or bars is None) else bars["start"]
    compiled = kernel.scanner(ts, px)       # None: the Python loop below does the work

    for k in range(len(entry_idx)):
        i0 = int(entry_idx[k])
        if i0 < 0:
            # numpy would read it as "from the end" and fill a tick nobody chose.
            raise ValueError(f"entry {k} has a negative tick index: {i0}")
        if i0 >= n or ts[i0] < free_at:
            continue
        if governed:
            # A NEW SESSION CLEARS BOTH THE RUNNING TOTAL AND THE LOCKOUT, which
            # is the whole of NinjaTrader's `ResetSession`. Reading it off the
            # entry tick means a day with no entries never needs a reset at all.
            gd = int(gov_day[i0])
            if gd != gov_d:
                gov_d, day_pnl, locked = gd, 0.0, False
            if locked:
                continue           # locked out: NT8 does not arm the next window
        d = int(direc[k])
        if limit_px is None:
            fill = float(px[i0]) + d * slip      # market order pays the spread
        else:
            fill = float(limit_px[k])            # resting limit fills at its price
        session_end = int(np.searchsorted(day, day[i0], "right"))
        st, tg = float(stop[k]), float(target[k])
        # INVARIANT: a trade cannot open already past its own stop or target.
        # Nobody fills you and then pays you for being stopped out, and nobody
        # hands you a target you were already through. Both were reachable when
        # the levels came from a signal price and the fill came from a later tick.
        if (fill <= st if d > 0 else fill >= st):
            continue
        if (fill >= tg if d > 0 else fill <= tg):
            continue
        stop_end = min(int(np.searchsorted(ts, ts[i0] + horizon,
                                           "left" if timeout_at_or_after else "right"))
                       + (1 if timeout_at_or_after else 0),
                       session_end)
        # `flatten_hhmm` further bounds the exit to the first tick of THIS
        # session at or after the cut, and relabels the reason "flatten" when
        # that bound is the one that binds. The search runs on the session's
        # OWN slice (i0:session_end) -- see the docstring for why a global
        # search over `ts` would be wrong.
        flattened = False
        if flatten_hhmm:
            # `flatten_offset_s` rebases the clock to the strategy's TRADING day
            # (LatigoBreak: 18:00 ET), so a 16:15 wall cuts an 18:00 entry the
            # next afternoon instead of reading it as already past the cut.
            cut_s = ((flatten_hhmm // 100) * 3600 + (flatten_hhmm % 100) * 60
                     - flatten_offset_s) % 86400
            sod = (tp.sec_of_day(ts[i0:session_end]) - flatten_offset_s) % 86400
            # The slice runs to the end of the CALENDAR day, so with an offset it
            # can wrap into the next trading day (16:59 -> 18:00 reads 82799 ->
            # 0) and `searchsorted` on the unsorted tail returned nonsense: 12
            # of 202 trades of a 15:50 window sailed past a 16:15 wall. Search
            # only the monotone head, i.e. this trading day.
            if flatten_offset_s:
                wrap = np.flatnonzero(np.diff(sod) < 0)
                if len(wrap):
                    sod = sod[:int(wrap[0]) + 1]
            # AN ENTRY ALREADY PAST THE CUT IS NOT A TRADE, and this is the case
            # the session-local search does NOT cover. When the entry tick is at
            # or after the cut, `searchsorted` returns 0, `flat_bound` becomes
            # i0 + 1, the scan `range(i0+1, i0+1)` is empty and the fallback
            # books the exit on the entry tick itself: entry_time == exit_time,
            # exit at the fill, P&L exactly minus two slippages and a
            # commission, reason "flatten". Measured on the shipped
            # drift_vwap_pullback over Jan-Mar, where flatten_hhmm is a live
            # parameter, an EARLIER flatten produced MORE trades and phantom
            # exits: 1555 -> 149 trades and no phantoms, 1500 -> 154 and 13,
            # 1400 -> 162 and 46. A time bound that must be monotonic was not,
            # because each phantom released `free_at` on the tick it took it and
            # let the next signal straight in. NinjaTrader does not open a
            # position it has to flatten in the same instant, and neither does
            # this: the signal is skipped.
            if len(sod) and sod[0] >= cut_s:
                continue
            flat_bound = int(np.searchsorted(sod, cut_s, "left")) + i0 + 1
            if flat_bound < stop_end:
                stop_end, flattened = flat_bound, True
        be = None if be_trigger is None else float(be_trigger[k])
        if be is not None and (be <= fill if d > 0 else be >= fill):
            be = None               # a trigger the entry is already past is not one
        be_stop = 0.0 if be is None else float(fill + d * be_offset_ticks * costs.tick_size)
        moved = False
        # `bars["start"]` is the tick index each bar OPENS at, so it is also the
        # first index at which the PREVIOUS bar is closed. Resolving the next
        # boundary to two integers here keeps an array lookup out of the tick
        # loop -- the loop below is the hot one, and a per-tick searchsorted was
        # what made an earlier version of this function 120x slower than a plain
        # scan. With no manager `next_open` stays -1, which the loop can never
        # equal because it starts at i0 + 1 >= 1.
        nb, next_open, entry_b = 0, -1, -1
        if b_start is not None:
            entry_b = int(np.searchsorted(b_start, i0, "right")) - 1
            nb = int(np.searchsorted(b_start, i0 + 1, "left"))
            next_open = int(b_start[nb]) if nb < len(b_start) else -1
        lo = hi = fill
        mdd = 0.0                   # running fall from the running peak
        exit_i, exit_px, why = None, None, (
            "flatten" if flattened else
            ("close" if stop_end == session_end else "timeout"))
        scan_start = i0 + 1
        if compiled is not None:
            # THE PYTHON LOOP BELOW IS THE REFERENCE AND THIS IS ITS COPY, in Rust
            # (kernel/src/lib.rs), about a hundred times faster per tick. Same
            # tests in the same order on the same numbers, so the trades are
            # identical to the last bit -- `test_kernel.py` holds both to it. A
            # rule changed in one has to change in the other.
            s = kernel.Scan(
                n=n, end=min(stop_end, n), gap_limit=min(gap_limit, kernel.INT64_MAX),
                next_open=next_open, direction=d, fill=fill,
                be=be or 0.0, armed=be is not None, be_stop=be_stop,
                target_through=bool(target_trade_through), governed=bool(governed),
                day_pnl=day_pnl, day_target=day_target, day_loss=day_loss,
                point_value=costs.point_value, contracts=nc,
                i=scan_start, stop=st, target=tg, lo=lo, hi=hi, mdd=mdd)
            code = compiled(s)
            while code == kernel.BAR:       # a bar closed: the strategy speaks, then it goes on
                s.stop, s.target = _reprice(on_bar_close, bars, nb, entry_b, d, fill,
                                            s.stop, s.target, params, float(px[s.i]))
                nb += 1
                s.next_open = int(b_start[nb]) if nb < len(b_start) else -1
                code = compiled(s)
            lo, hi, mdd, moved = s.lo, s.hi, s.mdd, bool(s.moved)
            if code != kernel.RAN_OUT:
                exit_i, exit_px, why = s.exit_i, s.exit_px, kernel.REASONS[code]
                if why == "stop" and moved:
                    why = "be"
            scan_start = n                  # nothing left for the loops below
        elif fast_static and not governed and be is None and b_start is None:
            end = min(stop_end, n)
            prices = px[scan_start:end].astype(np.float64, copy=False)
            gaps = ts[scan_start:end] - ts[i0:end - 1] > gap_limit
            stops = prices <= st if d > 0 else prices >= st
            targets = ((prices > tg) if d > 0 else (prices < tg)) if target_trade_through else (
                (prices >= tg) if d > 0 else (prices <= tg))
            hits = np.flatnonzero(gaps | stops | targets)
            used = len(prices)
            if len(hits):
                j = int(hits[0]); exit_i = scan_start + j
                if gaps[j]:
                    exit_i -= 1; exit_px = float(px[exit_i]); why = "gap"; used = j
                elif stops[j]:
                    exit_px = min(st, float(prices[j])) if d > 0 else max(st, float(prices[j]))
                    why = "stop"; used = j + 1
                else:
                    exit_px = tg; why = "target"; used = j + 1
            path = prices[:used]
            if len(path):
                lo = min(fill, float(path.min())); hi = max(fill, float(path.max()))
                drops = (np.maximum.accumulate(np.maximum(path, fill)) - path) if d > 0 else (
                    path - np.minimum.accumulate(np.minimum(path, fill)))
                mdd = float(drops.max())
            scan_start = end
        for i in range(scan_start, min(stop_end, n)):
            # A HOLE IN THE TAPE IS NOT A PRICE MOVE. This contract's data has
            # missing hours -- 2026-07-17 jumps 3,538 seconds in one step, and a
            # second hole of 377 seconds moved price 98 points. Resolving a stop
            # across one of those books a fill the market never printed: it turned
            # a 40-tick stop into a -$1,960 loss. Close at the last real tick and
            # label it, so the run reports missing data instead of inventing a
            # catastrophe from it.
            if ts[i] - ts[i - 1] > gap_limit:
                exit_i, exit_px, why = i - 1, float(px[i - 1]), "gap"
                break
            if i == next_open:
                st, tg = _reprice(on_bar_close, bars, nb, entry_b, d, fill, st, tg,
                                  params, float(px[i]))
                nb += 1
                next_open = int(b_start[nb]) if nb < len(b_start) else -1
            p = float(px[i])
            if p < lo: lo = p
            if p > hi: hi = p
            # Measured against the RUNNING peak, so it is taken before the exit
            # tests below -- a stop-out's own breaching tick is part of the fall
            # that an intraday floor would have been tested against.
            drop = (hi - p) if d > 0 else (p - lo)
            if drop > mdd: mdd = drop
            # Move the stop BEFORE the exit tests. On the tick that reaches the
            # trigger the old stop is far behind and cannot fire, and the target
            # -- if this same tick reached it too -- still wins below.
            if be is not None and (p >= be if d > 0 else p <= be):
                st, be, moved = be_stop, None, True
            hit_stop = (p <= st) if d > 0 else (p >= st)
            hit_targ = ((p > tg) if d > 0 else (p < tg)) if target_trade_through else (
                (p >= tg) if d > 0 else (p <= tg))
            if hit_stop:                          # stop wins a tie, on purpose
                # Fill at the WORSE of the stop level and the price that breached
                # it. A stop is a market order: when price jumps straight through
                # it, the fill is on the far side of the jump, not at the level.
                # Filling at the level was worth real money -- trades showed a
                # worst excursion of -$510 while booking the nominal -$212 loss,
                # and the tick-gap distribution says the fastest 10% of moves jump
                # 5 ticks between prints.
                exit_px = min(st, p) if d > 0 else max(st, p)
                exit_i, why = i, ("be" if moved else "stop"); break
            if hit_targ:
                exit_i, exit_px, why = i, tg, "target"; break
            # THE GOVERNOR IS TESTED LAST ON THE TICK, so a tick that also
            # breached a bracket books the bracket. The brackets are resting
            # orders sitting at the exchange; the governor is a market order
            # this program sends after seeing the print, and it cannot beat an
            # order that was already there.
            if governed:
                total = day_pnl + (p - fill) * d * costs.point_value * nc
                if ((day_target > 0 and total >= day_target)
                        or (day_loss > 0 and total <= -day_loss)):
                    exit_i, exit_px, why = i, p, "governor"; break
        if exit_i is None:
            exit_i = min(stop_end, n) - 1
            exit_px = float(px[exit_i])
        exit_px -= d * slip                       # and again on exit
        gross = (exit_px - fill) * d * costs.point_value * nc
        adverse = (lo if d > 0 else hi)
        favorable = (hi if d > 0 else lo)
        pnl = gross - costs.commission * nc       # a broker bills per contract
        out.append(Trade(
            entry_time=tp.to_datetime(ts[i0]), exit_time=tp.to_datetime(ts[exit_i]),
            direction=d, entry_price=fill, exit_price=exit_px,
            pnl=pnl,
            mae=min((adverse - fill) * d * costs.point_value * nc, 0.0),
            mfe=max((favorable - fill) * d * costs.point_value * nc, 0.0),
            reason=why, intra_mdd=mdd * costs.point_value * nc,
            entry_tick_index=i0, exit_tick_index=exit_i))
        free_at = ts[exit_i] + cool
        if governed:
            day_pnl += pnl
            # Either the governor fired inside the trade, or a bracket exit left
            # the day past a threshold -- NinjaTrader's next tick sees the same
            # total and locks out just the same. Both end the trading day.
            locked = (why == "governor"
                      or (day_target > 0 and day_pnl >= day_target)
                      or (day_loss > 0 and day_pnl <= -day_loss))
    return out


def prepare(contract, tf_secs=300, start=None, end=None, rth_only=True,
            strategy=None) -> dict:
    """Load, slice and bar the tape once, for reuse across many runs.

    Measured on 28 days of NQ: loading the cache, slicing to RTH and building
    bars costs 0.66 s, while the strategy and the fill loop cost 0.15 s. A sweep
    that calls `backtest` naively therefore spends 80% of its time re-reading
    data that did not change -- hoisting this out makes a 200-combination sweep
    roughly five times faster.
    """
    # The strategy decides the session, not the caller: an overnight setup on an
    # RTH tape returns no trades and no error, and every screen would then report
    # a flat, healthy-looking nothing.
    if strategy is not None and LIBRARY[strategy].full_session:
        rth_only = False
    # Narrow at load time (Task 5's ranged `load_cache`) so the full tape is
    # never held alive once the request only wants a slice of it -- and drop
    # the narrowed-but-still-whole-tape reference the moment slice_range has
    # produced its own copy, so RTH-only trims (the common case) actually free
    # the overnight ticks instead of keeping them pinned for the rest of prepare().
    raw = tp.load_cache(contract, start, end)
    t = tp.slice_range(raw, start, end, rth_only=rth_only)
    del raw
    if not len(t["ts"]):
        raise SystemExit("no ticks in that range")
    dayi = tp.day_index(t["ts"])
    days = np.unique(dayi)
    # EVERYTHING BELOW IS A FUNCTION OF THE TAPE, NOT OF THE PARAMETERS, and it
    # used to be recomputed inside every `backtest` call. Profiled on a 16-
    # combination sweep over 12.1M ticks, the three of them -- day_index, unique
    # and the two diffs -- were 73% of the run, against 19% for the fill loop
    # that does the actual simulating. A sweep is not compute-bound on the
    # simulation; it was compute-bound on constants.
    dt = np.diff(t["ts"])
    holes = np.flatnonzero((dt > MAX_GAP_S * tp.TPS) & (np.diff(dayi) == 0))
    return dict(contract=contract, tape=t, bars=tp.build_bars(t, tf_secs),
                tf_secs=tf_secs, rth_only=rth_only, days=len(days),
                start=tp.date_str(days[0]), end=tp.date_str(days[-1]),
                dayi=dayi, n_holes=len(holes),
                hole_days=sorted({tp.date_str(int(dayi[i])) for i in holes}))


def backtest(contract, strategy_name, tf_secs=300, start=None, end=None,
             params=None, costs: Costs | None = None, rth_only=True, ctx=None):
    """One run. Returns (trades, meta) -- meta records all three inputs.

    `ctx` is an optional prepared tape from `prepare()`; pass it to run many
    parameter sets against the same data without re-reading it.
    """
    strat = LIBRARY[strategy_name]()
    p = {k: v.default for k, v in strat.params.items()}
    p.update(params or {})
    costs = costs or Costs()

    if ctx is None:
        ctx = prepare(contract, tf_secs, start, end, rth_only, strategy_name)
    elif ctx["tf_secs"] != tf_secs:
        raise SystemExit(f"prepared tape is {tp.tf_label(ctx['tf_secs'])}, asked for "
                         f"{tp.tf_label(tf_secs)}")
    elif strat.full_session and ctx["rth_only"]:
        raise SystemExit(f"{strategy_name} trades outside RTH — prepare the tape "
                         f"with strategy={strategy_name!r} (or rth_only=False)")
    rth_only = ctx["rth_only"]              # the tape that ran, not the request
    t, bars = ctx["tape"], ctx["bars"]

    # THE MULTIPLIER IS A PROPERTY OF THE TAPE, NOT A COST SETTING. Commission
    # and slippage are the user's assumptions and stay theirs; what a point is
    # worth is not negotiable, so it is resolved from the contract that actually
    # ran and overwrites whatever the caller happened to construct.
    pv, tick = instrument(ctx["contract"])
    costs = replace(costs, point_value=pv, tick_size=tick)
    # And the STRATEGY is told too, or it sizes its stops in NQ ticks on a tape
    # that is not NQ while the engine below charges the real ones. `strat` is
    # constructed fresh per call just above, so this is per-run state and two
    # threads on two contracts cannot see each other's.
    strat.tick, strat.point_value = tick, pv

    res = strat.entries(bars, t, p)
    ei, dr, st, tg = res[:4]
    # A retrace strategy rests a limit at its level; a breakout crosses the
    # spread. A strategy that trades on a limit says so by returning a fifth
    # array, so the fill model is a property of the setup rather than an accident
    # of who wrote the entry function.
    lim = res[4] if len(res) > 4 else None
    # And a sixth for a breakeven trigger, on the same principle: the engine owns
    # the mechanism, the strategy owns the price, and a setup that wants neither
    # returns four arrays and is unaffected.
    bet = res[5] if len(res) > 5 else None
    cd = p.get("cooldown_min", 0.0)
    # `.get` with the neutral default throughout: a strategy that declares none
    # of these is resolved exactly as it was before they existed.
    tgt = float(p.get("daily_profit_target", 0.0))
    dl = float(p.get("daily_loss_limit", 0.0))
    gd = None
    if (tgt > 0 or dl > 0) and strat.session_offset_s:
        # The governor's day, not the calendar's. Shifting the tape back by the
        # session offset and reusing `day_index` keeps one definition of a day.
        gd = tp.day_index(t["ts"] - strat.session_offset_s * tp.TPS)
    # And the bar-close bracket manager, found on the strategy rather than in its
    # return value: it is a property of the setup for its whole life, not of one
    # signal. A strategy that does not define it is resolved exactly as before.
    mgr = strat.on_bar_close
    # THE TWO STOP-MOVERS ARE MUTUALLY EXCLUSIVE, and this is an error rather
    # than a silent merge: `be_trigger` jumps the stop to the entry ONCE, a
    # manager trails it continuously, and a breakeven jump landing after the
    # trail has already climbed past the entry would LOOSEN the stop -- the one
    # thing `resolve` promises can never happen. A managed strategy trails
    # through breakeven by construction and does not need the other mechanism.
    if mgr is not None and bet is not None:
        raise SystemExit(f"{strategy_name}: on_bar_close() and a breakeven trigger "
                         f"both move the stop — pick one")
    trades = resolve(t, ei, dr, st, tg, costs, cooldown_min=cd, limit_px=lim,
                     day=ctx["dayi"], be_trigger=bet,
                     contracts=p.get("contracts", 1),
                     be_offset_ticks=p.get("breakeven_offset_ticks", 0.0),
                     day_target=tgt, day_loss=dl, gov_day=gd,
                     timeout_min=float(p.get("timeout_min", 240.0)),
                     flatten_hhmm=int(p.get("flatten_hhmm", 0)),
                     flatten_offset_s=strat.session_offset_s,
                     on_bar_close=mgr, bars=bars if mgr is not None else None,
                     params=p)

    # Data quality, reported rather than assumed: a silence longer than MAX_GAP_S
    # inside a session means hourly files are missing, and every bar spanning one
    # is fiction. The user needs to see that before believing a P&L built on it.
    # Measured once per tape in `prepare`, not once per parameter set.
    meta = dict(contract=contract, strategy=strategy_name, label=strat.label,
                timeframe=tp.tf_label(tf_secs), tf_secs=tf_secs, start=ctx["start"],
                end=ctx["end"], days=ctx["days"], rth_only=rth_only,
                params=p, bars=len(bars["t"]), ticks=len(t["ts"]),
                signals=len(ei), trades=len(trades),
                data_holes=ctx["n_holes"], hole_days=ctx["hole_days"],
                gap_exits=sum(1 for x in trades if x.reason == "gap"),
                # THE EFFECTIVE CHARGE PER TRADE, not the per-contract rate. The
                # report reconstructs gross by adding this back to a net that was
                # already booked at size, so a four-lot run reporting the one-lot
                # rate understates both its gross and its commission while still
                # balancing -- self-consistent and wrong, the worst kind.
                commission=costs.commission * float(p.get("contracts", 1)),
                slippage_ticks=costs.slippage_ticks,
                # REPORTED so it can be checked by eye. The bug this replaced was
                # silent precisely because no screen ever said what a point cost.
                point_value=pv, tick_size=tick,
                # A managed run and an unmanaged one are different experiments,
                # and the difference is invisible in every other field here.
                managed=mgr is not None)

    # THE LEDGER MUST SHOW THE PRICE THAT ACTUALLY TRADED. The ALL tape is
    # back-adjusted so indicators do not see a multi-hundred-point step at each
    # roll, but a user checks these fills against NinjaTrader, and an entry
    # printed hundreds of points below what the screen said that day reads as
    # a bug. Only entry_price/exit_price are mapped -- pnl/mae/mfe/intra_mdd
    # are DIFFERENCES and a constant offset cancels in a subtraction; mapping
    # them too would corrupt them. Imported here rather than at module scope:
    # `continuous` imports `tape`, and engine importing it at the top either
    # way makes that circular (see tape.py's own local imports of it).
    if contract == "ALL" and trades:
        import continuous as _c
        cmeta = _c.load_meta()
        if cmeta and cmeta.get("roll_ts"):
            entry_ts = np.array([tp.to_net(t.entry_time) for t in trades], np.int64)
            exit_ts = np.array([tp.to_net(t.exit_time) for t in trades], np.int64)
            entry_px = np.array([t.entry_price for t in trades], np.float64)
            exit_px = np.array([t.exit_price for t in trades], np.float64)
            raw_entry = _c.to_raw(entry_px, entry_ts, cmeta)
            raw_exit = _c.to_raw(exit_px, exit_ts, cmeta)
            for t, ep, xp in zip(trades, raw_entry, raw_exit):
                t.entry_price, t.exit_price = float(ep), float(xp)

    return trades, meta


# THE FEWEST SESSIONS A DAILY t MAY BE PUBLISHED FROM. It used to be two, and
# two is not a sample: at one degree of freedom the null t is Cauchy, which has
# no mean and no variance, so it is unbounded by construction. That is not a
# hypothetical -- a real three-session run of `latigo_break` recorded t = 216.08
# and became the "best result you have ever found" that every later noise
# ceiling was compared against. Its three daily totals were 2962.56, 3005.12 and
# 2965.12: a daily profit target of $3,000 had clamped all three to the same
# number, so the denominator was 23.87 on a mean of 2977.60. The same
# configuration over 39 sessions scores -0.75.
#
# The number comes from what noise alone reaches, 200k null draws per row:
#
#     sessions   df    p99 |t|   worst of 200k     vs a normal's p99
#            2    1      64.75         103,859.7             25.14x
#            3    2      10.10             353.7              3.92x
#            5    4       4.58              38.7              1.78x
#            8    7       3.51              12.7              1.36x
#           11   10       3.18              11.9              1.24x
#           20   19       2.87               6.4              1.11x
#           30   29       2.75               6.0              1.07x
#
# `ledger.expected_max_t` prices the ceiling as the max of n standard NORMALS,
# so wherever that last column is far from 1.00 the ceiling understates what
# chance produces -- and understating it flatters the user, the one direction
# this project's guardrails must never err in. Twenty is where the overshoot
# falls to a ninth. Below it there is no number to report, and `nan` is already
# what every consumer reads as "not enough trading days".
MIN_T_DAYS = 20


def summarise(trades, meta):
    if not trades:
        return dict(**meta, pnl=0.0, wr=0.0, per_day=0.0,
                    t_daily=float("nan"), t_days=0)
    pnl = np.array([t.pnl for t in trades])
    by_day: dict[str, float] = {}
    for t in trades:
        by_day[t.date] = by_day.get(t.date, 0.0) + t.pnl
    daily = np.array(list(by_day.values()))
    # Cluster-robust: intraday trades share a session and are not independent,
    # so the gate statistic is computed on daily totals, not per trade.
    t_daily = (daily.mean() / (daily.std(ddof=1) / np.sqrt(len(daily)))
               if len(daily) >= MIN_T_DAYS and daily.std(ddof=1) > 0
               else float("nan"))
    return dict(**meta, pnl=float(pnl.sum()), wr=float((pnl > 0).mean()),
                mean=float(pnl.mean()), per_day=len(trades) / max(meta["days"], 1),
                t_daily=float(t_daily), t_days=len(daily))


def selfcheck():
    """Regressions for the traps this engine has actually fallen into."""
    c = tp.sample_contract()
    if c is None:
        print("no tape cached — run: python3 tape.py --build 'NQ 09-26'")
        return

    # 1. LOOKAHEAD. ORB's opening range is a TIME window, so its high/low is the
    #    same whether drawn as 1m or 15m bars, and the entry is the tick that
    #    crosses it. Identical results across timeframes is therefore the
    #    CORRECT behaviour -- and the first implementation, which entered at the
    #    bar's first tick using end-of-bar information, scored t=4.78 instead.
    #    The 30-second bar is in the list for a second reason: sub-minute sizes go
    #    through the same code, and a run that silently re-barred to something else
    #    would break this invariant rather than pass it quietly.
    res = {tf: summarise(*backtest(c, "orb", tf)) for tf in (30, 60, 300, 900)}
    pnls = {tf: round(r["pnl"], 2) for tf, r in res.items()}
    assert len(set(pnls.values())) == 1, f"ORB must be timeframe-invariant: {pnls}"

    # 2. A bar-counting strategy must NOT be timeframe-invariant, or bars are
    #    not really being rebuilt. 30s vs 2m spans both units.
    ma = {tf: summarise(*backtest(c, "ma_cross", tf)) for tf in (30, 120, 900)}
    assert ma[30]["trades"] != ma[900]["trades"] and ma[30]["trades"] != ma[120]["trades"], \
        f"MA cross should differ by timeframe: {[m['trades'] for m in ma.values()]}"

    # 3. Pessimism must be monotonic: more slippage can never help.
    a = summarise(*backtest(c, "orb", 300, costs=Costs(slippage_ticks=0)))
    b = summarise(*backtest(c, "orb", 300, costs=Costs(slippage_ticks=5)))
    assert b["pnl"] < a["pnl"], f"slippage did not hurt: {a['pnl']} -> {b['pnl']}"

    # 4. A date range must actually restrict the data. The cut is derived from what
    #    this contract actually holds: a hardcoded date silently stopped restricting
    #    anything the day a contract whose tape ends earlier became `contracts[0]`,
    #    and the test failed for the data rather than for the code.
    lo, hi, _ = tp.available_range(c)
    cut = tp.date_str(np.unique(tp.day_index(tp.load_cache(c)["ts"]))[-2])
    full = summarise(*backtest(c, "orb", 300))
    half = summarise(*backtest(c, "orb", 300, start=None, end=cut))
    assert half["days"] < full["days"], (
        f"date range had no effect: {c} spans {lo}..{hi}, cut at {cut}")

    # 5. Every trade must resolve to a real exit reason.
    tr, m5 = backtest(c, "orb", 300)
    assert all(t.reason in ("stop", "be", "target", "timeout", "close", "gap")
               for t in tr)
    assert all(t.mae <= 0 <= t.mfe for t in tr), "MAE/MFE signs"

    # 5b. THE MULTIPLIER MUST COME FROM THE CONTRACT, AND MUST REACH THE MONEY.
    #     A micro is a tenth of its parent, so an MNQ tape priced as NQ -- same
    #     ticks, same prices, nothing on screen out of place -- reports ten times
    #     the P&L, ten times the drawdown, and a prop-firm verdict for an account
    #     nobody traded. Both halves are checked: that the contract resolves, and
    #     that the resolved number is what multiplies the points.
    assert instrument("NQ 09-26")[0] == 20.0, instrument("NQ 09-26")
    assert instrument("MNQ 09-26")[0] == 2.0, instrument("MNQ 09-26")
    #     ES is here because it is the one that collides: NinjaTrader's table
    #     also holds "ES" the NYSE stock at $1/point (see `master_instruments`).
    assert instrument("ES 09-26")[0] == 50.0, instrument("ES 09-26")
    assert m5["point_value"] == instrument(c)[0], (m5["point_value"], c)
    _sod = np.arange(9 * 3600 + 1800, 16 * 3600 + 1)          # 09:30..16:00, 1s
    _ramp = dict(ts=(20_000 * 86400 + tp.NET_EPOCH_S) * tp.TPS
                    + _sod.astype(np.int64) * tp.TPS,
                 px=np.linspace(20000.0, 20100.0, len(_sod)))
    _i0 = int(np.searchsorted(_sod, 10 * 3600))
    _free = Costs(commission=0.0, slippage_ticks=0.0)
    _big, _small = (resolve(_ramp, [_i0], [1], [19000.0], [21000.0],
                            replace(_free, point_value=pv), timeout_min=600.0)[0]
                    for pv in (20.0, 2.0))
    assert _small.pnl > 0 and abs(_big.pnl - 10 * _small.pnl) < 1e-6, \
        f"point value must scale P&L: {_big.pnl} vs {_small.pnl}"

    # 5c. A DAILY t NEEDS A SAMPLE, and the shape that produced the worst one is
    #     built here rather than described: three sessions whose totals a $3,000
    #     daily target had clamped to within $43 of each other. That is t = 216
    #     under the old two-session floor -- and it was recorded, and it became
    #     the best result the ledger had ever seen. The same series stretched to
    #     MIN_T_DAYS sessions must publish a number again, or this check would
    #     also pass with the statistic switched off entirely.
    class _T:
        def __init__(self, day, pnl):
            self.pnl, self.mae, self.mfe = pnl, 0.0, 0.0
            self.date = f"2026-07-{day:02d}"
    _clamped = [2962.56, 3005.12, 2965.12]
    _short = summarise([_T(d + 1, v) for d, v in enumerate(_clamped)],
                       dict(days=len(_clamped)))
    assert _short["t_daily"] != _short["t_daily"], (
        f"three clamped sessions must publish no t, got {_short['t_daily']}")
    #     The long series keeps the clamped winners and lets losing days back in,
    #     which is what a real month looks like and what the three-session window
    #     happened to exclude: the same configuration over 39 sessions scores
    #     -0.75, not 216.
    _long = [(-1500.0 if i % 4 == 3 else _clamped[i % 3]) for i in range(MIN_T_DAYS)]
    _ok = summarise([_T(d + 1, v) for d, v in enumerate(_long)], dict(days=len(_long)))
    assert _ok["t_daily"] == _ok["t_daily"], "MIN_T_DAYS sessions must publish a t"
    assert _ok["t_days"] == MIN_T_DAYS, _ok["t_days"]
    assert abs(_ok["t_daily"]) < 10, (
        f"a month of ordinary days must not score {_ok['t_daily']:.0f}")

    # 5d. A STRATEGY'S "TICKS" ARE THE INSTRUMENT'S TICKS. Every setup here sizes
    #     its stop, target and filters in ticks, and every one of them multiplied
    #     by NQ's 0.25 whatever tape was loaded, while `resolve` charged slippage
    #     and measured risk at the real one. The two only ever agreed because NQ,
    #     MNQ, ES and MES are all 0.25 -- on MYM (1.00) or M2K (0.10), both of
    #     which are on this machine's disk, they did not, and nothing said so.
    _ctx5 = prepare(c, 300, strategy="orb")
    _p5 = {k: v.default for k, v in LIBRARY["orb"]().params.items()}

    def _levels(tick):
        s = LIBRARY["orb"]()
        s.tick = tick
        e = s.entries(_ctx5["bars"], _ctx5["tape"], _p5)
        return e[0], e[2], e[3]
    _i1, _st1, _tg1 = _levels(0.25)
    _i4, _st4, _tg4 = _levels(1.00)
    assert np.array_equal(_i1, _i4), "the tick size must not move the entries"
    assert np.allclose(np.abs(_tg4 - _st4), 4 * np.abs(_tg1 - _st1)), \
        "stop and target distances must scale with the instrument's tick"

    #     Driven end to end through `instrument` as well, because the WIRING is
    #     the part that rots: a class attribute nobody sets looks identical from
    #     inside the strategy. Patch what the resolver reads, not the resolver.
    import nttrades as _nt5
    _keep5 = _nt5.master_instruments
    _nt5.master_instruments = lambda *a, **k: {"NQ": (20.0, 1.00)}
    try:
        _wide, _wmeta = backtest(c, "orb", 300)
    finally:
        _nt5.master_instruments = _keep5
    assert _wmeta["tick_size"] == 1.00, _wmeta["tick_size"]
    _hit = sum(1 for x in tr if x.reason == "stop")
    _hit_wide = sum(1 for x in _wide if x.reason == "stop")
    assert _hit_wide < _hit, (
        f"a stop four times wider must be reached less often: {_hit_wide} vs {_hit}")

    # 6. THE INVARIANT THAT CAUGHT A REAL BUG. A stop-out cannot make money and a
    #    target cannot lose it. Both were violated when a strategy measured its
    #    stop from a signal LEVEL while the engine filled at a later tick: one
    #    stop-out booked +$17,635 and the strategy showed +$34K over 23 days.
    #    Checked across every strategy, because the mistake is not local to one.
    #
    #    ⚠ BOTH CLAUSES ARE FALSE UNDER A BAR-CLOSE MANAGER, and this loop must
    #    not be extended to one. A trailing stop is SUPPOSED to exit in profit --
    #    that is the entire point of it -- and the exact-excursion identity below
    #    holds only while the stop never moves. It does not fire today because
    #    this loop walks `LIBRARY` and every managed strategy is a plugin, so the
    #    day someone registers one here they will see this assert break on a
    #    perfectly correct result and "fix" the result. The invariants that
    #    survive management are weaker and are checked in 10h instead: the exit
    #    is at or worse than the stop level in force at that instant, and
    #    `pnl <= mfe`. Gate any extension on `meta["managed"]`.
    #    `replace` mirrors what `backtest` does to the costs it is handed: the
    #    bounds below are in dollars, so they have to be in THIS tape's dollars.
    _pv, _tick = instrument(c)
    costs = replace(Costs(), point_value=_pv, tick_size=_tick)
    slip_cost = costs.slippage_ticks * costs.tick_size * costs.point_value
    for name in LIBRARY:
        trades, meta = backtest(c, name, 300, costs=costs)
        # 7. NO TRADE MAY SPAN TWO DATES. The tape is RTH-filtered, so the array
        #    hides the overnight break entirely: 16:00 sits next to 09:30. Every
        #    strategy fell through it, and the damage was not subtle -- an FVG
        #    long entered at 30611.75 was stopped out at 29718.50 by the next
        #    morning's gap, booking -$17,870 on a 40-tick stop and feeding an
        #    893-point overnight excursion into the intraday drawdown test.
        for t in trades:
            assert t.entry_time.date() == t.exit_time.date(), (
                f"{name}: trade spans {t.entry_time} -> {t.exit_time}")
        for t in trades:
            if t.reason == "stop":
                assert t.pnl < 0, f"{name}: profitable stop-out {t.pnl:+.0f}"
                # A stop fills at the price that breached it, and that price is
                # by definition the worst seen -- anything worse earlier would
                # have triggered first. So the loss is exactly the excursion plus
                # exit slippage and commission. Any drift here means the stop has
                # gone back to filling at its level through a gap.
                want = t.mae - slip_cost - costs.commission
                assert abs(t.pnl - want) < 0.01, (
                    f"{name}: stop paid {t.pnl:.2f}, excursion implies {want:.2f}")
            elif t.reason == "be":
                # A BREAKEVEN EXIT IS NOT FLAT. The stop moved to the entry
                # fill, so the exit gives back the exit slippage and the
                # commission and can only be worse than that -- a stop is a
                # market order and may still slip through its level. Anything
                # at or above zero here means breakeven was modelled as free.
                assert t.pnl <= -(slip_cost + costs.commission) + 0.01, (
                    f"{name}: breakeven exit booked {t.pnl:+.2f}, at best it "
                    f"costs {-(slip_cost + costs.commission):.2f}")
            elif t.reason == "target":
                assert t.pnl > 0, f"{name}: losing target exit {t.pnl:+.0f}"
        # 8b. THE FALL FROM THE RUNNING PEAK is what an intraday trailing floor
        #     tests, and it is bounded on both sides by the two excursions.
        #     Below |MAE| would mean the trade never fell as far as its own low
        #     (the peak is at worst the entry, which is where the fall is
        #     measured from). Above MFE-MAE would mean it fell further than the
        #     distance between its best and worst prices. A violation of either
        #     bound means the running peak is being read from the wrong side of
        #     the trade, and every Apex-style pass rate built on it is wrong.
        for t in trades:
            assert -t.mae <= t.intra_mdd + 0.01, (
                f"{name}: fall {t.intra_mdd:.2f} shallower than its low {-t.mae:.2f}")
            assert t.intra_mdd <= t.mfe - t.mae + 0.01, (
                f"{name}: fall {t.intra_mdd:.2f} exceeds peak-to-trough "
                f"{t.mfe - t.mae:.2f}")
            assert t.mfe >= t.pnl - 0.01, (
                f"{name}: peak {t.mfe:.2f} below realised {t.pnl:.2f}")
            # And for a stop-out the upper bound is TIGHT. A stop ends AT its
            # worst price -- anything worse earlier would have triggered first
            # -- so every peak the trade ever made is behind the low, and the
            # fall from the running peak is exactly peak-to-trough. This is the
            # one exit whose path shape is known without looking, which makes it
            # the check that catches an off-by-one in the running maximum.
            if t.reason == "stop":
                assert abs(t.intra_mdd - (t.mfe - t.mae)) < 0.01, (
                    f"{name}: stop-out fell {t.intra_mdd:.2f}, peak-to-trough "
                    f"is {t.mfe - t.mae:.2f}")
        # 8. A stop cannot lose an unbounded amount. Slipping through its level is
        #    real: measured on this tape the median gap-through is 0-3 ticks and
        #    p90 is 3-8, with a tail to 62 ticks for the strategies that enter in
        #    the fastest moments. What is NOT real is 392 or 3,573 ticks, which is
        #    what resolving a fill across a hole in the tape or across the
        #    overnight break produced. The bound sits above the measured tail and
        #    far below those, so it catches the class of bug without encoding noise.
        nominal = (LIBRARY[name]().risk_ticks(meta["params"])
                   * costs.tick_size * costs.point_value)
        bound = -(nominal + 100 * costs.tick_size * costs.point_value)
        for t in trades:
            if t.reason == "stop":
                assert t.pnl >= bound, (
                    f"{name}: stop lost {t.pnl:,.0f}, bound {bound:,.0f} "
                    f"({meta['data_holes']} data holes in range)")

    # 9. THE TIME WINDOW IS A CONSTRAINT, NOT A LABEL. It is tested on the entry
    #    tick rather than on the signal bar, so the check is on entry times: a
    #    window read off the bar would let a 14:59 bar enter at 15:00:20.
    rb, rbm = backtest(c, "range_break", 60, params={"session_start": 600,
                                                    "last_entry": 720})
    for t in rb:
        s = t.entry_time.hour * 60 + t.entry_time.minute
        assert 600 <= s < 720, f"range_break entered at {t.entry_time}"
    wide = summarise(*backtest(c, "range_break", 60))
    assert wide["signals"] >= len(rb), "narrowing the window added signals"
    # 9b. BREAKEVEN MUST DO SOMETHING, AND ONLY WHAT IT SAYS. Arming it can only
    #     turn winners-that-came-back into small losses and losers into smaller
    #     ones, so it must produce `be` exits that the same run without it does
    #     not have -- and it must never touch a trade that went straight to its
    #     target, which is the mistake a trigger tested on the wrong side makes.
    off, om = backtest(c, "range_break", 60, params={"be_trigger_pct": 0})
    on, _ = backtest(c, "range_break", 60, params={"be_trigger_pct": 50})
    assert not any(t.reason == "be" for t in off), "be_trigger_pct=0 still moved a stop"
    assert any(t.reason == "be" for t in on), "breakeven never triggered"
    assert (sum(1 for t in on if t.reason == "target")
            <= sum(1 for t in off if t.reason == "target")), (
        "breakeven created target exits, which it cannot do")
    # And a consolidation is defined by its width: nothing wider than
    # max_range_ticks may arm. Checked by squeezing the ceiling to the floor,
    # which must leave strictly fewer signals than the default band.
    tight = summarise(*backtest(c, "range_break", 60,
                                params={"min_range_ticks": 1, "max_range_ticks": 20}))
    assert tight["signals"] < wide["signals"], (
        f"range width had no effect: {tight['signals']} vs {wide['signals']}")

    # 10. THE WINDOWS ARE THE STRATEGY. LatigoBreak's three windows are offsets
    #     from the 18:00 ET session begin, and two of them live outside RTH -- so
    #     the two ways this port can be silently wrong are an RTH tape (finds
    #     nothing, reads as "no edge") and an offset that drifts (trades the
    #     wrong minutes and reads as an edge). Both are checked on entry TIMES.
    lb, lbm = backtest(c, "latigo_break", 300)
    assert not lbm["rth_only"], "latigo_break was handed an RTH tape"
    win_s = [(18 * 3600 + o) % 86400 for o in LatigoBreak._OFFSETS]
    span = max(30 * 60, 30 + 60)                  # default window, floored
    for t in lb:
        s = (t.entry_time.hour * 3600 + t.entry_time.minute * 60
             + t.entry_time.second)
        assert any((s - w0) % 86400 <= span for w0 in win_s), (
            f"latigo_break entered at {t.entry_time}, outside every window")
    # A flag that does nothing is the classic silent bug, and so is a degenerate-
    # candle gate that never gates.
    off = summarise(*backtest(c, "latigo_break", 300, params={
        "trade_globex_reopen": 0, "trade_evening": 0, "trade_us_open": 0}))
    assert off["trades"] == 0, f"windows all off still traded {off['trades']} times"
    # The degenerate-candle gate has to BITE, and "a 400-tick threshold silences
    # it" is not the way to say so: this tape really does hold 30-second opening
    # ranges of 400-729 ticks (2026-06-14 and 2026-07-26 at the reopen, 2026-06-12
    # at 09:30). Asserting zero there passed by luck and would have failed the day
    # a news reopen landed in the range. Monotonic instead, plus one threshold no
    # opening candle can reach.
    tight = summarise(*backtest(c, "latigo_break", 300, params={"min_r30_ticks": 100}))
    assert tight["signals"] < lbm["signals"], "min_r30_ticks never skipped a window"
    none = summarise(*backtest(c, "latigo_break", 300,
                               params={"min_r30_ticks": 100_000}))
    assert none["signals"] == 0, "an unreachable opening range still traded"
    # 10b. THE CONFIRMATION MUST DEGENERATE TO THE NAIVE CHASE. With no hold and
    #      no extension required, NT8's `ConfirmReady` is true on the break print
    #      itself, so the filtered path must produce the SAME entries as the
    #      unfiltered one, tick for tick. This is the check that catches an
    #      off-by-one in the confirmation index -- the filter is otherwise free to
    #      be quietly wrong, because a different entry still looks like a trade.
    naive, _ = backtest(c, "latigo_break", 300, params={"use_whipsaw_filter": 0})
    degen, _ = backtest(c, "latigo_break", 300, params={"hold_seconds": 0,
                                                      "extension_r30": 0})
    assert ([t.entry_time for t in naive] == [t.entry_time for t in degen]), (
        "hold=0, extension=0 did not reproduce the naive chase")
    assert not set(t.entry_time for t in naive) & set(t.entry_time for t in lb), (
        "the whipsaw filter changed nothing: same entries as the naive chase")
    # 10c. SIZE IS EXACTLY LINEAR WHILE NOTHING GOVERNS IT. Four contracts must
    #      be four times one contract, trade for trade, commission included --
    #      any drift means a currency figure was left un-scaled, and a partly
    #      scaled trade is worse than an unscaled one because it looks right.
    #      Governed OFF here on purpose: linearity is a claim about the fill
    #      model, and a dollar threshold is exactly what makes size non-linear.
    ungov = {"daily_profit_target": 0, "daily_loss_limit": 0}
    one, _ = backtest(c, "latigo_break", 300, params={**ungov, "contracts": 1})
    four, _ = backtest(c, "latigo_break", 300, params={**ungov, "contracts": 4})
    assert len(one) == len(four), "size changed the trade set with no governor on"
    for a4, a1 in zip(four, one):
        for f in ("pnl", "mae", "mfe", "intra_mdd"):
            assert abs(getattr(a4, f) - 4 * getattr(a1, f)) < 0.01, (
                f"contracts did not scale {f}: {getattr(a4, f):.2f} vs "
                f"4 x {getattr(a1, f):.2f}")
    # 10d. THE DAILY GOVERNOR ENDS THE DAY, and it is checked on the running
    #      total rather than on the exit reason: a lockout that leaks lets a
    #      later window trade a day NinjaTrader had already closed, which is the
    #      failure that makes a PropSim day look better than a Replay day.
    #      Thresholds sized off this tape so both sides actually fire.
    gov, gm = backtest(c, "latigo_break", 300, params={
        "contracts": 4, "daily_profit_target": 3000, "daily_loss_limit": 2000})
    assert any(t.reason == "governor" for t in gov), "the governor never fired"
    day_of, run = {}, {}
    for t in gov:
        # Same definition the engine used: the day starts at the 18:00 reopen.
        k = (t.entry_time - __import__("datetime").timedelta(
            seconds=LatigoBreak.session_offset_s)).date()
        assert not day_of.get(k), (
            f"traded {t.entry_time} after {k} was already locked out")
        run[k] = run.get(k, 0.0) + t.pnl
        if run[k] >= 3000 or run[k] <= -2000:
            day_of[k] = True
    assert len(gov) < len(four), "the governor removed no trades at all"
    # 10e. A BREAKEVEN OFFSET IS IN THE TRADE'S FAVOUR. Moving the stop past the
    #      entry can only improve a `be` exit; if it does not, the offset is
    #      being applied on the wrong side, which silently costs money.
    be0 = [t for t in backtest(c, "latigo_break", 300, params={
        **ungov, "use_breakeven": 1, "breakeven_offset_ticks": 0})[0]
        if t.reason == "be"]
    be5 = [t for t in backtest(c, "latigo_break", 300, params={
        **ungov, "use_breakeven": 1, "breakeven_offset_ticks": 5})[0]
        if t.reason == "be"]
    assert be0, "breakeven never triggered on latigo_break"
    assert sum(t.pnl for t in be5) > sum(t.pnl for t in be0), (
        "a breakeven offset did not help: applied on the wrong side")
    # 10f. THE BAR IN FORMATION MUST NOT SEE ITS OWN FUTURE. Folding the forming
    #      bar into the ATR is what matches NinjaTrader, and it is also the one
    #      change here that could quietly become lookahead -- reading the bar's
    #      finished high and low instead of the part that had printed. So the
    #      test is the definition: cut the tape one tick after an entry, so the
    #      rest of that bar does not exist, and demand the SAME stop and target.
    #      An off-by-one in the slice or a previous close read off the wrong bar
    #      moves them; nothing else does.
    lbs = LatigoBreak()
    pl = {k: v.default for k, v in lbs.params.items()}
    lctx = prepare(c, 300, strategy="latigo_break")
    ei, _, lst, ltg = lbs.entries(lctx["bars"], lctx["tape"], pl)[:4]
    assert len(ei) > 2, "latigo_break emitted nothing to test for lookahead"
    k = len(ei) // 2
    e = int(ei[k])
    cut = {kk: vv[:e + 1] for kk, vv in lctx["tape"].items()}
    ei2, _, lst2, ltg2 = lbs.entries(tp.build_bars(cut, 300), cut, pl)[:4]
    hit = np.flatnonzero(ei2 == e)
    assert len(hit), f"the entry at tick {e} vanished when its bar was truncated"
    j = int(hit[0])
    assert abs(lst2[j] - lst[k]) < 1e-9 and abs(ltg2[j] - ltg[k]) < 1e-9, (
        f"ATR read the future: stop/target {lst[k]:.2f}/{ltg[k]:.2f} on the full "
        f"tape, {lst2[j]:.2f}/{ltg2[j]:.2f} with the bar cut at the entry")

    # 10g. WALL-CLOCK FLATTEN BOUNDS THE EXIT, AND ONLY WHEN ASKED. A synthetic
    #      flat session (constant price, so no bracket is ever reachable)
    #      isolates the time bound from everything else that can end a trade,
    #      so the reason is exact. sec_of_day is periodic -- the trap this
    #      guards is a searchsorted over the WHOLE tape finding day one's
    #      15:55, which for any later trade is already in the past and would
    #      close it at its own entry tick.
    day0 = (20_000 * 86400 + tp.NET_EPOCH_S) * tp.TPS   # any real day, RTH session
    sod_f = np.arange(9 * 3600 + 1800, 16 * 3600 + 1)   # 09:30:00 .. 16:00:00, 1s
    tape_f = dict(ts=day0 + sod_f.astype(np.int64) * tp.TPS,
                  px=np.full(len(sod_f), 20000.0))
    i0 = int(np.searchsorted(sod_f, 10 * 3600))
    costs_f = Costs()
    tr_off = resolve(tape_f, [i0], [1], [19000.0], [21000.0], costs_f,
                     timeout_min=600.0)[0]
    tr_on = resolve(tape_f, [i0], [1], [19000.0], [21000.0], costs_f,
                    timeout_min=600.0, flatten_hhmm=1555)[0]
    assert tr_off.reason == "close", f"default must be unchanged, got {tr_off.reason}"
    assert tr_on.reason == "flatten", f"flatten must bound the exit, got {tr_on.reason}"
    exit_s = (tr_on.exit_time.hour * 3600 + tr_on.exit_time.minute * 60
              + tr_on.exit_time.second)
    assert exit_s == 15 * 3600 + 55 * 60, f"flatten exited at {exit_s}, want 57300"
    assert tr_on.exit_time < tr_off.exit_time, "flatten must exit strictly earlier"

    #      AND AN ENTRY PAST THE CUT IS SKIPPED, NOT FILLED AND FLATTENED ON THE
    #      SAME TICK. The bound only searched inside the session, so an entry
    #      already past the cut got `flat_bound = i0 + 1`, an empty scan, and an
    #      exit on its own entry tick -- a phantom costing two slippages and a
    #      commission that also released the one-position lock immediately, so an
    #      EARLIER flatten let more signals through than a later one. Measured on
    #      the shipped drift_vwap_pullback over Jan-Mar: 1555 -> 149 trades,
    #      1500 -> 154, 1400 -> 162, with 0 / 13 / 46 zero-duration exits.
    #      Two entries, one either side of the cut, and the bound must be
    #      monotone in the only direction it can be.
    late = int(np.searchsorted(sod_f, 15 * 3600 + 58 * 60))     # past a 15:55 cut
    both = resolve(tape_f, [i0, late], [1, 1], [19000.0] * 2, [21000.0] * 2,
                   costs_f, timeout_min=600.0, flatten_hhmm=1555)
    assert len(both) == 1, f"an entry past the cut must be skipped, got {len(both)}"
    assert both[0].entry_time != both[0].exit_time, "a filled trade cannot be flat"
    assert all(t.entry_time != t.exit_time for t in
               resolve(tape_f, [i0, late], [1, 1], [19000.0] * 2, [21000.0] * 2,
                       costs_f, timeout_min=600.0, flatten_hhmm=1400)), \
        "no flatten time may book a zero-duration trade"
    counts = [len(resolve(tape_f, [i0, late], [1, 1], [19000.0] * 2, [21000.0] * 2,
                          costs_f, timeout_min=600.0, flatten_hhmm=h))
              for h in (1600, 1555, 1400, 900)]
    assert counts == sorted(counts, reverse=True), \
        f"an earlier flatten cannot admit more trades: {counts}"

    # 10h. A BAR-CLOSE MANAGER MOVES THE BRACKET, AND THE ENGINE STILL OWNS THE
    #      REFUSALS. One synthetic session carries all six: a ramp up to 10:30,
    #      a retrace THROUGH the entry to 11:00, then flat. A trailing stop has
    #      to make money on it, and every other hook has to change nothing.
    sod_h = np.arange(9 * 3600 + 1800, 16 * 3600 + 1)          # 09:30..16:00, 1s
    px_h = np.concatenate([np.linspace(20000.0, 20100.0, 3600),   # 09:30 -> 10:30
                           np.linspace(20100.0, 19950.0, 1800),   # 10:30 -> 11:00
                           np.full(len(sod_h) - 5400, 19950.0)])
    tape_h = dict(ts=day0 + sod_h.astype(np.int64) * tp.TPS, px=px_h,
                  vol=np.ones(len(sod_h), np.int32),
                  side=np.zeros(len(sod_h), np.int8))
    bars_h = tp.build_bars(tape_h, 60)
    i0h = int(np.searchsorted(sod_h, 9 * 3600 + 1860))         # 09:31, mid-bar
    free_h = Costs(commission=0.0, slippage_ticks=0.0)

    #      The default stop sits below the entry -- a long cannot open past its
    #      own stop -- and is REACHABLE on the retrace, deliberately: a stop no
    #      path ever touches makes every hook below agree for the wrong reason.
    #      A loosening manager and a refused loosening manager would then both
    #      end the session flat, and h2 would pass against a missing clamp.
    def _run(hook, tape=tape_h, bars=bars_h, stop=19980.0, target=21000.0):
        return resolve(tape, [i0h], [1], [stop], [target], free_h,
                       timeout_min=600.0, on_bar_close=hook,
                       bars=None if hook is None else bars, params={})[0]

    #      h1. THE NEUTRAL PATH IS THE OLD PATH. An IDENTITY hook and a NULL hook
    #      must both reproduce the unmanaged trade field for field. Checking
    #      `on_bar_close=None` alone would only prove that unreached code does
    #      nothing; these two prove the boundary detection, the slicing and the
    #      clamps are transparent when the arithmetic is.
    _plain = _run(None)
    _ident = _run(lambda b, eb, d, f, s, t, p: (s, t))
    _null = _run(lambda b, eb, d, f, s, t, p: None)
    assert _plain == _ident == _null, (_plain, _ident, _null)
    assert _plain.reason == "stop", (
        f"the fixture must exercise a reachable stop, got {_plain.reason}")

    #      h2. A LOOSENED STOP IS REFUSED. The hook asks for 100 points of extra
    #      room on every bar, which without the clamp walks the stop down the
    #      retrace ahead of price and turns a stop-out into a session close.
    #      Asserted BOTH ways -- same trade as the identity run, and still a
    #      stop-out -- because equality alone also holds when neither run ever
    #      reaches its stop, which is exactly how this check first passed
    #      against a deliberately broken clamp.
    _loose = _run(lambda b, eb, d, f, s, t, p: (s - 100.0, t))
    assert _loose == _ident, (_loose, _ident)
    assert _loose.reason == "stop", _loose.reason

    #      h3. A TARGET MOVED THROUGH THE MARKET FILLS AT THE MARKET. Asking for
    #      a long's target BELOW the print is a marketable limit: it must book
    #      "target" at the print itself on that very tick, not at the level.
    #      Filling at the requested level would be free money on a price that
    #      never traded.
    _thru = _run(lambda b, eb, d, f, s, t, p: (s, 0.0))
    _first_close = int(np.searchsorted(bars_h["start"], i0h + 1, "left"))
    _tick = int(bars_h["start"][_first_close])
    assert _thru.reason == "target", _thru.reason
    assert abs(_thru.exit_price - float(px_h[_tick])) < 1e-9, (
        f"a marketable target must fill at the print: {_thru.exit_price} vs {px_h[_tick]}")
    assert _thru.exit_time == tp.to_datetime(tape_h["ts"][_tick]), _thru.exit_time

    #      h4. THE HOOK CANNOT SEE PAST THE BAR IT IS HANDED. Truncating the tape
    #      one tick after the exit and rebuilding the bars must reproduce the
    #      same trade: a manager that peeked at later bars would lose them here
    #      and decide differently. This is `rlp_long`'s truncation invariant
    #      moved down into the engine, where it covers every managed strategy.
    def _trail(b, eb, d, f, s, t, p):
        return (float(b["c"][-1]) - d * 10.0, t)
    _full = _run(_trail)
    _xi = int(np.searchsorted(tape_h["ts"], tp.to_net(_full.exit_time), "left"))
    _cut = {key: v[:_xi + 1] for key, v in tape_h.items()}
    assert _run(_trail, tape=_cut, bars=tp.build_bars(_cut, 60)) == _full, "lookahead"

    #      h5. Same inputs, same trade. Two lines, and they catch any state that
    #      leaked into module scope.
    assert _run(_trail) == _full

    #      h6. AND THE POINT OF THE WHOLE THING: a trailing stop on a ramp that
    #      retraces exits by STOP, in PROFIT. This is the case invariant 6 above
    #      would reject, which is why that loop is fenced off from managed runs.
    #      The weaker invariants that do survive are asserted instead: the exit
    #      is at or below the stop the hook had placed, and the realised P&L
    #      cannot exceed the peak the trade actually reached.
    assert _full.reason == "stop", _full.reason
    assert _full.pnl > 0, f"a trailing stop must be able to win: {_full.pnl}"
    assert _full.pnl <= _full.mfe + 1e-9, (_full.pnl, _full.mfe)
    assert _full.exit_price <= 20100.0 - 10.0 + 1e-9, _full.exit_price

    print(f"selfcheck OK: ORB timeframe-invariant (${pnls[300]:,.0f} at 30s/1m/5m/15m); "
          f"MA cross varies ({ma[30]['trades']} vs {ma[900]['trades']} trades); "
          f"slippage monotonic (${a['pnl']:,.0f} -> ${b['pnl']:,.0f}); "
          f"date range {full['days']} -> {half['days']} days")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--strategy"); ap.add_argument("--contract")
    ap.add_argument("--tf", default="5m", help="bar size: 30s, 2m, 15m (bare "
                                               "numbers are minutes)")
    ap.add_argument("--start"); ap.add_argument("--end")
    ap.add_argument("--slippage", type=float, default=2.0)
    ap.add_argument("--sweep-tf", action="store_true",
                    help="run 30s/1m/3m/5m/15m on identical ticks")
    ap.add_argument("--selfcheck", action="store_true")
    args = ap.parse_args()

    # Your own strategies count as strategies everywhere, not only in the UI.
    try:
        import plugins
        plugins.register_all()
    except Exception:
        pass

    if args.selfcheck:
        return selfcheck()

    if args.list or not args.strategy:
        print(f"{'name':<16}{'ticks?':>7}   parameters")
        for n, S in LIBRARY.items():
            print(f"{n:<16}{('yes' if S.uses_ticks else '-'):>7}   "
                  + ", ".join(f"{k}={v.default:g}" for k, v in S.params.items()))
        print(f"\ncached contracts: {', '.join(tp.cached_contracts()) or 'none'}")
        return

    costs = Costs(slippage_ticks=args.slippage)
    tfs = [30, 60, 180, 300, 900] if args.sweep_tf else [tp.tf_secs(args.tf)]
    print(f"{'tf':>5}{'bars':>9}{'signals':>9}{'trades':>8}{'/day':>7}"
          f"{'P&L':>12}{'WR':>7}{'t(daily)':>10}")
    for tf in tfs:
        tr, meta = backtest(args.contract, args.strategy, tf,
                            args.start, args.end, costs=costs)
        s = summarise(tr, meta)
        print(f"{tp.tf_label(tf):>5}{s['bars']:>9,}{s['signals']:>9,}{s['trades']:>8,}"
              f"{s['per_day']:>7.1f}{s['pnl']:>12,.0f}{s['wr']:>7.1%}"
              f"{s['t_daily']:>10.2f}")
    print(f"\n{meta['contract']} {meta['start']}..{meta['end']} "
          f"({meta['days']} days), slippage {args.slippage} ticks/side")


if __name__ == "__main__":
    main()
