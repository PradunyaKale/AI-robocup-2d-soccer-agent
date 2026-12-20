import math
import random
import time
from pyrusgeom.geom_2d import Vector2D
from src.student.interface import StarterAgent, Action, Tools, note

# Monte Carlo decision making.
#
# On the ball: every candidate action (shots, passes, through balls, long
# balls, dribbles, hold) is a bandit arm.  Each arm is evaluated by sampled
# rollouts of a light-weight physical model: the ball follows the server's
# decay law, every player (both teams) races for it with a randomly drawn
# reaction delay, speed and reach, and the rollout ends when someone gains
# control, the ball leaves the pitch or a goal is scored.  The terminal
# state is scored with a value function in "goal probability" units.  The
# rollout budget is shared among the arms by successive halving, so most
# samples go to the promising actions, and the search stops when the
# per-decision time allowance (derived from the match budget) runs out.
#
# Off the ball: every player computes the same deterministic team plan
# (who chases, who presses, who covers, who marks or supports) from the
# shared full state, so the team coordinates without communication.

PLAYER_DECAY = 0.4
INERTIA = 1.0 / (1.0 - PLAYER_DECAY) - 0.1

# cumulative distance covered by a player dashing from rest
_CUM = [0.0]
_s = 0.0
for _i in range(80):
    _s = _s * PLAYER_DECAY + 0.6
    _CUM.append(_CUM[-1] + _s)
del _s, _i
_CUM_N = len(_CUM) - 1


def _dash_n(d):
    if d <= 0.0:
        return 0
    if d > _CUM[6]:
        return 6 + int(math.ceil((d - _CUM[6]) / 0.999))
    n = 1
    while _CUM[n] < d:
        n += 1
    return n


def _xy(p):
    return (float(p.x()), float(p.y()))


def _dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _norm_deg(a):
    return (a + 180.0) % 360.0 - 180.0


class Agent1(StarterAgent):
    TOP_K = 18            # arms kept after the cheap first round
    MAX_ALLOC_MS = 300.0  # hard cap for one on-ball decision
    MIN_ALLOC_MS = 6.0
    RESERVE_MS = 2500.0
    EXPOSE = 0.25
    TACKLE_THR = 0.75
    TACKLE_THR_BOX = 0.5
    PRESS_R = 7.0
    STICKY = 2.5          # cycles of travel a player may keep his old role for

    def __init__(self):
        super().__init__()
        self._rng = random.Random(20261103)
        self._ctx_cycle = -1
        self._ctx = None
        self._sp_ready = False
        self._off_ms = 2.0
        self._plan = None          # (cycle, kind, target) of last on-ball choice
        self._hold_streak = 0
        self._last_hold = -10
        self._prev_slots = {}      # unum -> slot key from last cycle's plan
        self._slot_of = {}

    # ================================================================ setup
    def _setup(self, agent):
        if self._sp_ready:
            return
        sp = agent.server_params

        def g(name, default):
            try:
                v = float(getattr(sp, name))
                return v if v > 0 else default
            except Exception:
                return default

        self.HL = g("pitch_half_length", 52.5)
        self.HW = g("pitch_half_width", 34.0)
        self.GH = g("goal_width", 14.02) / 2.0
        self.bdecay = g("ball_decay", 0.94)
        self.bmax = g("ball_speed_max", 3.0)
        self.kickable = (g("kickable_margin", 0.7) + g("player_size", 0.3)
                         + g("ball_size", 0.085))
        self.catch = g("catchable_area", 1.2)
        self.accel_max = g("ball_accel_max", 2.7)
        self.max_power = g("max_power", 100.0)
        self.stamina_max = g("stamina_max", 8000.0)
        self.PA_X = self.HL - g("penalty_area_length", 16.5)
        self.PA_Y = g("penalty_area_half_width", 20.16)
        self._sp_ready = True

    # ========================================================== snapshot
    def _snapshot(self, agent):
        """Players as tuples:
        (x, y, bdx, by, reach, goalie, unum, offside, team, delay, raw_x, raw_y)
        x, y are inertia-projected positions, team 0 = us, 1 = them."""
        wm = agent.wm
        if self._ctx_cycle == wm.cycle and self._ctx is not None:
            return self._ctx
        self._setup(agent)
        HL = self.HL
        try:
            off_x = float(wm.offside_line_x)
        except Exception:
            off_x = HL
        ball = _xy(wm.ball.position)
        off_x = max(off_x, ball[0], 0.0)
        mates, opps = [], []
        me = wm.self
        selfp = self._ptuple(me, 0, off_x, wm.self.uniform_number)
        for t in wm.teammates:
            if t.uniform_number <= 0:
                continue
            mates.append(self._ptuple(t, 0, off_x, t.uniform_number))
        for o in wm.opponents:
            if o.uniform_number <= 0:
                continue
            opps.append(self._ptuple(o, 1, off_x, o.uniform_number))
        ctx = {
            "ball": ball,
            "bvel": _xy(wm.ball.velocity),
            "self": selfp,
            "mates": mates,
            "opps": opps,
            "off_x": off_x,
        }
        self._ctx_cycle = wm.cycle
        self._ctx = ctx
        return ctx

    def _ptuple(self, p, team, off_x, unum):
        x, y = _xy(p.position)
        vx, vy = _xy(p.velocity)
        try:
            body = math.radians(float(p.body_direction))
        except Exception:
            body = 0.0
        goalie = bool(p.is_goalie)
        reach = self.kickable
        offside = 1 if (team == 0 and x > off_x + 0.3 and x > 0.0) else 0
        delay = 0
        try:
            if p.is_tackling:
                delay = 3
        except Exception:
            pass
        return (x + vx * INERTIA, y + vy * INERTIA, math.cos(body),
                math.sin(body), reach, goalie, unum, offside, team, delay,
                x, y)

    # ======================================================= value model
    def _shotq(self, x, y):
        dx = self.HL - x
        if dx < 0.5:
            dx = 0.5
        gh = self.GH
        a = abs(math.atan2(gh - y, dx) - math.atan2(-gh - y, dx))
        d = math.hypot(dx, y)
        return min(1.0, a / 0.9) * math.exp(-max(0.0, d - 9.0) / 8.0)

    def _base(self, x, y):
        pr = (x + self.HL) / (2.0 * self.HL)
        return 0.03 + 0.30 * pr * pr + 0.35 * self._shotq(x, y)

    # value of us controlling the ball at (x, y): our threat minus the
    # exposure of losing it there
    def _vown(self, x, y):
        return self._base(x, y) - self.EXPOSE * self._base(-x, y)

    def _vopp(self, x, y):
        return self._base(-x, y) - self.EXPOSE * self._base(x, y)

    # ======================================================== reach model
    @staticmethod
    def _need(pl, x, y, rr, sf, delay):
        """Cycles player tuple `pl` needs to get within rr of (x, y)."""
        dx = x - pl[0]
        dy = y - pl[1]
        full = math.sqrt(dx * dx + dy * dy)
        d = full - rr
        if d <= 0.0:
            return delay
        dot = pl[2] * dx + pl[3] * dy
        turn = 0 if dot >= 0.8 * full else (1 if dot > -0.3 * full else 2)
        return delay + turn + _dash_n(d / sf)

    def _ball_reach(self, pl, ball, bvel, max_t=40):
        """Deterministic interception time of a player for the moving ball."""
        x, y = ball
        vx, vy = bvel
        dec = self.bdecay
        rr = pl[4]
        if pl[5] and pl[8] == 1 and x > self.PA_X and abs(y) < self.PA_Y:
            rr = self.catch + 0.2
        for t in range(0, max_t):
            if t > 0:
                x += vx
                y += vy
                vx *= dec
                vy *= dec
            if self._need(pl, x, y, rr, 1.0, pl[9]) <= t:
                return t, (x, y)
        return max_t, (x, y)

    # =========================================================== rollouts
    def _sample_params(self, players, rnd, noisy):
        prm = []
        if not noisy:
            for pl in players:
                rr = pl[4]
                if pl[8] == 1:
                    rr += 0.2
                prm.append((pl[9], 1.0, rr))
            return prm
        rand = rnd.random
        for pl in players:
            if pl[8] == 1:
                delay = pl[9] + (0 if rand() < 0.5 else 1)
                sf = 0.9 + 0.15 * rand()
                rr = pl[4] + 0.4 * rand()
            else:
                delay = pl[9] + (0 if rand() < 0.5 else 1)
                sf = 0.88 + 0.15 * rand()
                rr = pl[4] - 0.1
            prm.append((delay, sf, rr))
        return prm

    def _sim_kick(self, bx, by, vx, vy, kd, T, players, rnd, noisy):
        """One rollout of a kicked ball. Returns the terminal value."""
        if noisy:
            ang = rnd.gauss(0.0, 0.025)
            sp = 1.0 + rnd.gauss(0.0, 0.03)
            c, s = math.cos(ang), math.sin(ang)
            vx, vy = (vx * c - vy * s) * sp, (vx * s + vy * c) * sp
        prm = self._sample_params(players, rnd, noisy)
        dec = self.bdecay
        HL, HW = self.HL, self.HW
        PA_X, PA_Y = self.PA_X, self.PA_Y
        catch = self.catch
        cum = _CUM
        n = len(players)
        sqrt = math.sqrt
        x, y = bx, by
        for t in range(1, T + 1):
            px, py = x, y
            x += vx
            y += vy
            vx *= dec
            vy *= dec
            if x > HL or x < -HL or y > HW or y < -HW:
                return self._eval_out(px, py, x, y)
            avail = t + kd
            best = -1
            bslack = -1.0
            for i in range(n):
                pl = players[i]
                delay, sf, rr = prm[i]
                k = avail - delay
                if k < 0:
                    continue
                if pl[5] and pl[8] == 1 and x > PA_X and y < PA_Y and y > -PA_Y:
                    rr = catch + 0.15 + (rr - pl[4])
                dx = x - pl[0]
                dy = y - pl[1]
                full = sqrt(dx * dx + dy * dy)
                d = full - rr
                if d > 0.0:
                    if k > _CUM_N:
                        k = _CUM_N
                    if d > sf * cum[k]:
                        continue
                    dot = pl[2] * dx + pl[3] * dy
                    if dot < 0.8 * full:
                        k -= 1 if dot > -0.3 * full else 2
                        if k < 0 or d > sf * cum[k]:
                            continue
                    slack = k - _dash_n(d / sf)
                else:
                    slack = k
                if pl[8] == 1:
                    slack -= 0.01  # ties go to the opponent
                if slack > bslack:
                    best, bslack = i, slack
            if best >= 0:
                return self._eval_recv(players[best], x, y, t, players, prm)
            if vx * vx + vy * vy < 0.0025:
                break
        # nobody controlled it inside the horizon: race to the resting ball
        bt, bi = 1e9, -1
        for i in range(n):
            delay, sf, rr = prm[i]
            nd = self._need(players[i], x, y, rr, sf, delay)
            if players[i][8] == 1:
                nd += 0.01
            if nd < bt:
                bt, bi = nd, i
        if bi < 0:
            return 0.0
        return self._eval_recv(players[bi], x, y, T + bt, players, prm)

    def _eval_out(self, px, py, x, y):
        HL, HW, GH = self.HL, self.HW, self.GH
        if x > HL or x < -HL:
            lx = HL if x > HL else -HL
            fr = (lx - px) / (x - px) if x != px else 0.0
            yc = py + (y - py) * fr
            if abs(yc) <= HW:
                if x > HL:
                    return 1.0 if abs(yc) < GH - 0.15 else -0.02
                return -1.0 if abs(yc) < GH else -0.15
        cx = max(-HL, min(HL, x))
        return -0.5 * self._vopp(cx, max(-HW, min(HW, y))) - 0.01

    def _eval_recv(self, pl, x, y, t, players, prm):
        if pl[8] == 1:
            if pl[5]:
                return -0.03
            return -self._vopp(x, y)
        if pl[5]:
            if x < -self.PA_X and abs(y) < self.PA_Y:
                return -0.3
            return 0.0
        if pl[7]:
            return -0.8 * self._vopp(x, y) - 0.01
        gap = 9.0
        for i in range(len(players)):
            o = players[i]
            if o[8] != 1 or o[5]:
                continue
            delay, sf, rr = prm[i]
            g = self._need(o, x, y, rr, sf, delay) - t
            if g < gap:
                gap = g
        pk = 0.7 + 0.075 * gap
        if pk > 1.0:
            pk = 1.0
        elif pk < 0.4:
            pk = 0.4
        return pk * self._vown(x, y) - (1.0 - pk) * self._vopp(x, y) - 0.0008 * t

    def _sim_dribble(self, me, bx, by, ux, uy, L, opps, rnd, noisy):
        turn = 0 if (me[2] * ux + me[3] * uy) > 0.77 else 1
        spd = 0.6 + 0.2 * rnd.random() if noisy else 0.7
        steps = turn + int(math.ceil(L / spd))
        if noisy:
            prm = []
            for o in opps:
                prm.append((o[9] + (0 if rnd.random() < 0.6 else 1),
                            0.9 + 0.16 * rnd.random(),
                            o[4] + 0.15 + 0.45 * rnd.random()))
        else:
            prm = [(o[9], 1.0, o[4] + 0.35) for o in opps]
        need = self._need
        for t in range(1, steps + 1):
            s = spd * (t - turn)
            if s < 0.0:
                s = 0.0
            if s > L:
                s = L
            s += 0.5
            x = bx + ux * s
            y = by + uy * s
            for i in range(len(opps)):
                o = opps[i]
                if o[5] and not (x > self.PA_X and abs(y) < self.PA_Y):
                    continue
                delay, sf, rr = prm[i]
                if need(o, x, y, rr, sf, delay) <= t:
                    return -0.8 * self._vopp(x, y) + 0.1 * self._vown(x, y)
        x = bx + ux * (L + 0.5)
        y = by + uy * (L + 0.5)
        gap = 9.0
        for i in range(len(opps)):
            o = opps[i]
            if o[5]:
                continue
            delay, sf, rr = prm[i]
            g = need(o, x, y, rr - 0.3, sf, delay) - steps
            if g < gap:
                gap = g
        pk = min(1.0, max(0.4, 0.7 + 0.075 * gap))
        return pk * self._vown(x, y) - (1.0 - pk) * self._vopp(x, y) - 0.0008 * steps

    def _sim_hold(self, bx, by, opps, rnd, noisy):
        need = self._need
        for o in opps:
            if o[5]:
                continue
            if noisy:
                d, sf, rr = (o[9] + (0 if rnd.random() < 0.6 else 1),
                             0.9 + 0.16 * rnd.random(),
                             o[4] + 0.4 + 0.5 * rnd.random())
            else:
                d, sf, rr = o[9], 1.0, o[4] + 0.6
            if need(o, bx, by, rr, sf, d) <= 2:
                return -0.75 * self._vopp(bx, by) + 0.15 * self._vown(bx, by)
        return self._vown(bx, by) - 0.004 - 0.006 * self._hold_streak

    # ===================================================== kick helpers
    def _one_step_speed(self, agent, ang):
        """Max ball speed reachable in one kick towards angle `ang` (rad)."""
        wm = agent.wm
        try:
            krate = float(wm.self.kick_rate)
        except Exception:
            krate = 0.0
        a = min(self.max_power * krate, self.accel_max)
        bvx, bvy = _xy(wm.ball.velocity)
        ux, uy = math.cos(ang), math.sin(ang)
        along = bvx * ux + bvy * uy
        px, py = bvx - along * ux, bvy - along * uy
        perp2 = px * px + py * py
        if perp2 > a * a:
            return 0.0
        return min(self.bmax, along + math.sqrt(a * a - perp2))

    def _steps_for(self, dist, speed):
        dec = self.bdecay
        r = 1.0 - dist * (1.0 - dec) / speed
        if r <= 0.0:
            return None
        return max(1, int(math.ceil(math.log(r) / math.log(dec) - 1e-9)))

    # ============================================================ on ball
    def on_ball(self, agent) -> None:
        try:
            self._on_ball(agent)
        except Exception as e:
            note(agent, "ERR_on", e=repr(e)[:80])
            super().on_ball(agent)

    def _alloc_ms(self, agent):
        try:
            rem = float(agent.budget.remaining_ms)
            dec = float(agent.budget.decision_remaining_ms)
        except Exception:
            return 40.0
        left = max(120.0, 1650.0 - float(agent.wm.cycle))
        spare = rem - self.RESERVE_MS - left * self._off_ms * 1.2
        per = spare / (0.12 * left + 8.0)
        per = max(self.MIN_ALLOC_MS, min(self.MAX_ALLOC_MS, per))
        per = min(per, dec - 300.0)
        if rem < self.RESERVE_MS:
            per = min(per, 3.0)
        return per

    def _on_ball(self, agent):
        t0 = time.perf_counter()
        alloc = self._alloc_ms(agent)
        deadline = t0 + max(alloc, 1.0) / 1000.0
        wm = agent.wm
        ctx = self._snapshot(agent)
        ball = ctx["ball"]
        bx, by = ball
        me = ctx["self"]
        mates = ctx["mates"]
        opps = ctx["opps"]
        field_opps = [o for o in opps if not o[5]]
        HL, HW, GH = self.HL, self.HW, self.GH
        dec = self.bdecay
        rnd = self._rng
        players = mates + opps        # kicker excluded: he cannot receive his own pass
        cycle = wm.cycle
        if cycle - self._last_hold > 2:
            self._hold_streak = 0

        arms = []   # [kind, payload, sim-args, sum, count]

        def add_kick(kind, target, speed, kd, act):
            dx, dy = target[0] - bx, target[1] - by
            d = math.hypot(dx, dy)
            if d < 1e-6:
                return
            ux, uy = dx / d, dy / d
            # horizon: until the ball is slow or well past the target
            n = self._steps_for(d, speed)
            T = 30 if n is None else min(30, n + 8)
            arms.append([kind, (target, act),
                         (bx, by, ux * speed, uy * speed, kd, T), 0.0, 0])

        # ---- shots ------------------------------------------------------
        gd = math.hypot(HL - bx, by)
        if gd < 32.0:
            post = GH - 0.6
            for i in range(9):
                ty = -post + 2.0 * post * i / 8.0
                tgt = (HL + 0.5, ty)
                ang = math.atan2(ty - by, HL - bx)
                v1 = self._one_step_speed(agent, ang)
                if v1 >= 1.6:
                    add_kick("shoot", tgt, v1, 0, ("one",))
                if v1 < 2.6:
                    add_kick("shoot", tgt, self.bmax, 1 if v1 >= 1.4 else 2,
                             ("smart", 1))

        # ---- passes (direct, lead and through) --------------------------
        for m in mates:
            if m[5] or m[7]:
                continue
            mx, my = m[10], m[11]
            tgts = [(m[0], m[1])]
            for r in (3.5, 7.0):
                for k in range(8):
                    a = math.radians(45.0 * k)
                    tgts.append((m[0] + r * math.cos(a), m[1] + r * math.sin(a)))
            for r in (11.0,):
                for a_deg in (-30.0, 0.0, 30.0):
                    a = math.radians(a_deg)
                    tgts.append((m[0] + r * math.cos(a), m[1] + r * math.sin(a)))
            for tg in tgts:
                if abs(tg[0]) > HL - 1.5 or abs(tg[1]) > HW - 1.5:
                    continue
                d = math.hypot(tg[0] - bx, tg[1] - by)
                if d < 3.0 or d > 42.0:
                    continue
                ang = math.atan2(tg[1] - by, tg[0] - bx)
                v1 = self._one_step_speed(agent, ang)
                nr = self._need(m, tg[0], tg[1], m[4] - 0.2, 1.0, 0)
                speeds = set()
                n_fast = self._steps_for(d, self.bmax)
                if n_fast is None:
                    continue
                for nb in (max(n_fast, nr), max(n_fast, nr + 2)):
                    s = d * (1.0 - dec) / (1.0 - dec ** nb)
                    s = min(self.bmax, s)
                    if s < 1.0:
                        s = 1.0
                        nb2 = self._steps_for(d, s)
                        if nb2 is None:
                            continue
                        nb = nb2
                    speeds.add((round(s, 2), nb))
                for s, nb in speeds:
                    kd = 0 if s <= v1 + 0.05 else (1 if s <= 2.4 else 2)
                    add_kick("pass", tg, s, kd, ("pass", nb, m[6]))

        # ---- long balls into space -------------------------------------
        for a_deg in (-60.0, -35.0, -15.0, 0.0, 15.0, 35.0, 60.0):
            a = math.radians(a_deg)
            for L in (20.0, 30.0):
                tg = (bx + L * math.cos(a), by + L * math.sin(a))
                if abs(tg[0]) > HL - 2.0 or abs(tg[1]) > HW - 2.0:
                    continue
                n = self._steps_for(L, self.bmax)
                if n is None:
                    continue
                add_kick("long", tg, self.bmax, 1, ("pass", n, 0))

        # ---- dribbles ---------------------------------------------------
        goal_ang = math.atan2(-by, HL - bx)
        drib = []
        for k in range(12):
            a = goal_ang + math.radians(30.0 * k)
            ux, uy = math.cos(a), math.sin(a)
            for L in (3.0, 6.0):
                ex, ey = bx + ux * L, by + uy * L
                if abs(ex) > HL - 1.5 or abs(ey) > HW - 1.5:
                    continue
                arms.append(["dribble", ((ex, ey), None),
                             (ux, uy, L), 0.0, 0])

        arms.append(["hold", (None, None), None, 0.0, 0])

        # previous plan (multi-touch kicks must be followed through)
        plan = self._plan
        plan_ok = plan is not None and cycle - plan[0] <= 2

        def run(arm, noisy):
            kind = arm[0]
            if kind == "dribble":
                ux, uy, L = arm[2]
                v = self._sim_dribble(me, bx, by, ux, uy, L, opps, rnd, noisy)
            elif kind == "hold":
                v = self._sim_hold(bx, by, opps, rnd, noisy)
            else:
                a = arm[2]
                v = self._sim_kick(a[0], a[1], a[2], a[3], a[4], a[5],
                                   players, rnd, noisy)
            arm[3] += v
            arm[4] += 1

        # round 0: one noise-free rollout each (cheap screening)
        for arm in arms:
            run(arm, False)
            if plan_ok and arm[1][0] is not None and plan[1] == arm[0] \
                    and _dist(arm[1][0], plan[2]) < 1.5:
                arm[3] += 0.03

        def mean(arm):
            return arm[3] / arm[4]

        arms.sort(key=mean, reverse=True)
        live = arms[:self.TOP_K]
        # successive halving with noisy rollouts until time runs out
        per = 4
        while len(live) > 1 and time.perf_counter() < deadline:
            stop = False
            for arm in live:
                for _ in range(per):
                    run(arm, True)
                if time.perf_counter() >= deadline:
                    stop = True
                    break
            if stop:
                break
            live.sort(key=mean, reverse=True)
            if len(live) > 3:
                live = live[:max(3, (len(live) + 1) // 2)]
            per = min(per * 2, 32)
        top_n = max(a[4] for a in live)
        pool = [a for a in live if a[4] * 2 >= top_n] or live
        best = max(pool, key=mean)
        self._execute(agent, best, mean(best), cycle)

    def _execute(self, agent, arm, value, cycle):
        kind = arm[0]
        tgt, act = arm[1]
        note(agent, kind, v=round(value, 3), n=arm[4])
        if kind == "hold":
            self._hold_streak += 1
            self._last_hold = cycle
            self._plan = None
            Action.hold(agent)
            return
        if kind == "dribble":
            self._plan = (cycle, kind, tgt)
            Action.dribble(agent, Vector2D(tgt[0], tgt[1]))
            return
        self._plan = (cycle, kind, tgt)
        if act[0] == "one":
            Action.kick_one_step(agent, Vector2D(tgt[0], tgt[1]))
        elif act[0] == "smart":
            Action.kick(agent, Vector2D(tgt[0], tgt[1]), 1)
        else:
            Action.kick(agent, Vector2D(tgt[0], tgt[1]), int(act[1]),
                        accept_late=2)
            Action.clear(agent)

    # =========================================================== off ball
    def off_ball(self, agent) -> None:
        t0 = time.perf_counter()
        try:
            self._off_ball(agent)
        except Exception as e:
            note(agent, "ERR_off", e=repr(e)[:80])
            super().off_ball(agent)
        dt = (time.perf_counter() - t0) * 1000.0
        self._off_ms = 0.97 * self._off_ms + 0.03 * dt

    def _team_plan(self, agent):
        """Deterministic team plan, identical for every teammate."""
        ctx = self._snapshot(agent)
        if "plan" in ctx:
            return ctx
        wm = agent.wm
        ball, bvel = ctx["ball"], ctx["bvel"]
        ours = [ctx["self"]] + ctx["mates"]
        field = sorted([p for p in ours if not p[5]], key=lambda p: p[6])
        opps = ctx["opps"]
        HL = self.HL
        reach = {}
        for p in field:
            reach[p[6]] = self._ball_reach(p, ball, bvel)
        goalie_t = min((self._ball_reach(p, ball, bvel)[0]
                        for p in ours if p[5]), default=99)
        opp_r = [(self._ball_reach(o, ball, bvel), o) for o in opps]
        opp_best = min(opp_r, key=lambda r: (r[0][0], r[1][6]), default=None)
        ot = opp_best[0][0] if opp_best else 99
        chaser = min(field, key=lambda p: (reach[p[6]][0], p[6]), default=None)
        mt = reach[chaser[6]][0] if chaser else 99
        mate_kick = bool(wm.kickable_teammate_existance) or bool(wm.self.is_kickable)
        opp_kick = bool(wm.kickable_opponent_existance)

        if mate_kick:
            mode = "attack"
        elif opp_kick:
            mode = "defend"
        elif min(mt, goalie_t) < ot:
            mode = "attack"
        elif mt <= ot:
            mode = "contest"
        else:
            mode = "defend"
        roles = {}
        targets = {}
        rest = list(field)
        holder = None
        if mate_kick:
            holder = min(ours, key=lambda p: math.hypot(p[10] - ball[0],
                                                        p[11] - ball[1]))
            rest = [p for p in rest if p[6] != holder[6]]
        elif chaser is not None and mode in ("attack", "contest"):
            roles[chaser[6]] = "chase"
            rest = [p for p in rest if p[6] != chaser[6]]

        if mode == "defend":
            H = ball if opp_kick else opp_best[0][1]
            hold_opp = opp_best[1] if opp_best else None
            self._defend_roles(ctx, rest, H, hold_opp, roles, targets, mt, ot)
        else:
            cb = reach[chaser[6]][1] if (chaser and not mate_kick) else ball
            self._attack_roles(ctx, rest, cb, roles, targets)
        ctx["plan"] = (mode, roles, targets, mt, ot)
        self._prev_slots = dict(self._slot_of)
        self._slot_of = {}
        return ctx

    def _assign(self, players, slots):
        """Min-cost assignment of players to slot targets (exhaustive, n<=4).
        slots: list of (name, (x, y), weight)."""
        best, best_c = None, 1e18
        n = len(players)
        slots = slots[:n]
        m = len(slots)
        if m == 0:
            return {}

        def perms(seq, r):
            if r == 0:
                yield ()
                return
            for i in range(len(seq)):
                for rest in perms(seq[:i] + seq[i + 1:], r - 1):
                    yield (seq[i],) + rest

        prev = self._prev_slots
        idx = list(range(n))
        for pm in perms(idx, m):
            c = 0.0
            for j, i in enumerate(pm):
                p = players[i]
                name, tg, w = slots[j]
                c += w * self._need(p, tg[0], tg[1], 0.5, 1.0, 0)
                if prev.get(p[6]) == name:
                    c -= self.STICKY * w
                if c >= best_c:
                    break
            if c < best_c:
                best_c, best = c, pm
        out = {}
        for j, i in enumerate(best):
            out[players[i][6]] = slots[j]
        return out

    def _defend_roles(self, ctx, rest, H, hold_opp, roles, targets, mt, ot):
        HL = self.HL
        gx, gy = -HL, 0.0
        hx, hy = H
        dgx, dgy = gx - hx, gy - hy
        dg = math.hypot(dgx, dgy) or 1.0
        ux, uy = dgx / dg, dgy / dg
        press = (hx + ux * 1.3, hy + uy * 1.3)
        cover_d = min(8.0, max(3.0, 0.4 * dg))
        cover = (hx + ux * cover_d, hy + uy * cover_d)
        slots = [("press", press, 2.0), ("cover", cover, 1.2)]
        hold_u = hold_opp[6] if hold_opp else -1
        threats = [o for o in ctx["opps"] if not o[5] and o[6] != hold_u]
        threats.sort(key=lambda o: (-self._vopp(o[10], o[11]), o[6]))
        for o in threats:
            ox, oy = o[10], o[11]
            tgx, tgy = gx - ox, gy - oy
            tl = math.hypot(tgx, tgy) or 1.0
            bxv, byv = hx - ox, hy - oy
            bl = math.hypot(bxv, byv) or 1.0
            vx = 0.6 * tgx / tl + 0.4 * bxv / bl
            vy = 0.6 * tgy / tl + 0.4 * byv / bl
            vl = math.hypot(vx, vy) or 1.0
            dd = 1.8 if ox < -20.0 else 3.0
            slots.append((("mark", o[6]), (ox + vx / vl * dd, oy + vy / vl * dd), 1.0))
        # if few threats, extra players guard the box
        slots.append((("zone", 1), (-HL + 11.0, max(-6.0, min(6.0, hy * 0.3))), 0.6))
        slots.append((("zone", 2), (-HL + 16.0, max(-10.0, min(10.0, hy * 0.5))), 0.6))
        asg = self._assign(rest, slots)
        for u, (name, tg, w) in asg.items():
            self._slot_of[u] = name
            roles[u] = name if isinstance(name, str) else name[0]
            targets[u] = tg

    def _attack_roles(self, ctx, rest, ball, roles, targets):
        """One player stays back against their furthest-forward attacker,
        the rest pick support spots that maximise a pass-value score."""
        HL, HW = self.HL, self.HW
        bx, by = ball
        if not rest:
            return
        fwd = [o for o in ctx["opps"] if not o[5]]
        if fwd:
            f = min(fwd, key=lambda o: (o[10], o[6]))
            rx = min(bx - 18.0, f[10] - 5.0)
            rx = max(-HL + 12.0, rx)
            ry = 0.6 * f[11]
        else:
            rx, ry = max(-HL + 14.0, bx - 20.0), 0.0
        prev = self._prev_slots
        rest_sorted = sorted(rest, key=lambda p: (
            self._need(p, rx, ry, 0.5, 1.0, 0)
            - (self.STICKY if prev.get(p[6]) == "rest" else 0.0), p[6]))
        if len(rest) >= 2 or bx > -10.0:
            r = rest_sorted[0]
            roles[r[6]] = "rest"
            self._slot_of[r[6]] = "rest"
            targets[r[6]] = (rx, ry)
            sup = [p for p in rest if p[6] != r[6]]
        else:
            sup = list(rest)
        chosen = []
        for p in sorted(sup, key=lambda q: q[6]):
            tg = self._support_spot(ctx, p, ball, chosen)
            chosen.append(tg)
            roles[p[6]] = "support"
            targets[p[6]] = tg

    def _support_spot(self, ctx, p, ball, chosen):
        HL, HW = self.HL, self.HW
        bx, by = ball
        off_x = ctx["off_x"]
        opps = ctx["opps"]
        px, py = p[10], p[11]
        xs = [bx - 6.0, bx + 2.0, bx + 10.0, bx + 18.0, off_x - 1.2]
        ys = (-26.0, -18.0, -10.0, -3.5, 3.5, 10.0, 18.0, 26.0)
        cands = [(px, py)]
        for cx in xs:
            cx = min(cx, off_x - 1.0, HL - 4.0)
            if cx < -HL + 10.0:
                continue
            for cy in ys:
                cands.append((cx, cy))
        best, bs = (px, py), -1e18
        dec = self.bdecay
        for c in cands:
            cx, cy = c
            if abs(cx) > HL - 3.0 or abs(cy) > HW - 3.0:
                continue
            if cx > off_x - 0.8:
                continue
            s = 2.5 * self._vown(cx, cy)
            d = math.hypot(cx - bx, cy - by)
            if d < 8.0:
                s -= 0.04 * (8.0 - d)
            if d > 28.0:
                s -= 0.015 * (d - 28.0)
            # pass safety from the ball to this spot
            nb = self._steps_for(d, 2.6) if d > 0.1 else 1
            if nb is None:
                nb = 25
            ux = (cx - bx) / (d or 1.0)
            uy = (cy - by) / (d or 1.0)
            margin = 9.0
            spd = 2.6
            x, y = bx, by
            for k in range(1, nb + 1):
                x += ux * spd
                y += uy * spd
                spd *= dec
                if k % 2 and k != nb:
                    continue
                for o in opps:
                    g = self._need(o, x, y, o[4] + 0.3, 1.0, 0) - k
                    if g < margin:
                        margin = g
            s += 0.05 * max(-4.0, min(4.0, margin))
            near = min((math.hypot(o[10] - cx, o[11] - cy) for o in opps if not o[5]),
                       default=10.0)
            s += 0.01 * min(near, 8.0)
            if cx > off_x - 4.0:
                s += 0.03
            for q in chosen:
                dq = math.hypot(q[0] - cx, q[1] - cy)
                if dq < 12.0:
                    s -= 0.03 * (12.0 - dq)
            s -= 0.004 * self._need(p, cx, cy, 0.5, 1.0, 0)
            if s > bs:
                bs, best = s, c
        return best

    def _power(self, agent, urgent):
        """Dash power that keeps stamina above the level where the server
        starts cutting effort and (permanently) recovery."""
        st = float(agent.wm.self.stamina) / self.stamina_max
        if urgent:
            return 100.0 if st > 0.4 else (65.0 if st > 0.3 else 40.0)
        if st > 0.8:
            return 100.0
        if st > 0.6:
            return 75.0
        return 50.0 if st > 0.42 else 35.0

    def _try_tackle(self, agent, ctx, mode):
        wm = agent.wm
        try:
            prob = float(wm.self.tackle_probability)
        except Exception:
            return False
        if prob <= 0.0:
            return False
        mt, ot = ctx["plan"][3], ctx["plan"][4]
        if not wm.kickable_opponent_existance and not (ot < mt and ot <= 2):
            return False
        bx = ctx["ball"][0]
        thr = self.TACKLE_THR
        if bx < -self.HL + 30.0:
            thr = self.TACKLE_THR_BOX
        if prob < thr:
            return False
        me = ctx["self"]
        body = math.degrees(math.atan2(me[3], me[2]))
        ball = ctx["ball"]
        best_dir, best_s = 0.0, -1e9
        for gx, gy in ((self.HL, 0.0), (self.HL, -20.0), (self.HL, 20.0),
                       (ball[0], -self.HW), (ball[0], self.HW)):
            ang = math.degrees(math.atan2(gy - ball[1], gx - ball[0]))
            rel = _norm_deg(ang - body)
            if abs(rel) > 100.0:
                continue
            s = math.cos(math.radians(rel)) + 0.3 * (gx == self.HL)
            if s > best_s:
                best_s, best_dir = s, rel
        if best_s < -1e8:
            return False
        note(agent, "tackle", p=round(prob, 2))
        Action.tackle(agent, best_dir)
        return True

    def _off_ball(self, agent):
        ctx = self._team_plan(agent)
        mode, roles, targets, mt, ot = ctx["plan"]
        me = ctx["self"]
        u = me[6]
        role = roles.get(u)
        if mode != "attack" and self._try_tackle(agent, ctx, mode):
            return
        if role == "chase":
            note(agent, "chase", m=mode)
            Action.intercept(agent)
            return
        tg = targets.get(u)
        if role == "press":
            ball = ctx["ball"]
            myt = self._ball_reach(me, ball, ctx["bvel"])[0]
            if not agent.wm.kickable_opponent_existance and myt <= ot + 1:
                note(agent, "press_int")
                Action.intercept(agent)
                return
            # close: attack the ball directly to force a tackle chance
            hx, hy = ball
            dme = math.hypot(me[10] - hx, me[11] - hy)
            gx, gy = -self.HL - hx, -hy
            gl = math.hypot(gx, gy) or 1.0
            proj = ((me[10] - hx) * gx + (me[11] - hy) * gy) / gl
            if dme < self.PRESS_R and (proj > -0.5 or dme < 2.5):
                bvx, bvy = ctx["bvel"]
                note(agent, "press_in")
                Action.go_to_point(agent, Vector2D(hx + bvx, hy + bvy),
                                   max_dash_power=self._power(agent, True),
                                   distance_threshold=0.3)
                return
            note(agent, "press")
            Action.go_to_point(agent, Vector2D(*tg), max_dash_power=self._power(agent, True),
                               distance_threshold=0.5)
            return
        if tg is not None:
            urgent = role in ("cover", "mark", "rest") and mode != "attack" \
                or role == "rest"
            note(agent, role or "pos", m=mode)
            Action.go_to_point(agent, Vector2D(*tg),
                               max_dash_power=self._power(agent, urgent),
                               distance_threshold=0.8)
            return
        note(agent, "home")
        Action.go_to_point(agent, Tools.home_position(agent),
                           max_dash_power=self.dash_power(agent))


class Agent2(StarterAgent):
    def on_ball(self, agent) -> None:
        Action.clear(agent)

    def off_ball(self, agent) -> None:
        Action.intercept(agent)
