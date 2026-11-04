"""expert.py - the optimizer experts that label cart-pole data.  The only
file that uses an optimizer.

EnergyLQRExpert  the energy-pump + LQR controller that labelled checkpoint
                 216696's data (workCon_cartpole_aigym.py @95c9a3d), batched
                 over trajectories in float32 torch.  It reproduces the old
                 checking() bit for bit through plant.rk4_step, so the
                 expressions below keep the legacy operation order on purpose.
DDPExpert        crocoddyl box-FDDP swing-up, warm-started from the LQR expert and
                 replayed closed loop with the solver's gains (see its docstring).

Both produce the same data: xs (N, T, 4) raw states, ys (N, T-1, 2) =
[force N, mode] with mode -1 in the passive prefix, 0 swing-up, 1 stabilize.
generate() is the Python API; the CLI writes .npz chunks in the layout the
old generator used (batch_{i}, test_{id,ood}_ctx{c}).
"""

import argparse
import json
import math
import os
import time

import numpy as np
import torch
from scipy.linalg import solve_continuous_are

import plant
from plant import DT, FORCE_LIMIT, G

ZERO_DYN_STEPS = 50         # passive prefix of the training files (u = 0, mode -1)
STAB_NOISE = 0.02           # training-mode state noise once a trajectory is in stabilize mode
SWITCH_ANGLE = 0.3          # rad from the nearest upright at which the LQR takes over
SWITCH_RATE = 1.0           # rad/s
K_E = K_P = K_D = 1.0       # energy-pump gains
LQR_Q = np.diag([10, 1, 10, 1])
LQR_R = np.eye(1)
THETA0_HALF_RANGE = np.pi / 2   # initial angle ~ U(pi - range, pi + range)
THETA0_DOT_LIMIT = 1.0          # initial rate ~ U(-limit, limit)


def sample_ics(n, rng=None):
    """n initial states (n, 4) float64: cart at rest at the origin, pole in
    the lower half plane with a small rate (CartPoleSampler2, same draws)."""
    rng = np.random if rng is None else rng
    theta = rng.uniform(np.pi - THETA0_HALF_RANGE, np.pi + THETA0_HALF_RANGE, size=n)
    theta_dot = rng.uniform(-THETA0_DOT_LIMIT, THETA0_DOT_LIMIT, size=n)
    return np.column_stack((np.zeros(n), np.zeros(n), theta, theta_dot))


def lqr_gain(cart_mass, pole_mass, pole_cog):
    """K (4,) float64 for one system, as the legacy make_batched_controller
    computed it.  The 75 ms branch believes this linearisation has m_c and
    m_p swapped; it is kept verbatim because it is what the data was labelled
    with and the parity tests check these exact gains."""
    total = pole_mass + cart_mass
    alpha = pole_cog * (4 * pole_mass + cart_mass) / (3 * total)
    a23 = -(G * pole_mass * pole_cog) / (total * alpha)
    a43 = G / alpha
    b2 = (1 / total) + (pole_mass * pole_cog) / (total ** 2 * alpha)
    b4 = -1 / (total * alpha)
    A = np.array([[0, 1, 0, 0], [0, 0, a23, 0], [0, 0, 0, 1], [0, 0, a43, 0]])
    B = np.array([[0], [b2], [0], [b4]])
    P = solve_continuous_are(A, B, LQR_Q, LQR_R)
    return (np.linalg.inv(LQR_R) @ B.T @ P)[0]


class EnergyLQRExpert:
    """Batched energy-pump + LQR policy for B systems.

    cart_mass, pole_mass, pole_cog are (B,) float32 tensors on the rollout
    device.  The gains are computed from the float32 values (what the old
    per-system .item() loop saw), so float64 systems give the same data."""

    def __init__(self, cart_mass, pole_mass, pole_cog):
        self.m_c, self.m_1, self.l_1 = cart_mass, pole_mass, pole_cog
        gains = [lqr_gain(c, p, l) for c, p, l in zip(cart_mass.tolist(), pole_mass.tolist(), pole_cog.tolist())]
        self.K = torch.tensor(np.stack(gains), dtype=torch.float32, device=cart_mass.device)
        self.switched = torch.zeros(cart_mass.shape[0], dtype=torch.bool, device=cart_mass.device)

    def __call__(self, state):
        """state (B,4) -> (u (B,), mode (B,)); latches `switched` on the way."""
        x, x_dot, theta1, theta1_dot = state[:, 0], state[:, 1], state[:, 2], state[:, 3]
        eq_theta = plant.nearest_upright(theta1)
        zero = torch.zeros_like(eq_theta)
        eq_point = torch.stack([zero, zero, eq_theta, zero], dim=1)
        self.switched = self.switched | ((torch.abs(theta1 - eq_theta) < SWITCH_ANGLE)
                                         & (torch.abs(theta1_dot) < SWITCH_RATE))
        u_lqr = -(self.K * (state - eq_point)).sum(dim=1)

        m_c, m_1, l_1 = self.m_c, self.m_1, self.l_1
        theta2 = theta1 + math.pi                   # the pump works in the hanging frame
        cos_theta2 = torch.cos(theta2)
        sin_theta2 = torch.sin(theta2)
        theta2_dot = -theta1_dot
        Etilde = (-G * l_1 * m_1
                  + 0.5 * l_1 * m_1 * (-2 * G * cos_theta2 + l_1 * theta2_dot * theta2_dot))
        xpp = K_E * cos_theta2 * theta2_dot * Etilde - K_P * x - K_D * x_dot
        theta2_pp = -cos_theta2 / l_1 * xpp - G / l_1 * sin_theta2
        f_swing = ((m_1 + m_c) * xpp + cos_theta2 * l_1 * m_1 * theta2_pp
                   - sin_theta2 * l_1 * m_1 * theta2_dot * theta2_dot)

        u = torch.where(self.switched, u_lqr, f_swing)
        mode = torch.where(self.switched, torch.ones_like(u), torch.zeros_like(u))
        return u, mode

    def rollout(self, x0, n_steps, zero_dyn_steps, noise):
        """x0 (B,4) float32 -> xs (B,n_steps,4), ys (B,n_steps-1,2), ok (B,) all True.

        Steps i < zero_dyn_steps apply u = 0 with mode -1.  With noise > 0
        (training data) every step draws randn (B,4) * noise and adds it to
        the trajectories already in stabilize mode, like the old generator."""
        B = x0.shape[0]
        xs = torch.zeros((n_steps, B, 4), dtype=torch.float32, device=x0.device)
        ys = torch.zeros((n_steps - 1, B, 2), dtype=torch.float32, device=x0.device)
        xs[0] = x0
        self.switched = torch.zeros_like(self.switched)
        for i in range(n_steps - 1):
            state = xs[i]
            if i < zero_dyn_steps:
                u = torch.zeros(B, device=x0.device)
                mode = torch.ones_like(u) * -1
            else:
                u, mode = self(state)
            u = torch.clamp(u, -FORCE_LIMIT, FORCE_LIMIT)
            nxt = plant.rk4_step(state, u, self.m_c, self.m_1, self.l_1)
            if noise:
                kick = torch.randn_like(nxt) * noise
                nxt = torch.where(self.switched[:, None], nxt + kick, nxt)
            xs[i + 1] = nxt
            ys[i, :, 0] = u
            ys[i, :, 1] = mode
        ok = torch.ones(B, dtype=torch.bool, device=x0.device)
        return xs.permute(1, 0, 2).contiguous(), ys.permute(1, 0, 2).contiguous(), ok


# --------------------------------------------------------------------------
# DDP via crocoddyl
# --------------------------------------------------------------------------
# crocoddyl orders the state as [q; v] = [x, theta, x_dot, theta_dot]; the
# plant uses [x, x_dot, theta, theta_dot].  _TO_CRO permutes between them.
_TO_CRO = [0, 2, 1, 3]
_TO_PLANT = [0, 2, 1, 3]
DDP_WEIGHTS = dict(x=100.0, x_dot=3.0, sin=10.0, cos=10.0, theta_dot=0.1, u=1e-2)   # x weights keep the cart under the 0.3 m watchdog
DDP_TERMINAL = 100.0       # terminal state weights = DDP_TERMINAL x running weights
DDP_MAXITER = 100
DDP_TH_STOP = 1e-5
DDP_HOLD_STEPS = 40        # a solution counts only if its replay passes the trainer's filter over the last 40 steps
DDP_HOLD_ANGLE = math.acos(0.9)   # the trainer's upright filter (|cos th| > 0.9, |th_dot| < 1): with the
DDP_HOLD_RATE = 1.0               # 0.02 per-step noise even the LQR balance wanders several degrees


class _CartpoleDAM:
    """Factory for the crocoddyl differential action model of the gym cart-pole
    with a force input and a quadratic cost on [x, x_dot, sin th, 1 - cos th,
    th_dot] and u.  Built lazily so expert.py imports without crocoddyl."""

    @staticmethod
    def build(cart_mass, pole_mass, pole_cog, terminal=False):
        import crocoddyl

        class DAM(crocoddyl.DifferentialActionModelAbstract):
            def __init__(self):
                crocoddyl.DifferentialActionModelAbstract.__init__(self, crocoddyl.StateVector(4), 1, 6)
                self.m_c, self.m_p, self.l = float(cart_mass), float(pole_mass), float(pole_cog)
                w = np.array([DDP_WEIGHTS[k] for k in ("x", "x_dot", "sin", "cos", "theta_dot")])
                self.sw = np.sqrt(w * (DDP_TERMINAL if terminal else 1.0))   # residual scaling
                self.sw_u = 0.0 if terminal else math.sqrt(DDP_WEIGHTS["u"])
                if not terminal:
                    self.u_lb = np.array([-FORCE_LIMIT])
                    self.u_ub = np.array([FORCE_LIMIT])

            def _dyn(self, x, f):
                """accelerations and the pieces their derivatives need"""
                th, w_ = x[1], x[3]
                c, s_ = math.cos(th), math.sin(th)
                M, l, mp = self.m_c + self.m_p, self.l, self.m_p
                temp = (f + s_ * l * mp * w_ * w_) / M
                D = l * (4.0 / 3.0 - mp * c * c / M)
                N = G * s_ - c * temp
                th_acc = N / D
                x_acc = temp - mp * l * th_acc * c / M
                return x_acc, th_acc, c, s_, M, l, mp, temp, D, N

            def calc(self, data, x, u=None):
                f = 0.0 if u is None else float(u[0])
                x_acc, th_acc, c, s_, *_ = self._dyn(x, f)
                data.xout = np.array([x_acc, th_acc])
                r = self.sw * np.array([x[0], x[2], s_, 1.0 - c, x[3]])
                data.r = np.append(r, self.sw_u * f)
                data.cost = 0.5 * float(np.dot(data.r, data.r))

            def calcDiff(self, data, x, u=None):
                f = 0.0 if u is None else float(u[0])
                x_acc, th_acc, c, s_, M, l, mp, temp, D, N = self._dyn(x, f)
                w_ = x[3]
                dtemp_dth = c * l * mp * w_ * w_ / M
                dtemp_dw = 2.0 * s_ * l * mp * w_ / M
                dtemp_du = 1.0 / M
                dN_dth = G * c + s_ * temp - c * dtemp_dth
                dN_dw = -c * dtemp_dw
                dN_du = -c * dtemp_du
                dD_dth = l * 2.0 * mp * c * s_ / M
                dth_dth = (dN_dth * D - N * dD_dth) / (D * D)
                dth_dw = dN_dw / D
                dth_du = dN_du / D
                k = mp * l / M
                dx_dth = dtemp_dth - k * (dth_dth * c - th_acc * s_)
                dx_dw = dtemp_dw - k * c * dth_dw
                dx_du = dtemp_du - k * c * dth_du
                Fx = np.zeros((2, 4))
                Fx[0, 1], Fx[0, 3] = dx_dth, dx_dw
                Fx[1, 1], Fx[1, 3] = dth_dth, dth_dw
                data.Fx = Fx
                data.Fu = np.array([[dx_du], [dth_du]])
                # Gauss-Newton on the scaled residual
                J = np.zeros((5, 4))
                J[0, 0] = 1.0
                J[1, 2] = 1.0
                J[2, 1] = c
                J[3, 1] = s_
                J[4, 3] = 1.0
                Jw = self.sw[:, None] * J
                r = self.sw * np.array([x[0], x[2], s_, 1.0 - c, x[3]])
                data.Lx = Jw.T @ r
                data.Lxx = Jw.T @ Jw
                data.Lu = np.array([self.sw_u * self.sw_u * f])
                data.Luu = np.array([[self.sw_u * self.sw_u]])
                data.Lxu = np.zeros((4, 1))

        return DAM()


def ddp_solve(cart_mass, pole_mass, pole_cog, xs_init, us_init, maxiter=DDP_MAXITER):
    """Box-FDDP over the horizon of us_init, warm-started from (xs_init, us_init)
    in PLANT order.  Returns (xs (T+1,4) plant order, us (T,), K (T,4) in plant
    order with u = us - K (x - xs), converged, iterations)."""
    import crocoddyl
    T = len(us_init)
    running = _CartpoleDAM.build(cart_mass, pole_mass, pole_cog)
    terminal = _CartpoleDAM.build(cart_mass, pole_mass, pole_cog, terminal=True)
    rk4 = crocoddyl.IntegratedActionModelRK(running, crocoddyl.RKType.four, DT)
    rk4.u_lb, rk4.u_ub = np.array([-FORCE_LIMIT]), np.array([FORCE_LIMIT])
    term = crocoddyl.IntegratedActionModelEuler(terminal, 0.0)
    x0 = np.asarray(xs_init[0], dtype=np.float64)[_TO_CRO]
    problem = crocoddyl.ShootingProblem(x0, [rk4] * T, term)
    solver = crocoddyl.SolverBoxFDDP(problem)
    solver.th_stop = DDP_TH_STOP
    init_xs = [np.asarray(x, dtype=np.float64)[_TO_CRO] for x in xs_init]
    init_us = [np.array([float(u)]) for u in us_init]
    converged = solver.solve(init_xs, init_us, maxiter, False)
    xs = np.array([x[_TO_PLANT] for x in solver.xs])
    us = np.array([u[0] for u in solver.us])
    K = np.array([np.asarray(k).reshape(4)[_TO_PLANT] for k in solver.K])
    return xs, us, K, bool(converged), int(solver.iter)


class DDPExpert:
    """Differential dynamic programming (crocoddyl box-FDDP) swing-up, the
    README's optimizer, labelled trajectory by trajectory.

    For each trajectory: the EnergyLQRExpert rollout of the same system and
    initial state is the warm start; the solver refines it over the horizon
    after the passive prefix under the +-15 N bound; the labels come from
    replaying the solution closed loop through plant.rk4_step: the solver's
    feedback gains track its swing-up, u = us - K (x - xs), until the LQR
    expert's switching rule fires (mode 0 -> 1), from where the stationary
    LQR of the same system holds the balance under the same stabilisation
    noise.  The finite-horizon DDP gains are not robust to that noise (the
    pole drifts 10-25 deg within the hold), the Riccati stabiliser is, and
    the data keeps one meaning: mode 1 is the LQR balancing.  A solution is
    kept only if the replay passes the trainer's upright filter over its last
    DDP_HOLD_STEPS steps and the cart stays on the rail; otherwise the row
    keeps the LQR labels and expert_ok is False for it (also when the warm
    start never caught the pole, which the LQR expert does on a few percent
    of the sampled plants).

    Cost: 0.5 * sum(w * [x, x_dot, sin th, 1 - cos th, th_dot]^2) + 0.5 * w_u u^2
    with DDP_WEIGHTS, times DDP_TERMINAL at the last node.  A cold start over
    the full horizon does not converge (the cart runs away); the warm start
    is what makes it reliable.  Analytic derivatives, Gauss-Newton Hessian
    (checked against crocoddyl's NumDiff in tests/test_expert.py).

    Cost: one Python solve per trajectory, roughly 5-15 s each on this
    machine.  This expert is for small datasets and for comparing the
    optimizer with the GPT; the 6400 x 3000 generation of the checkpoint's
    data is the batched EnergyLQRExpert's job."""

    def __init__(self, cart_mass, pole_mass, pole_cog):
        self.m_c, self.m_1, self.l_1 = cart_mass, pole_mass, pole_cog
        self.lqr = EnergyLQRExpert(cart_mass, pole_mass, pole_cog)
        self.stats = []        # (converged, iterations, seconds, accepted) per trajectory

    def rollout(self, x0, n_steps, zero_dyn_steps, noise):
        xs, ys, ok = self.lqr.rollout(x0, n_steps, zero_dyn_steps, noise)
        xs_warm, ys_warm, _ = self.lqr.rollout(x0, n_steps, zero_dyn_steps, 0.0)
        dev = x0.device
        xs_np, ys_np = xs.cpu().numpy().copy(), ys.cpu().numpy().copy()
        p = zero_dyn_steps
        for i in range(x0.shape[0]):
            cm, pm, pl = float(self.m_c[i]), float(self.m_1[i]), float(self.l_1[i])
            t0 = time.perf_counter()
            sol_xs, sol_us, K, converged, iters = ddp_solve(
                cm, pm, pl, xs_warm[i, p:].cpu().numpy(), ys_warm[i, p:, 0].cpu().numpy())
            traj_xs, traj_ys, accepted = self._replay(i, sol_xs, sol_us, K, xs_warm[i, :p + 1].cpu().numpy(),
                                                      n_steps, p, noise)
            self.stats.append((converged, iters, time.perf_counter() - t0, accepted))
            if accepted:
                xs_np[i], ys_np[i] = traj_xs, traj_ys
            ok[i] = accepted
        return (torch.as_tensor(xs_np, device=dev), torch.as_tensor(ys_np, device=dev), ok)

    def _replay(self, i, sol_xs, sol_us, K, prefix_xs, n_steps, p, noise):
        """Closed loop of the solution on plant.rk4_step; passive prefix first."""
        cm, pm, pl = (self.m_c[i:i + 1], self.m_1[i:i + 1], self.l_1[i:i + 1])
        xs = np.zeros((n_steps, 4), dtype=np.float32)
        ys = np.zeros((n_steps - 1, 2), dtype=np.float32)
        xs[:p + 1] = prefix_xs
        ys[:p, 1] = -1.0
        state = torch.as_tensor(prefix_xs[p:p + 1], dtype=torch.float32, device=cm.device)
        K_lqr = self.lqr.K[i].cpu().numpy().astype(np.float64)
        switched = False
        for t in range(n_steps - 1 - p):
            st = state[0].cpu().numpy().astype(np.float64)
            eq = plant.nearest_upright(st[2])
            switched = switched or (abs(st[2] - eq) < SWITCH_ANGLE and abs(st[3]) < SWITCH_RATE)
            if switched:
                u = float(-K_lqr @ (st - np.array([0.0, 0.0, eq, 0.0])))
            else:
                u = float(sol_us[t] - K[t] @ (st - sol_xs[t]))
            u = max(-FORCE_LIMIT, min(FORCE_LIMIT, u))
            nxt = plant.rk4_step(state, torch.tensor([u], dtype=torch.float32, device=cm.device), cm, pm, pl)
            if noise and switched:
                nxt = nxt + torch.randn_like(nxt) * noise
            state = nxt
            xs[p + t + 1] = nxt[0].cpu().numpy()
            ys[p + t] = (u, 1.0 if switched else 0.0)
        tail = xs[-DDP_HOLD_STEPS:]
        upright = ((plant.angle_from_upright(tail[:, 2]) < DDP_HOLD_ANGLE).all()
                   and (np.abs(tail[:, 3]) < DDP_HOLD_RATE).all())
        accepted = bool(upright and np.isfinite(xs).all() and np.abs(xs[:, 0]).max() <= plant.TRACK_HALF)
        return xs, ys, accepted



# --------------------------------------------------------------------------
# The realistic-rig expert (plant.RigConfig): voltage, friction, delay, sensors
# --------------------------------------------------------------------------
# Energy swing-up then LQR, ported from current_cartpole's 75 ms branch
# (workCon_cartpole_aigym.py @0c2cd5b, validated there at 75 ms / 3 V), with
# its delay model generalized from exactly one step to any fraction of a step.
# The expert is privileged: it acts on the TRUE state and knows each plant's
# parameters.  The model learns from what the rig's sensors report.
RIG_K_E, RIG_K_P, RIG_K_D = 60.0, 8.0, 10.0  # pump strong enough for pivot friction, centring that keeps |x| small
RIG_PUMP_FRAC = 0.7          # pump capped at this fraction of the acceleration v_limit can give
RIG_SWITCH_ANGLE = 0.5       # rad: hand-over window ...
RIG_SWITCH_RATE = 1.5        # rad/s
RIG_ROA = 250.0              # ... and the LQR's own cost-to-go z'Pz must be below this
RIG_SWITCH_BACK = 0.5        # rad from upright: a lost catch goes back to swinging
RIG_LQR_Q = (10.0, 1.0, 10.0, 1.0, 0.0)     # [x, x_dot, theta, theta_dot, v_on_amp]
RIG_LQR_R = plant.FORCE_PER_VOLT ** 2       # one unit of R costs the same cart force as R = 1 did in newtons
RIG_ZERO_DYN_SECONDS = 1.875                 # passive prefix (25 steps at 75 ms)


def rig_linear(p):
    """Continuous (A, B) about upright for the voltage plant, batched over p's
    (B,) tensors: motor drag, cart friction and pivot friction included."""
    m_c, m_p, l = p["cart"], p["pole"], p["cog"]
    M = m_c + m_p
    D = l * (4.0 * m_c + m_p) / (3.0 * M)             # effective length of the gym model
    a23 = -(G * m_p * l) / (M * D)
    a43 = G / D
    b2 = 1.0 / M + (m_p * l) / (M * M * D)            # d x_acc / d F
    b4 = -1.0 / (M * D)                               # d theta_acc / d F
    c = plant.KV_BEMF + p["beq"]
    a44 = -p["bp"] / (m_p * l * D)
    a24 = -(m_p * l / M) * a44
    z, o = torch.zeros_like(m_c), torch.ones_like(m_c)
    A = torch.stack([torch.stack([z, o, z, z], -1),
                     torch.stack([z, -c * b2, a23, a24], -1),
                     torch.stack([z, z, z, o], -1),
                     torch.stack([z, -c * b4, a43, a44], -1)], -2)
    B = torch.stack([z, b2 * p["kf"], z, b4 * p["kf"]], -1).unsqueeze(-1)
    return A, B


def _phi_gamma(A, B, tau):
    """e^{A tau} and int_0^tau e^{A s} B ds for per-plant tau (B,)."""
    n = A.shape[-1]
    top = torch.cat([A, B], -1)
    bot = torch.zeros(A.shape[:-2] + (1, n + 1), dtype=A.dtype, device=A.device)
    E = torch.matrix_exp(torch.cat([top, bot], -2) * tau[:, None, None])
    return E[..., :n, :n], E[..., :n, n:]


def rig_lqr(p, cfg, iters=800):
    """Discrete LQR on the delay-augmented plant z = [state, v_on_amp].
    Over one step the previous command acts for d*dt and the new one for
    (1-d)*dt (d = delay quantized to substeps, as step_rig applies it):
        s' = Ad s + B1 v_prev + B2 v_new,   z' = [s', v_new]
    d = 1 is the 75 ms branch's one-step-delay design; d = 0 the undelayed one.
    Returns K (B,5) with v_new = -K z, and the Riccati solution P (B,5,5)."""
    A, B = rig_linear({k: v.double() for k, v in p.items()})
    d = torch.round(p["delay"].double() * cfg.n_sub) / cfg.n_sub
    Ad, _ = _phi_gamma(A, B, torch.full_like(d, cfg.dt))
    phi_r, gam_r = _phi_gamma(A, B, (1 - d) * cfg.dt)
    _, gam_d = _phi_gamma(A, B, d * cfg.dt)
    B2, B1 = gam_r, phi_r @ gam_d
    bs = Ad.shape[0]
    Aa = torch.zeros(bs, 5, 5, dtype=A.dtype, device=A.device)
    Aa[:, :4, :4], Aa[:, :4, 4:] = Ad, B1
    Ba = torch.zeros(bs, 5, 1, dtype=A.dtype, device=A.device)
    Ba[:, :4], Ba[:, 4, 0] = B2, 1.0
    Q = torch.diag(torch.tensor(RIG_LQR_Q, dtype=A.dtype, device=A.device)).expand(bs, 5, 5)
    At, Bt = Aa.transpose(-1, -2), Ba.transpose(-1, -2)
    P = Q.clone()
    for _ in range(iters):
        BtP = Bt @ P
        K = (BtP @ Aa) / (RIG_LQR_R + BtP @ Ba)
        P_next = Q + At @ P @ (Aa - Ba @ K)
        P_next = 0.5 * (P_next + P_next.transpose(-1, -2))
        done = torch.max(torch.abs(P_next - P)) < 1e-9
        P = P_next
        if done:
            break
    BtP = Bt @ P
    K = ((BtP @ Aa) / (RIG_LQR_R + BtP @ Ba)).squeeze(-2)
    return K.float(), P.float()


class RigExpert:
    """Batched expert on the realistic rig model.  systems: dict of (B,)
    arrays (plant.sample_rig_systems); cfg: plant.RigConfig."""

    def __init__(self, systems, cfg, device="cpu"):
        self.cfg, self.device = cfg, device
        self.p = plant.rig_tensors(systems, device)
        self.K, self.P = rig_lqr(self.p, cfg)
        n = self.p["cart"].shape[0]
        self.switched = torch.zeros(n, dtype=torch.bool, device=device)
        self.switch_at = torch.round(self.p["delay"] * cfg.n_sub)

    def _predict(self, state, v_prev):
        """The state when the new command takes over: v_prev applied for
        each plant's own delay (whole substeps)."""
        h = self.cfg.dt / self.cfg.n_sub
        out = state
        for i in range(self.cfg.n_sub):
            active = self.switch_at > i
            if not bool(active.any()):
                break
            k1 = plant.deriv_rig(out, v_prev, self.p)
            k2 = plant.deriv_rig(out + 0.5 * h * k1, v_prev, self.p)
            k3 = plant.deriv_rig(out + 0.5 * h * k2, v_prev, self.p)
            k4 = plant.deriv_rig(out + h * k3, v_prev, self.p)
            out = torch.where(active[:, None], out + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4), out)
        return out

    def __call__(self, state, v_prev):
        """True state (B,4) and the volts already on the amplifier -> (volts, mode)."""
        p, cfg = self.p, self.cfg
        # the LQR acts on the CURRENT state plus the volts on the amplifier: that
        # augmented state already carries the delay.  The hand-over test and the
        # swing-up law look at the state the new command will meet.
        eq = plant.nearest_upright(state[:, 2])
        zero = torch.zeros_like(eq)
        z_now = torch.cat([state - torch.stack([zero, zero, eq, zero], 1), v_prev.unsqueeze(-1)], -1)
        v_lqr = -(self.K * z_now).sum(1)
        pred = self._predict(state, v_prev)
        eq_p = plant.nearest_upright(pred[:, 2])
        z = torch.cat([pred - torch.stack([zero, zero, eq_p, zero], 1), v_prev.unsqueeze(-1)], -1)
        near = ((pred[:, 2] - eq_p).abs() < RIG_SWITCH_ANGLE) & (pred[:, 3].abs() < RIG_SWITCH_RATE)
        near &= torch.einsum("bi,bij,bj->b", z, self.P, z) < RIG_ROA
        self.switched = self.switched | near
        lost = (state[:, 2] - plant.nearest_upright(state[:, 2])).abs() > RIG_SWITCH_BACK
        self.switched = self.switched & ~lost

        m_c, m_p, l = p["cart"], p["pole"], p["cog"]
        x, x_dot, th, th_dot = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
        th2, th2_dot = th + math.pi, -th_dot                  # the pump works in the hanging frame
        c2, s2 = torch.cos(th2), torch.sin(th2)
        e_tilde = -G * l * m_p + 0.5 * l * m_p * (-2 * G * c2 + l * th2_dot * th2_dot)
        a_cap = RIG_PUMP_FRAC * p["kf"] * cfg.v_limit / (m_c + m_p)
        pump = torch.clamp(RIG_K_E * e_tilde * torch.sign(c2 * th2_dot), -a_cap, a_cap)
        xpp = pump - RIG_K_P * x - RIG_K_D * x_dot
        th2_pp = -c2 / l * xpp - G / l * s2
        f = (m_p + m_c) * xpp + c2 * l * m_p * th2_pp - s2 * l * m_p * th2_dot * th2_dot
        v_swing = (f + (plant.KV_BEMF + p["beq"]) * x_dot) / p["kf"]   # invert the motor exactly
        v = torch.clamp(torch.where(self.switched, v_lqr, v_swing), -cfg.v_limit, cfg.v_limit)
        return v, self.switched.float()

    def rollout(self, x0, n_steps, zero_dyn_steps, noise):
        """x0 (B,4) true initial states.  Returns
        obs (B,n_steps,4)   what the rig's sensors report (the model's input)
        ys  (B,n_steps-1,2) [volts commanded at step i, mode -1/0/1]
        ok  (B,) all True
        and keeps the true states in self.true_states (B,n_steps,4)."""
        cfg = self.cfg
        B = x0.shape[0]
        state = x0.clone()
        sensor = plant.SensorFilter(state, cfg)
        obs = torch.zeros(n_steps, B, 4, device=x0.device)
        true = torch.zeros(n_steps, B, 4, device=x0.device)
        ys = torch.zeros(n_steps - 1, B, 2, device=x0.device)
        v_amp = torch.zeros(B, device=x0.device)
        self.switched = torch.zeros(B, dtype=torch.bool, device=x0.device)
        for i in range(n_steps - 1):
            obs[i], true[i] = sensor.read(), state
            if i < zero_dyn_steps:
                v_cmd, mode = torch.zeros(B, device=x0.device), torch.full((B,), -1.0, device=x0.device)
            else:
                v_cmd, mode = self(state, v_amp)
            state = plant.step_rig(state, v_amp, v_cmd, self.p, cfg, sensor)
            if noise:
                state = torch.where(self.switched[:, None], state + torch.randn_like(state) * noise, state)
                sensor.state = state
            ys[i, :, 0], ys[i, :, 1] = v_cmd, mode
            v_amp = v_cmd
        obs[-1], true[-1] = sensor.read(), state
        self.true_states = true.permute(1, 0, 2).contiguous()
        return obs.permute(1, 0, 2).contiguous(), ys.permute(1, 0, 2).contiguous(), torch.ones(B, dtype=torch.bool, device=x0.device)

EXPERTS = {"lqr": EnergyLQRExpert, "ddp": DDPExpert}


def generate(expert, systems, ics, n_steps, zero_dyn_steps, noise, device="cpu", cfg=None):
    """Label N trajectories with `expert` ("lqr" | "ddp" | "rig", or an expert class).

    systems: (cart_mass, pole_mass, pole_cog), each (N,) (plant.sample_systems);
             for "rig" the dict of plant.sample_rig_systems
    ics: (N, 4) initial states          n_steps: states per trajectory
    zero_dyn_steps: passive prefix      noise: STAB_NOISE for training data, 0 for test data
    cfg: plant.RigConfig, "rig" only
    Returns xs (N, n_steps, 4), ys (N, n_steps-1, 2) float32 tensors on
    `device` and expert_ok (N,) bool: False where the requested expert failed
    and the row carries EnergyLQRExpert labels instead.  For "rig", xs is what
    the rig's sensors report and the true states are in generate.true_states."""
    x0 = torch.as_tensor(ics, dtype=torch.float32, device=device)
    if expert == "rig":
        ex = RigExpert(systems, cfg or plant.RigConfig(), device)
        out = ex.rollout(x0, n_steps, zero_dyn_steps, noise)
        generate.true_states = ex.true_states
        return out
    cls = EXPERTS[expert] if isinstance(expert, str) else expert
    cm, pm, pl = (torch.as_tensor(v, dtype=torch.float32, device=device) for v in systems)
    return cls(cm, pm, pl).rollout(x0, n_steps, zero_dyn_steps, noise)


def npz_ok(path):
    """True when path is a complete, loadable dataset file (a job killed while
    writing leaves a truncated one)."""
    try:
        with np.load(path) as d:
            return d["xs"].shape[0] > 0 and d["ys"].shape[0] == d["xs"].shape[0]
    except Exception:
        return False


def write_npz(path, expert, systems, ics, n_steps, zero_dyn_steps, noise, device, cfg=None, keep_true=True):
    t0 = time.perf_counter()
    xs, ys, ok = generate(expert, systems, ics, n_steps, zero_dyn_steps, noise, device, cfg)
    meta = dict(zero_dyn_steps=zero_dyn_steps, expert=expert, expert_ok=ok.cpu().numpy())
    if expert == "rig":
        true = generate.true_states.cpu().numpy()
        if keep_true:                                  # test files: evaluation compares against the truth
            meta["xs_true"] = true
        meta.update(dt=cfg.dt, v_limit=cfg.v_limit, rig_config=json.dumps(cfg.to_dict()),
                    peak_abs_x=np.abs(true[..., 0]).max(1), cart_mass=np.asarray(systems["cart"]),
                    pole_mass=np.asarray(systems["pole"]), pole_cog=np.asarray(systems["cog"]),
                    **{f"rig_{k}": np.asarray(systems[k]) for k in plant.RIG_PARAMS})
    else:
        cm, pm, pl = (np.asarray(v, dtype=np.float64) for v in systems)
        meta.update(dt=DT, cart_mass=cm, pole_mass=pm, pole_cog=pl)
    # rig data is compressed: 15.6 MB per training file instead of 36 (the full set is 100 GB, not 231)
    save = np.savez_compressed if expert == "rig" else np.savez
    save(path, xs=xs.cpu().numpy(), ys=ys.cpu().numpy(), **meta)
    print(f"{path}: {xs.shape[0]} trajectories, {int(ok.sum())} with {expert} labels, "
          f"{time.perf_counter() - t0:.1f} s", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description="generate expert-labelled cart-pole data (.npz)")
    p.add_argument("--out", required=True, help="output dir")
    p.add_argument("--expert", choices=sorted(EXPERTS) + ["rig"], default="lqr",
                   help="lqr / ddp: the ideal plant of checkpoint 216696; rig: the realistic rig model "
                        "(motor volts, friction, delay, sensors; see plant.RigConfig)")
    p.add_argument("--n-train", type=int, default=6400, help="training files batch_{i}.npz (6400 = the checkpoint's dataset)")
    p.add_argument("--batch", type=int, default=3000, help="trajectories per file")
    p.add_argument("--n-test", type=int, default=1, help="test system sets per distribution")
    p.add_argument("--contexts", type=int, nargs="+", default=[1, 5, 10, 25, 50],
                   help="zero-dynamics prefixes of the test files")
    p.add_argument("--steps", type=int, default=None, help="states per trajectory (560 ideal, 300 rig = 22.5 s)")
    p.add_argument("--dt", type=float, default=0.075, help="rig only: control period, s")
    p.add_argument("--v-limit", type=float, default=5.0, help="rig only: voltage limit, V")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--smoke", action="store_true", help="tiny dataset: 2 x 4 train, contexts 1 and 50")
    p.add_argument("--first-file", type=int, default=0,
                   help="rig only: index of the first training file, for splitting generation across jobs")
    p.add_argument("--no-tests", action="store_true", help="skip the test files (array jobs other than one)")
    p.add_argument("--skip-existing", action="store_true",
                   help="keep files that already exist and load; rewrite missing or truncated ones")
    p.add_argument("--tests-only", action="store_true",
                   help="write only the test files; the training files' random draws are still made (not "
                        "simulated), so the test sets equal those of the full run with the same seed")
    a = p.parse_args(argv)
    rig = a.expert == "rig"
    cfg = plant.RigConfig(dt=a.dt, v_limit=a.v_limit) if rig else None
    steps = a.steps or (int(round(22.5 / a.dt)) if rig else 560)
    prefix = int(round(RIG_ZERO_DYN_SECONDS / a.dt)) if rig else ZERO_DYN_STEPS
    if a.smoke:
        a.n_train, a.batch, a.n_test, a.contexts = 2, 4, 1, [1, 50]
    draw = (lambda n, dist: plant.sample_rig_systems(n, cfg, dist)) if rig else (lambda n, dist: plant.sample_systems(n, dist))
    os.makedirs(a.out, exist_ok=True)
    # one global seed and the old draw order: systems, then ICs, per file
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    for i in range(a.first_file, a.first_file + a.n_train):
        if rig:
            # rig data seeds every file on its own, so array jobs are independent and reproducible
            np.random.seed(a.seed * 1_000_003 + i)
            torch.manual_seed(a.seed * 1_000_003 + i)
        systems = draw(a.batch, "id")
        ics = sample_ics(a.batch)
        path = os.path.join(a.out, f"batch_{i}.npz")
        if a.skip_existing and npz_ok(path):
            continue
        if not a.tests_only:
            write_npz(path, a.expert, systems, ics, steps, prefix, STAB_NOISE, a.device, cfg, keep_true=not rig)
    if a.no_tests:
        return
    if rig:
        np.random.seed(a.seed * 1_000_003 - 1)
    for dist in ("id", "ood"):
        for j in range(a.n_test):
            systems = draw(a.batch, dist)
            for c in a.contexts:
                tag = f"test_{dist}_ctx{c}" if a.n_test == 1 else f"test_{dist}_{j}_ctx{c}"
                ics = sample_ics(a.batch)
                path = os.path.join(a.out, tag + ".npz")
                if a.skip_existing and npz_ok(path):
                    continue
                write_npz(path, a.expert, systems, ics, steps, c, 0.0, a.device, cfg)


if __name__ == "__main__":
    main()
