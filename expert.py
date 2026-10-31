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


EXPERTS = {"lqr": EnergyLQRExpert, "ddp": DDPExpert}


def generate(expert, systems, ics, n_steps, zero_dyn_steps, noise, device="cpu"):
    """Label N trajectories with `expert` ("lqr" | "ddp", or an expert class).

    systems: (cart_mass, pole_mass, pole_cog), each (N,) (plant.sample_systems)
    ics: (N, 4) initial states          n_steps: states per trajectory (560)
    zero_dyn_steps: passive prefix      noise: STAB_NOISE for training data, 0 for test data
    Returns xs (N, n_steps, 4), ys (N, n_steps-1, 2) float32 tensors on
    `device` and expert_ok (N,) bool: False where the requested expert failed
    and the row carries EnergyLQRExpert labels instead."""
    cls = EXPERTS[expert] if isinstance(expert, str) else expert
    cm, pm, pl = (torch.as_tensor(v, dtype=torch.float32, device=device) for v in systems)
    x0 = torch.as_tensor(ics, dtype=torch.float32, device=device)
    return cls(cm, pm, pl).rollout(x0, n_steps, zero_dyn_steps, noise)


def write_npz(path, expert, systems, ics, n_steps, zero_dyn_steps, noise, device):
    t0 = time.perf_counter()
    xs, ys, ok = generate(expert, systems, ics, n_steps, zero_dyn_steps, noise, device)
    cm, pm, pl = (np.asarray(v, dtype=np.float64) for v in systems)
    np.savez(path, xs=xs.cpu().numpy(), ys=ys.cpu().numpy(), cart_mass=cm, pole_mass=pm, pole_cog=pl,
             dt=DT, zero_dyn_steps=zero_dyn_steps, expert=expert, expert_ok=ok.cpu().numpy())
    print(f"{path}: {xs.shape[0]} trajectories, {int(ok.sum())} with {expert} labels, "
          f"{time.perf_counter() - t0:.1f} s", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description="generate expert-labelled cart-pole data (.npz)")
    p.add_argument("--out", required=True, help="output dir")
    p.add_argument("--expert", choices=sorted(EXPERTS), default="lqr")
    p.add_argument("--n-train", type=int, default=6400, help="training files batch_{i}.npz (6400 = the checkpoint's dataset)")
    p.add_argument("--batch", type=int, default=3000, help="trajectories per file")
    p.add_argument("--n-test", type=int, default=1, help="test system sets per distribution")
    p.add_argument("--contexts", type=int, nargs="+", default=[1, 5, 10, 25, 50],
                   help="zero-dynamics prefixes of the test files")
    p.add_argument("--steps", type=int, default=560, help="states per trajectory")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--smoke", action="store_true", help="tiny dataset: 2 x 4 train, contexts 1 and 50")
    p.add_argument("--tests-only", action="store_true",
                   help="write only the test files; the training files' random draws are still made (not "
                        "simulated), so the test sets equal those of the full run with the same seed")
    a = p.parse_args(argv)
    if a.smoke:
        a.n_train, a.batch, a.n_test, a.contexts = 2, 4, 1, [1, 50]
    os.makedirs(a.out, exist_ok=True)
    # one global seed and the old draw order: systems, then ICs, per file
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    for i in range(a.n_train):
        systems = plant.sample_systems(a.batch, "id")
        ics = sample_ics(a.batch)
        if not a.tests_only:
            write_npz(os.path.join(a.out, f"batch_{i}.npz"), a.expert, systems, ics,
                      a.steps, ZERO_DYN_STEPS, STAB_NOISE, a.device)
    for dist in ("id", "ood"):
        for j in range(a.n_test):
            systems = plant.sample_systems(a.batch, dist)
            for c in a.contexts:
                tag = f"test_{dist}_ctx{c}" if a.n_test == 1 else f"test_{dist}_{j}_ctx{c}"
                write_npz(os.path.join(a.out, tag + ".npz"), a.expert, systems, sample_ics(a.batch),
                          a.steps, c, 0.0, a.device)


if __name__ == "__main__":
    main()
