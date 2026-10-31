"""eval.py - closed-loop evaluation of the GPT controller on the simulated rig.

The question is the old eval_cartpole.py's: started hanging at theta0 = pi +
offset, offset in linspace(-1, 1, 16), does the controller swing the pole up
and hold it?  This file closes controller.Controller around plant.rk4_step
(no dynamics of its own), runs all trials as one batch, and writes the old
CSV columns plus what each command would have meant on the hardware.

Criteria, scored on the state after each step:
    angle   (README, default)  angle from upright < 5 deg for hold_steps
                               consecutive steps; |x| and effort are logged,
                               not scored.
    strict  (the old eval)     the same run must also keep |x| < 0.3 m and
                               |theta_dot| < 0.5 rad/s at every step.
A trial stops the step its scoring run reaches hold_steps ("success"),
otherwise it runs out the clock ("timeout").  strict_success is the old
criterion's verdict on the same episode: a trial scored by the angle
criterion keeps its strict run going, metrics frozen, until that run is
complete too or the clock runs out.

--track rail puts the viewer's end stops at +-plant.TRACK_HALF; none is the
old eval (no track at all).  --actuator motor sends the command through the
motor: volts = plant.force_to_volts with the rig's compensation (--comp full:
back-EMF and friction, rig/setup_transformer.m's default; --comp bemf:
back-EMF only), clipped to plant.V_CEILING, cart inertia plant.JEQ, friction
BEQ in the plant; ideal
applies the force directly and only logs the volts it would have needed.
--per-trial runs B = 1 loops, bit-faithful to the old per-episode loop; the
batched default differs from it only by floating-point rounding, which the
swing-up can amplify (tests/test_eval.py reports it).  The plant integrates
on the controller's device, as the old loop did.

    python eval.py                                   # README default
    python eval.py --criterion strict --track none --per-trial   # the old eval
    python eval.py --incontext data/full --dist ood  # the old in-context test (MSE vs context length)
"""

import argparse
import csv
import glob
import itertools
import math
import os
import re
import sys
import time

import numpy as np
import torch

import controller as C
import model as M
import plant

ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CHECKPOINT = os.path.join(ROOT, "models", "44fa9c62_step216696")

THETA_TOL = math.radians(5.0)
X_TOL = plant.X_WATCHDOG        # 0.3 m: the strict criterion and the rig's watchdog agree
THETA_DOT_TOL = 0.5             # rad/s
EPISODE_S = 25.0
HOLD_S = 12.5                   # 500 steps
N_IC = 16

# the old columns first, the new ones after theta0_deg.  n_errors is always 0:
# the old loop swallowed inference exceptions and applied u = 0, this one lets
# them raise; the column stays so old and new CSVs share a header.
FIELDS = ["idx", "cartmass", "polemass", "polelength", "outcome", "success", "steps",
          "duration_s", "reached_upright", "time_to_upright_s", "longest_balance_steps",
          "longest_balance_s", "peak_theta_dev_deg", "peak_abs_x_m", "control_effort",
          "mean_infer_ms", "n_errors", "theta0_deg",
          "peak_abs_V", "sat_fraction", "hit_rail", "x_watchdog", "strict_success"]


def wilson_ci(k, n, z=1.96):
    """95% score interval for k successes in n trials (the old summary's)."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / denom
    return (max(0.0, center - half), min(1.0, center + half))


# --------------------------------------------------------------------------
# trials: systems x initial conditions
# --------------------------------------------------------------------------
def ic_offsets(n=N_IC):
    return np.linspace(-1.0, 1.0, n)


def initial_states(offsets):
    """Hanging at rest: x = x_dot = theta_dot = 0, theta = pi + offset.  float64 (B, 4)."""
    ics = np.zeros((len(offsets), 4))
    ics[:, 2] = math.pi + np.asarray(offsets, dtype=np.float64)
    return ics


def grid_systems():
    """Low / mid / high of every in-distribution parameter range: 27 plants."""
    r = plant.SYSTEM_RANGES["id"]
    axes = [(lo, (lo + hi) / 2, hi) for lo, hi in (r["cart"], r["pole"], r["cog"])]
    return np.array(list(itertools.product(*axes)))


# the old eval_cartpole.py grid sweep (grid_results.csv): 9 x 11 x 8 = 792 plants,
# wider than the training ranges, every one from theta0 = pi + 0.3
SWEEP_AXES = (np.round(np.arange(0.30, 0.701, 0.05), 4),     # cart mass, kg
              np.round(np.arange(0.05, 0.251, 0.02), 4),     # pole mass, kg
              np.round(np.arange(0.08, 0.361, 0.04), 4))     # pivot to CoG, m
SWEEP_OFFSET = 0.3


def make_trials(systems, pendulum, n, rng):
    """(cart_mass, pole_mass, pole_cog, theta0_offset) arrays with one entry per
    trial: every system x every offset, offsets varying fastest like the old
    grid sweep.  rig: the rig point; id/ood: n sampled plants; grid: 27 plants;
    sweep: the old 792-plant grid sweep, one start each (n is ignored)."""
    if systems == "sweep":
        plants = np.array(list(itertools.product(*SWEEP_AXES)))
        cart, pole, cog = plants.T
        return cart, pole, cog, np.full(len(plants), SWEEP_OFFSET)
    if systems == "rig":
        plants = np.array([plant.rig_system(pendulum)])
    elif systems == "grid":
        plants = grid_systems()
    else:
        plants = np.stack(plant.sample_systems(n, systems, rng), axis=-1)
    offsets = ic_offsets(n)
    cart, pole, cog = np.repeat(plants, len(offsets), axis=0).T
    return cart, pole, cog, np.tile(offsets, len(plants))


# --------------------------------------------------------------------------
# the closed loop
# --------------------------------------------------------------------------
def _param(v, batch, device):
    """A plant parameter as a float32 (B,) tensor, the way the old loop fed it."""
    return torch.as_tensor(np.broadcast_to(np.asarray(v, dtype=np.float32), (batch,)).copy(), device=device)


COMP_DRAG = {"full": plant.KV_BEMF + plant.BEQ, "bemf": plant.KV_BEMF}


def run_episodes(ctrl, cart_mass, pole_mass, pole_cog, ics, criterion="angle", track="rail",
                 actuator="ideal", n_steps=1000, hold_steps=500, device="cpu", render=None, comp="full"):
    """Close ctrl around the plant for the B trials of ics (B, 4) at once and
    return one metrics row per trial (the CSV columns except idx and the
    plant).  The plant parameters broadcast to (B,).  A finished trial keeps
    running so the batch stays rectangular, but its metrics are frozen at
    the step it finished; only its strict run is still followed."""
    batch = len(ics)
    ctrl.reset(batch=batch)
    cm, pm, pc = (_param(v, batch, device) for v in (cart_mass, pole_mass, pole_cog))
    jeq = cm + (plant.JEQ - plant.CART_MASS)      # reflected rotor inertia on top of the cart
    state = torch.tensor(ics, dtype=torch.float32, device=device)
    obs = np.array(ics, dtype=np.float64)          # the controller sees the IC as given, then the plant's float32 states

    peak_dev = plant.angle_from_upright(obs[:, 2])
    peak_x = np.abs(obs[:, 0])
    peak_v = np.zeros(batch)
    effort = np.zeros(batch)
    n_sat = np.zeros(batch, dtype=int)
    hit_rail = np.zeros(batch, dtype=bool)
    t_up = np.full(batch, np.nan)
    run = np.zeros((2, batch), dtype=int)          # current settled run, [angle, strict]
    longest = np.zeros((2, batch), dtype=int)
    score = 0 if criterion == "angle" else 1
    steps = np.full(batch, n_steps)
    active = np.ones(batch, dtype=bool)
    pending = np.zeros(batch, dtype=bool)         # scored, strict run not yet resolved
    quit_ = False
    infer_ms = []

    for step in range(n_steps):
        t0 = time.perf_counter()
        u, mode = ctrl.step(obs)
        infer_ms.append((time.perf_counter() - t0) * 1e3)
        u = np.reshape(np.asarray(u, dtype=np.float64), batch)     # scalars for B = 1
        mode = np.reshape(np.asarray(mode), batch)

        force = torch.as_tensor(u, dtype=torch.float32, device=device)
        volts = plant.force_to_volts(force, state[:, 1], drag=COMP_DRAG[comp])
        if actuator == "motor":
            state = plant.rk4_step_volts(state, volts.clamp(-plant.V_CEILING, plant.V_CEILING), jeq, pm, pc)
        else:
            state = plant.rk4_step(state, force, cm, pm, pc)
        over = (state[:, 0].abs() > plant.TRACK_HALF).cpu().numpy()
        if track == "rail":
            state = plant.clamp_track(state)
        obs = state.cpu().numpy().astype(np.float64)

        dev = plant.angle_from_upright(obs[:, 2])
        upright = dev < THETA_TOL
        settled = np.stack([upright, upright & (np.abs(obs[:, 0]) < X_TOL) & (np.abs(obs[:, 3]) < THETA_DOT_TOL)])
        a = active
        peak_dev = np.where(a, np.maximum(peak_dev, dev), peak_dev)
        peak_x = np.where(a, np.maximum(peak_x, np.abs(obs[:, 0])), peak_x)
        peak_v = np.where(a, np.maximum(peak_v, volts.abs().cpu().numpy()), peak_v)
        effort += np.where(a, u * u * plant.DT, 0.0)
        n_sat += a & (volts.abs() > plant.V_CEILING).cpu().numpy()
        hit_rail |= a & over
        t_up = np.where(a & np.isnan(t_up) & upright, (step + 1) * plant.DT, t_up)
        run = np.where(settled, run + 1, 0)
        longest[0] = np.where(a, np.maximum(longest[0], run[0]), longest[0])
        longest[1] = np.where(a | pending, np.maximum(longest[1], run[1]), longest[1])
        done = a & (longest[score] >= hold_steps)
        steps[done] = step + 1
        active = a & ~done
        pending = ~active & (longest[1] < hold_steps)

        if render is not None and not render(obs[0], u[0], mode[0], step, float(pc[0])):
            quit_ = True
            steps[active] = step + 1
            break
        if not (active | pending).any():
            break

    rows = []
    for i in range(batch):
        success = bool(longest[score, i] >= hold_steps)
        rows.append({
            "outcome": "success" if success else ("quit" if quit_ else "timeout"),
            "success": int(success),
            "steps": int(steps[i]),
            "duration_s": round(int(steps[i]) * plant.DT, 3),
            "reached_upright": int(not np.isnan(t_up[i])),
            "time_to_upright_s": "" if np.isnan(t_up[i]) else round(float(t_up[i]), 3),
            "longest_balance_steps": int(longest[score, i]),
            "longest_balance_s": round(int(longest[score, i]) * plant.DT, 3),
            "peak_theta_dev_deg": round(math.degrees(peak_dev[i]), 2),
            "peak_abs_x_m": round(float(peak_x[i]), 3),
            "control_effort": round(float(effort[i]), 3),
            "mean_infer_ms": round(float(np.mean(infer_ms)), 2),
            "n_errors": 0,
            "theta0_deg": round(math.degrees(ics[i, 2]), 2),
            "peak_abs_V": round(float(peak_v[i]), 2),
            "sat_fraction": round(int(n_sat[i]) / int(steps[i]), 3),
            "hit_rail": int(hit_rail[i]),
            "x_watchdog": int(peak_x[i] > plant.X_WATCHDOG),
            "strict_success": int(longest[1, i] >= hold_steps),
        })
    return rows


# --------------------------------------------------------------------------
# in-context evaluation: the model against the expert, per context length
# (the old test12ebonye_cartpole_noscale_RoPE_zerodyn.py)
# --------------------------------------------------------------------------
INCONTEXT_CONTEXTS = (1, 5, 10, 25, 50)
INCONTEXT_N = 100


def load_test_set(path, n=None):
    """An expert.py test file -> xs (N,T,4), ys (N,T-1,2) float32 and the
    plants (cart_mass, pole_mass, pole_cog), first n trajectories."""
    with np.load(path) as d:
        sl = slice(None) if n is None else slice(0, n)
        return (d["xs"][sl].astype(np.float32), d["ys"][sl].astype(np.float32),
                (d["cart_mass"][sl], d["pole_mass"][sl], d["pole_cog"][sl]))


def run_incontext(ctrl, xs_exp, ys_exp, plants, context, track="none", actuator="ideal", device="cpu",
                  hold_steps=500, comp="full"):
    """The old in-context rollout.  The model is seeded with the first `context`
    expert states (the passive prefix) and the controls between them, keeps a
    window of exactly `context` states (ctrl.max_context must equal it), and
    controls the plant from the newest seeded state to the end of the expert
    trajectory.  Returns the model's states (B,T,4), controls (B,T-1,2) and
    one metrics row per trial: state_mse against the expert trajectory over
    steps context.., control_mae over the controls from step context-1 (the
    old test's definitions; the expert itself acted from step context), plus
    the closed-loop metrics of the main mode."""
    if ctrl.max_context != context:
        raise ValueError(f"controller window {ctrl.max_context} != context {context}")
    xs_exp = np.asarray(xs_exp, dtype=np.float32)
    ys_exp = np.asarray(ys_exp, dtype=np.float32)
    B, T = xs_exp.shape[:2]
    cm, pm, pc = (_param(v, B, device) for v in plants)
    jeq = cm + (plant.JEQ - plant.CART_MASS)
    ctrl.reset(batch=B)
    ctrl.seed(xs_exp[:, :context], ys_exp[:, :context - 1])
    states = np.zeros((B, T, 4), dtype=np.float32)
    controls = np.zeros((B, T - 1, 2), dtype=np.float32)
    states[:, :context] = xs_exp[:, :context]
    controls[:, :context - 1] = ys_exp[:, :context - 1]
    state = torch.tensor(xs_exp[:, context - 1], dtype=torch.float32, device=device)
    for t in range(context - 1, T - 1):
        u, mode = ctrl.act()
        u = np.reshape(np.asarray(u, dtype=np.float64), B)
        mode = np.reshape(np.asarray(mode), B)
        force = torch.as_tensor(u, dtype=torch.float32, device=device)
        if actuator == "motor":
            volts = plant.force_to_volts(force, state[:, 1], drag=COMP_DRAG[comp]).clamp(-plant.V_CEILING, plant.V_CEILING)
            state = plant.rk4_step_volts(state, volts, jeq, pm, pc)
        else:
            state = plant.rk4_step(state, force, cm, pm, pc)
        if track == "rail":
            state = plant.clamp_track(state)
        obs = state.cpu().numpy()
        ctrl.observe(obs.astype(np.float64))
        states[:, t + 1] = obs
        controls[:, t, 0] = u
        controls[:, t, 1] = mode
    rows = []
    for i in range(B):
        dev = plant.angle_from_upright(states[i, :, 2])
        upright = dev < THETA_TOL
        best = cur = 0
        for s_ in upright:
            cur = cur + 1 if s_ else 0
            best = max(best, cur)
        up = np.flatnonzero(upright)
        rows.append({
            "context": context,
            "state_mse": float(np.mean((states[i, context:] - xs_exp[i, context:]) ** 2)),
            "control_mae": float(np.mean(np.abs(controls[i, context - 1:, 0] - ys_exp[i, context - 1:, 0]))),
            "reached_upright": int(up.size > 0),
            "time_to_upright_s": "" if up.size == 0 else round(float(up[0]) * plant.DT, 3),
            "longest_balance_steps": int(best),
            "longest_balance_s": round(best * plant.DT, 3),
            "success": int(best >= hold_steps),
            "held_end": int(bool(upright[-UPRIGHT_END:].all())),
            "peak_abs_x_m": round(float(np.abs(states[i, :, 0]).max()), 3),
            "peak_abs_u_N": round(float(np.abs(controls[i, context - 1:, 0]).max()), 3),
            "theta0_deg": round(math.degrees(xs_exp[i, 0, 2]), 2),
        })
    return states, controls, rows


UPRIGHT_END = 40      # held_end: within 5 deg over the last 40 steps (the trainer's filter window)
INCONTEXT_FIELDS = ["context", "idx", "cartmass", "polemass", "polelength", "state_mse", "control_mae",
                    "reached_upright", "time_to_upright_s", "longest_balance_steps", "longest_balance_s",
                    "success", "held_end", "peak_abs_x_m", "peak_abs_u_N", "theta0_deg"]


def summarize_incontext(rows, dist, out):
    print(f"\n=== in-context ({dist} test set, {len(rows)} trials) ===")
    print(f"{'context':>7} {'n':>4} {'state MSE':>20} {'control MAE (N)':>20} {'held at end':>12} {'reached':>8} {'median hold s':>14}")
    for c in sorted({r["context"] for r in rows}):
        rs = [r for r in rows if r["context"] == c]
        sm = np.array([r["state_mse"] for r in rs])
        cmae = np.array([r["control_mae"] for r in rs])
        print(f"{c:>7} {len(rs):>4} {sm.mean():>11.4f} +- {sm.std():<6.4f} {cmae.mean():>11.3f} +- {cmae.std():<6.3f} "
              f"{sum(r['held_end'] for r in rs):>5}/{len(rs):<6} {sum(r['reached_upright'] for r in rs):>4}/{len(rs):<3} "
              f"{np.median([r['longest_balance_s'] for r in rs]):>14.2f}")
    print(f"results written       : {os.path.abspath(out)}")


# --------------------------------------------------------------------------
# optional pygame view of the first trial of each batch
# --------------------------------------------------------------------------
def make_renderer():
    """draw(state, u, mode, step, pole_cog) -> False once the window is closed (or q)."""
    import pygame
    pygame.init()
    w, h, cart_y, scale = 1280, 720, 440, 1000
    screen = pygame.display.set_mode((w, h))
    pygame.display.set_caption("cartpole-gpt eval")
    font = pygame.font.SysFont("Consolas", 20)
    clock = pygame.time.Clock()

    def draw(state, u, mode, step, pole_cog):
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_q):
                pygame.quit()
                return False
        x, _, theta, _ = state
        cx = w // 2 + int(x * scale)
        rod = int(2 * pole_cog * scale)
        tip = (cx + int(rod * math.sin(theta)), cart_y - int(rod * math.cos(theta)))
        screen.fill((30, 30, 30))
        pygame.draw.line(screen, (200, 200, 200), (0, cart_y), (w, cart_y), 2)
        for sgn in (-1, 1):
            lx = w // 2 + sgn * int(plant.TRACK_HALF * scale)
            pygame.draw.line(screen, (150, 60, 60), (lx, cart_y - 45), (lx, cart_y + 45), 3)
        pygame.draw.rect(screen, (70, 140, 240), pygame.Rect(cx - 75, cart_y - 25, 150, 50), border_radius=6)
        pygame.draw.line(screen, (240, 200, 70), (cx, cart_y), tip, 6)
        pygame.draw.circle(screen, (230, 80, 80), tip, 10)
        labels = [f"step  {step}", f"x     = {x:.3f} m", f"theta = {math.degrees(theta):.1f} deg",
                  f"u     = {u:.2f} N", f"mode  : {('swing-up', 'stabilize')[int(mode)]}"]
        for i, txt in enumerate(labels):
            screen.blit(font.render(txt, True, (200, 200, 200)), (10, 10 + 22 * i))
        pygame.display.flip()
        clock.tick(int(round(1.0 / plant.DT)))
        return True

    return draw


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def resolve_checkpoint(path):
    """A .pt file, or a run directory: its checkpoint_epoch*_step*.pt with the highest step."""
    if not os.path.isdir(path):
        return path
    found = glob.glob(os.path.join(path, "checkpoint_*step*.pt"))
    if not found:
        raise FileNotFoundError(f"no checkpoint_*step*.pt in {path}")
    return max(found, key=lambda p: int(re.search(r"step(\d+)", os.path.basename(p)).group(1)))


def build_controller(backend, device, u_limit, checkpoint=DEFAULT_CHECKPOINT, max_context=M.CONTEXT):
    """backend 'torch' loads the checkpoint onto device; a .onnx path runs on
    the CPU; a loaded model or a ready backend is used as is."""
    if backend == "torch":
        backend = M.load_checkpoint(resolve_checkpoint(checkpoint), device)
    cfg = C.ControllerConfig(backend=backend, states_scale=M.STATES_SCALE, control_scale=M.CONTROL_SCALE,
                             max_context=max_context, u_limit=u_limit, device=device)
    return C.Controller(cfg)


def summarize(rows, criterion, hold_steps, per_trial, out):
    n = len(rows)
    counts = {k: sum(r[k] for r in rows) for k in ("success", "reached_upright", "strict_success", "hit_rail", "x_watchdog")}
    print(f"\n=== summary ({n} trials, {criterion} criterion, hold {hold_steps} steps = {hold_steps * plant.DT:.1f} s) ===")
    for label, k in (("reached upright (any)", "reached_upright"), (f"SUCCESS ({criterion})", "success"),
                     ("strict success", "strict_success")):
        lo, hi = wilson_ci(counts[k], n)
        print(f"{label:22s}: {counts[k]}/{n} = {100 * counts[k] / n:.1f}%   (95% Wilson CI {100 * lo:.1f}-{100 * hi:.1f}%)")
    print(f"hit rail              : {counts['hit_rail']}/{n}    |x| > {plant.X_WATCHDOG} m (rig watchdog): {counts['x_watchdog']}/{n}")
    print(f"peak |V|              : {max(r['peak_abs_V'] for r in rows):.1f} V (ceiling {plant.V_CEILING:.0f} V), "
          f"saturated steps {100 * np.mean([r['sat_fraction'] for r in rows]):.1f}%")
    print(f"mean inference latency: {np.mean([r['mean_infer_ms'] for r in rows]):.1f} ms per "
          f"{'trial' if per_trial else f'batched ({n})'} step (control period {1000 * plant.DT:.1f} ms)")
    print(f"results written       : {os.path.abspath(out)}")


def main(argv=None):
    p = argparse.ArgumentParser(description="Closed-loop evaluation of the GPT cart-pole controller.")
    p.add_argument("--criterion", choices=("angle", "strict"), default="angle",
                   help="angle: README criterion (default); strict: the old eval's angle + |x| + |theta_dot|")
    p.add_argument("--track", choices=("rail", "none"), default="rail", help="rail: end stops at +-%.3f m; none: the old eval" % plant.TRACK_HALF)
    p.add_argument("--actuator", choices=("ideal", "motor"), default="ideal", help="motor: force -> volts -> motor force, DAC-clipped")
    p.add_argument("--comp", choices=tuple(COMP_DRAG), default="full",
                   help="motor mode's force -> volts compensation: full = back-EMF + friction (the rig default), bemf = back-EMF only")
    p.add_argument("--pendulum", choices=tuple(plant.PENDULUMS), default=plant.PENDULUM)
    p.add_argument("--systems", choices=("rig", "id", "ood", "grid", "sweep"), default="rig",
                   help="rig point; id/ood sampled plants; grid: 27 plants x n starts; sweep: the old 792-plant "
                        "grid_results.csv sweep, one start each")
    p.add_argument("--n", type=int, default=N_IC, help="initial conditions per plant, theta0 = pi + linspace(-1, 1, n); "
                                                      "for id/ood also the number of sampled plants")
    p.add_argument("--episode-s", type=float, default=EPISODE_S)
    p.add_argument("--hold-s", type=float, default=HOLD_S, help="consecutive settled seconds that count as success")
    p.add_argument("--backend", default="torch", help="torch, or the path of an .onnx export (CPU)")
    p.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT, help=".pt file or run directory")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--u-limit", type=float, default=50.0, help="|u| clamp on the command, N")
    p.add_argument("--seed", type=int, default=0, help="for the id/ood plant sample")
    p.add_argument("--out", default=os.path.join(ROOT, "data", "eval_results.csv"))
    p.add_argument("--render", action="store_true", help="pygame window of the first trial of each batch")
    p.add_argument("--per-trial", action="store_true", help="B = 1 loops, bit-faithful to the old per-episode loop")
    p.add_argument("--incontext", metavar="DIR", help="in-context mode: dir of expert.py test files "
                   "(test_{id,ood}_ctx{c}.npz); the model gets the expert's passive prefix of c steps as its "
                   "context and is scored against the expert per context length (the old test12 script)")
    p.add_argument("--dist", choices=("id", "ood"), default="id", help="in-context mode: which test set")
    p.add_argument("--contexts", type=int, nargs="+", default=list(INCONTEXT_CONTEXTS), help="in-context mode")
    args = p.parse_args(argv)

    if args.incontext:
        return main_incontext(args)

    device = args.device if args.backend == "torch" else "cpu"
    ctrl = build_controller(args.backend, device, args.u_limit, args.checkpoint)
    cart, pole, cog, offsets = make_trials(args.systems, args.pendulum, args.n, np.random.default_rng(args.seed))
    ics = initial_states(offsets)
    n_trials = len(ics)
    kw = dict(criterion=args.criterion, track=args.track, actuator=args.actuator, comp=args.comp,
              n_steps=int(round(args.episode_s / plant.DT)), hold_steps=int(round(args.hold_s / plant.DT)),
              device=device, render=make_renderer() if args.render else None)
    print(f"backend {args.backend} ({args.checkpoint if args.backend == 'torch' else 'onnx'}) on {device} | "
          f"{args.criterion} criterion, track {args.track}, actuator {args.actuator} | "
          f"{n_trials} trials ({args.systems}, {args.pendulum} pendulum), {kw['n_steps']} steps, hold {kw['hold_steps']}"
          f"{', per trial' if args.per_trial else ', batched'}")

    batches = [slice(i, i + 1) for i in range(n_trials)] if args.per_trial else [slice(0, n_trials)]
    rows = []
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for sl in batches:
            for row in run_episodes(ctrl, cart[sl], pole[sl], cog[sl], ics[sl], **kw):
                i = len(rows)
                row = {"idx": i, "cartmass": float(cart[i]), "polemass": float(pole[i]), "polelength": float(cog[i]), **row}
                w.writerow(row)
                f.flush()
                rows.append(row)
                print(f"[{i + 1:4d}/{n_trials}] cart={row['cartmass']:.3f} pole={row['polemass']:.3f} cog={row['polelength']:.4f} "
                      f"theta0={row['theta0_deg']:7.2f} deg -> {row['outcome']:8s} | upright {str(row['time_to_upright_s'] or '-'):>6} s  "
                      f"held {row['longest_balance_s']:5.2f} s  peak|x| {row['peak_abs_x_m']:.3f} m  peak|V| {row['peak_abs_V']:5.1f} V")
            if rows[-1]["outcome"] == "quit":
                print("stopped early.")
                break
    summarize(rows, args.criterion, kw["hold_steps"], args.per_trial, args.out)
    return 0


def main_incontext(args):
    device = args.device if args.backend == "torch" else "cpu"
    backend = M.load_checkpoint(resolve_checkpoint(args.checkpoint), device) if args.backend == "torch" else args.backend
    n = args.n if args.n != N_IC else INCONTEXT_N
    out = args.out if args.out != os.path.join(ROOT, "data", "eval_results.csv") \
        else os.path.join(ROOT, "data", f"incontext_{args.dist}.csv")
    print(f"in-context: {args.dist} test set in {args.incontext}, contexts {args.contexts}, {n} systems each, "
          f"track {args.track}, actuator {args.actuator}, |u| <= {args.u_limit} N, {device}")
    rows = []
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=INCONTEXT_FIELDS)
        w.writeheader()
        for c in args.contexts:
            path = os.path.join(args.incontext, f"test_{args.dist}_ctx{c}.npz")
            xs, ys, plants = load_test_set(path, n)
            ctrl = build_controller(backend, device, args.u_limit, max_context=c)
            t0 = time.perf_counter()
            _, _, crows = run_incontext(ctrl, xs, ys, plants, c, track=args.track, actuator=args.actuator, comp=args.comp,
                                        device=device, hold_steps=int(round(args.hold_s / plant.DT)))
            for i, r in enumerate(crows):
                r = {"idx": i, "cartmass": float(plants[0][i]), "polemass": float(plants[1][i]),
                     "polelength": float(plants[2][i]), **r}
                w.writerow(r)
                rows.append(r)
            f.flush()
            print(f"context {c:3d}: {len(crows)} trials in {time.perf_counter() - t0:.0f} s, "
                  f"state MSE {np.mean([r['state_mse'] for r in crows]):.4f}, "
                  f"control MAE {np.mean([r['control_mae'] for r in crows]):.3f} N, "
                  f"held at end {sum(r['held_end'] for r in crows)}/{len(crows)}")
    summarize_incontext(rows, args.dist, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
