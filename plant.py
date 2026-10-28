"""plant.py - Quanser IP02 cart-pole dynamics.  The one source of truth.

Everything that integrates the cart-pole (expert.py, eval.py, the tests)
imports this module.  Nothing else may contain the equations of motion.

State      [x, x_dot, theta, theta_dot]   m, m/s, rad, rad/s
           theta = 0 is UPRIGHT, theta = pi is hanging.
Control    cart force F in newtons, held for one control period DT.
Integrator one RK4 step per control period (the exact integrator checkpoint
           216696 was trained against and the archived CSVs were produced
           with); `substeps` is there for stiffer settings and is 1 by default.

The model is the OpenAI-gym cart-pole (massless rod, point mass at the pole's
centre of gravity, `pole_cog` = pivot to CoG = half the full rod length).  The
pendulum's own inertia Jp and damping Bp from the Quanser manual are NOT in
the equations - they are recorded here so the sim-to-real gap is explicit.

Units of the rig are also here (force <-> motor volts, rail, watchdogs) so
eval.py can report what a commanded force would mean on the hardware, but
the force -> volts conversion itself happens on the rig (rig/), never inside
the model or the controller.
"""

import math

import numpy as np
import torch

# --------------------------------------------------------------------------
# timing
# --------------------------------------------------------------------------
G = 9.81
DT = 0.025                      # s, control period (40 Hz)

# --------------------------------------------------------------------------
# Quanser IP02 + single inverted pendulum (SIP)
# Source: Quanser SIP/SPG User Manual table 3.1 (pendulums), config_ip02.m
# NO_LOAD (cart), setup_ip02_sip.m (watchdogs).
# --------------------------------------------------------------------------
CART_MASS = 0.57                # kg, Mc, IP02 cart with 3 cable connectors

PENDULUMS = {
    #            mass [kg]  pivot->CoG [m]  full length [m]
    "medium": dict(mass=0.127, cog=0.1778, length=0.3365),
    "long":   dict(mass=0.230, cog=0.3302, length=0.6413),
}
PENDULUM = "medium"             # what the current model targets
POLE_MASS = PENDULUMS[PENDULUM]["mass"]
POLE_COG = PENDULUMS[PENDULUM]["cog"]
POLE_LENGTH = PENDULUMS[PENDULUM]["length"]
BP = 0.0024                     # N.m.s/rad, pendulum viscous damping (NOT modelled)
JP_MEDIUM = 1.20e-3             # kg.m^2 about the CoG (NOT modelled; gym model uses rod inertia)

TRACK_USABLE = 0.814            # m, Tc, cart travel end to end
TRACK_HALF = TRACK_USABLE / 2   # m, +-0.407 m end stops for the cart centre
X_WATCHDOG = 0.3                # m, X_MAX, the rig's cart-position watchdog
ALPHA_WATCHDOG = math.radians(20.0)   # rad, ALPHA_MAX, the rig's angle watchdog (upright only)

# --------------------------------------------------------------------------
# motor (config_ip02.m).  The rig commands VOLTS; the model commands FORCE.
# --------------------------------------------------------------------------
_K_IN2M = 0.0254
_K_OZ2N = 0.2780139
_K_RDPS2RPM = 60.0 / (2.0 * math.pi)
RM = 2.6                                    # ohm, armature resistance
KT = 1.088 * _K_OZ2N * _K_IN2M              # N.m/A, torque constant (7.683e-3)
KM = 0.804e-3 * _K_RDPS2RPM                 # V.s/rad, back-EMF constant (7.678e-3)
KG = 3.71                                   # gearbox ratio
ETA_G = 1.0                                 # gearbox efficiency
ETA_M = 1.0                                 # motor efficiency
R_MP = 0.5 / 2 * _K_IN2M                    # m, motor pinion radius (6.35e-3)
JM = 5.523e-5 * _K_OZ2N * _K_IN2M           # kg.m^2, rotor inertia (3.9e-7)
BEQ = 4.3                                   # N.s/m, cart viscous damping, NO_LOAD

FORCE_PER_VOLT = ETA_G * KG * ETA_M * KT / (RM * R_MP)            # 1.7265 N/V
KV_BEMF = ETA_G * KG ** 2 * KT * KM * ETA_M / (RM * R_MP ** 2)    # 7.744 N/(m/s)
JEQ = CART_MASS + ETA_G * KG ** 2 * JM / R_MP ** 2                # 0.7031 kg

V_MAX_DAC = 10.0                # V, Q2-USB / MultiQ DAC range
V_MAX_AMP = 24.0                # V, VoltPAQ
V_CEILING = min(V_MAX_AMP, V_MAX_DAC)   # V, what the rig can actually command

# the force bound the expert designs for.  15 N is 8.7 V at standstill, inside
# the 10 V DAC ceiling with the cart at rest; the back-EMF term eats into it
# once the cart moves (see force_to_volts).
FORCE_LIMIT = 15.0

# --------------------------------------------------------------------------
# plant parameter ranges the datasets are drawn from (generate_dataset at
# 95c9a3d).  "cart" is the bare cart mass, as in the checkpoint's data.
# --------------------------------------------------------------------------
SYSTEM_RANGES = {
    "id":  dict(cart=(0.45, 0.70), pole=(0.09, 0.17), cog=(0.13, 0.23)),
    "ood": dict(cart=(0.30, 0.45), pole=(0.05, 0.09), cog=(0.08, 0.13)),
}


def rig_system(pendulum=PENDULUM):
    """(cart_mass, pole_mass, pole_cog) of the rig with the given pendulum."""
    p = PENDULUMS[pendulum]
    return CART_MASS, p["mass"], p["cog"]


def sample_systems(n, dist="id", rng=None):
    """n plants drawn uniformly from SYSTEM_RANGES[dist].

    Returns three float64 arrays (cart_mass, pole_mass, pole_cog), the same
    sampling the archived datasets used (np.random.uniform per parameter)."""
    rng = np.random if rng is None else rng
    r = SYSTEM_RANGES[dist]
    return (rng.uniform(*r["cart"], size=n),
            rng.uniform(*r["pole"], size=n),
            rng.uniform(*r["cog"], size=n))


# --------------------------------------------------------------------------
# dynamics.  state is [..., 4]; force and the three parameters broadcast
# against the leading dims, so this serves one state or a batch.
# --------------------------------------------------------------------------
def deriv(state, force, cart_mass, pole_mass, pole_cog):
    """d/dt [x, x_dot, theta, theta_dot] under cart force `force` (N)."""
    x_dot = state[..., 1]
    theta = state[..., 2]
    theta_dot = state[..., 3]
    cos_t = torch.cos(theta)
    sin_t = torch.sin(theta)
    total = cart_mass + pole_mass
    temp = (force + sin_t * pole_cog * pole_mass * theta_dot ** 2) / total
    theta_acc = (G * sin_t - cos_t * temp) / (
        pole_cog * (4.0 / 3.0 - pole_mass * cos_t ** 2 / total)
    )
    x_acc = temp - pole_mass * pole_cog * theta_acc * cos_t / total
    return torch.stack([x_dot, x_acc, theta_dot, theta_acc], dim=-1)


def rk4_step(state, force, cart_mass, pole_mass, pole_cog, dt=DT, substeps=1):
    """Advance one control period with `force` held (zero-order hold)."""
    if not torch.is_tensor(force):
        force = torch.as_tensor(force, dtype=state.dtype, device=state.device)
    else:
        force = force.to(state.dtype)
    h = dt / substeps
    for _ in range(substeps):
        k1 = deriv(state, force, cart_mass, pole_mass, pole_cog)
        k2 = deriv(state + 0.5 * h * k1, force, cart_mass, pole_mass, pole_cog)
        k3 = deriv(state + 0.5 * h * k2, force, cart_mass, pole_mass, pole_cog)
        k4 = deriv(state + h * k3, force, cart_mass, pole_mass, pole_cog)
        state = state + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    return state


def clamp_track(state, half=TRACK_HALF):
    """Hard end stops: the cart cannot leave [-half, half] and loses the
    velocity component that points into the stop (the old viewer's
    enforce_track_limits, batched)."""
    x = state[..., 0]
    x_dot = state[..., 1]
    over = x > half
    under = x < -half
    x = torch.where(over, torch.full_like(x, half), x)
    x = torch.where(under, torch.full_like(x, -half), x)
    x_dot = torch.where(over, torch.clamp(x_dot, max=0.0), x_dot)
    x_dot = torch.where(under, torch.clamp(x_dot, min=0.0), x_dot)
    return torch.stack([x, x_dot, state[..., 2], state[..., 3]], dim=-1)


# --------------------------------------------------------------------------
# motor equation: what a commanded force means in volts on the rig, and what
# a voltage does to the cart.  Only eval.py and rig/ use these.
# --------------------------------------------------------------------------
def force_to_volts(force, x_dot, drag=KV_BEMF, kf=FORCE_PER_VOLT):
    """Volts that produce cart force `force` at cart speed `x_dot`.

    drag = KV_BEMF (default) cancels the back-EMF only - the rig's own
    compensation in rig/setup_transformer.m.  Pass drag = KV_BEMF + BEQ to
    cancel the viscous friction as well (quanser_plant.m did that)."""
    return (force + drag * x_dot) / kf


def motor_force(volts, x_dot, kf=FORCE_PER_VOLT, beq=BEQ):
    """Net cart force for an applied voltage: F = kf*V - (KV_BEMF + Beq)*x_dot."""
    return kf * volts - (KV_BEMF + beq) * x_dot


def deriv_volts(state, volts, cart_mass, pole_mass, pole_cog, kf=FORCE_PER_VOLT, beq=BEQ):
    """deriv() with the motor in the loop; the drag depends on x_dot so the
    force is recomputed at every RK4 stage."""
    force = motor_force(volts, state[..., 1], kf, beq)
    return deriv(state, force, cart_mass, pole_mass, pole_cog)


def rk4_step_volts(state, volts, cart_mass=JEQ, pole_mass=POLE_MASS, pole_cog=POLE_COG,
                   kf=FORCE_PER_VOLT, beq=BEQ, dt=DT, substeps=1):
    """One control period with `volts` held on the motor.  The cart inertia
    is JEQ (cart mass + reflected rotor inertia), not the bare cart mass."""
    if not torch.is_tensor(volts):
        volts = torch.as_tensor(volts, dtype=state.dtype, device=state.device)
    else:
        volts = volts.to(state.dtype)
    h = dt / substeps
    for _ in range(substeps):
        k1 = deriv_volts(state, volts, cart_mass, pole_mass, pole_cog, kf, beq)
        k2 = deriv_volts(state + 0.5 * h * k1, volts, cart_mass, pole_mass, pole_cog, kf, beq)
        k3 = deriv_volts(state + 0.5 * h * k2, volts, cart_mass, pole_mass, pole_cog, kf, beq)
        k4 = deriv_volts(state + h * k3, volts, cart_mass, pole_mass, pole_cog, kf, beq)
        state = state + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    return state


# --------------------------------------------------------------------------
# angles
# --------------------------------------------------------------------------
def wrap_pi(theta):
    """Wrap to (-pi, pi]."""
    if torch.is_tensor(theta):
        return (theta + math.pi) % (2 * math.pi) - math.pi
    return (np.asarray(theta) + math.pi) % (2 * math.pi) - math.pi


def angle_from_upright(theta):
    """|angle| to the nearest upright, in radians."""
    if torch.is_tensor(theta):
        return torch.abs(wrap_pi(theta))
    return np.abs(wrap_pi(theta))


def nearest_upright(theta):
    """The upright equilibrium angle (multiple of 2*pi) nearest to theta."""
    if torch.is_tensor(theta):
        return 2 * math.pi * torch.round(theta / (2 * math.pi))
    return 2 * math.pi * np.round(np.asarray(theta) / (2 * math.pi))
