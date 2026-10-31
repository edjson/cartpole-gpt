% setup_transformer.m - Quanser setup, then the transformer-controller settings.
% setup_ip02_sip starts with "clear all", so it has to run first.
setup_ip02_sip;
ALPHA_LIM_ENABLE = 0;                               % swing-up leaves the +-20 deg window on purpose
ARM = 0;                                            % 0 = motor gated off; set 1 in external mode to hand over
SIGN_ALPHA = -sign(B(3) * B(4));                    % theta = SIGN_ALPHA * alpha; confirm with the hand-tilt test (README)
CTRL_TS = 0.025;                                    % controller period (s) = the data's dt; the base step must divide it
U_LIMIT = 50;                                       % N, the controller's own clamp (U_CLIP in ort_ctrl.c); for the record
% The model commands cart FORCE in newtons; the amplifier takes volts.  The
% diagram applies V = F_TO_V * F + KV_COMP * x_dot (add_transformer.m):
F_TO_V  = Rm * r_mp / (eta_g * Kg * eta_m * Kt);    % volts per newton of cart force (0.5792 V/N)
KV_COMP = Kg * Km / r_mp + Beq * F_TO_V;            % back-EMF AND cart friction (6.98 V/(m/s), the Lab-1 block's value).
                                                    % The data has no friction: with back-EMF only (Kg*Km/r_mp, 4.49) the
                                                    % uncompensated Beq took the sim from 14/16 to 0/16 (eval.py --comp bemf).
                                                    % Beq = 4.3 is Quanser's nominal NO_LOAD value: measure it on this rig.
V_LIMIT = min(VMAX_AMP, K_AMP * VMAX_DAC);          % V; the 10 V DAC ceiling = 17 N at standstill.  FIRST RUNS: set
                                                    % V_LIMIT = 5 (8.6 N at standstill, less once the cart moves: the sim's
                                                    % rig-point runs peak at 3.7-5.6 V, so 5 V clips the swing-up but shows
                                                    % the signs and the direction safely; README.md)
JEQ     = Jeq;                                      % cart inertia incl. the rotor (0.7031 kg); the data used Mc = 0.57
ORT_DIR = uint8([pwd 0]);                           % folder holding onnxruntime.dll and cartpole_transformer.onnx
ORT_THREADS = 0;                                    % 0 = ONNX Runtime default; ort_latency.py says what is best here
ORT_SPIN = 1;                                       % idle worker threads spin (lower, steadier latency; costs CPU)
fprintf('SIGN_ALPHA %d   Ts %g s   V_LIMIT %g V (%.1f N at standstill)   Jeq %.4f kg   ceiling %g V\n', ...
    SIGN_ALPHA, CTRL_TS, V_LIMIT, V_LIMIT / F_TO_V, Jeq, min(VMAX_AMP, K_AMP * VMAX_DAC));
fprintf('F_TO_V %.4f V/N   KV_COMP %.3f V/(m/s)   U_LIMIT %g N\n', F_TO_V, KV_COMP, U_LIMIT);
