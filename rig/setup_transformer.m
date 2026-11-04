% setup_transformer.m - Quanser setup, then the transformer-controller settings.
% setup_ip02_sip starts with "clear all", so it has to run first.
setup_ip02_sip;
ALPHA_LIM_ENABLE = 0;                               % swing-up leaves the +-20 deg window on purpose
ARM = 0;                                            % 0 = motor gated off; set 1 in external mode to hand over
SIGN_ALPHA = -sign(B(3) * B(4));                    % theta = SIGN_ALPHA * alpha; confirm with the hand-tilt test (README)
model_config;                                       % the exported model's MODEL_OUTPUT, CTRL_TS, U_LIMIT (export_onnx.py)
% A 'force' model commands cart force in newtons; the diagram applies
% V = F_TO_V * F + KV_COMP * x_dot (add_transformer.m).  A 'volts' model was
% trained on the motor, friction and delay: its command goes straight to the
% amplifier and these two gains are not used.
F_TO_V  = Rm * r_mp / (eta_g * Kg * eta_m * Kt);    % volts per newton of cart force (0.5792 V/N)
KV_COMP = Kg * Km / r_mp + Beq * F_TO_V;            % back-EMF AND cart friction (6.98 V/(m/s), the Lab-1 block's value).
                                                    % The data has no friction: with back-EMF only (Kg*Km/r_mp, 4.49) the
                                                    % uncompensated Beq took the sim from 14/16 to 0/16 (eval.py --comp bemf).
                                                    % Beq = 4.3 is Quanser's nominal NO_LOAD value: measure it on this rig.
V_LIMIT = min(VMAX_AMP, K_AMP * VMAX_DAC);          % V; the 10 V DAC ceiling = 17 N at standstill.  FIRST RUNS of a
                                                    % force model: set V_LIMIT = 5 (8.6 N at standstill; README.md)
if strcmp(MODEL_OUTPUT, 'volts')
    V_LIMIT = min(U_LIMIT, V_LIMIT);                % the model's own voltage limit: it was trained for exactly this bound
end
JEQ     = Jeq;                                      % cart inertia incl. the rotor (0.7031 kg); the data used Mc = 0.57
ORT_DIR = uint8([pwd 0]);                           % folder holding onnxruntime.dll and cartpole_transformer.onnx
ORT_THREADS = 0;                                    % 0 = ONNX Runtime default; ort_latency.py says what is best here
ORT_SPIN = 1;                                       % idle worker threads spin (lower, steadier latency; costs CPU)
fprintf('SIGN_ALPHA %d   Ts %g s   V_LIMIT %g V (%.1f N at standstill)   Jeq %.4f kg   ceiling %g V\n', ...
    SIGN_ALPHA, CTRL_TS, V_LIMIT, V_LIMIT / F_TO_V, Jeq, min(VMAX_AMP, K_AMP * VMAX_DAC));
if strcmp(MODEL_OUTPUT, 'volts')
    fprintf('volts model: command straight to the amplifier, U_LIMIT %g V, no force -> volts stage\n', U_LIMIT);
else
    fprintf('force model: F_TO_V %.4f V/N   KV_COMP %.3f V/(m/s)   U_LIMIT %g N\n', F_TO_V, KV_COMP, U_LIMIT);
end
