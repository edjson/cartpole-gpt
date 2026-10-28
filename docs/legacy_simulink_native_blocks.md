# Legacy Simulink "Transformer Controller" (ONNX Model Predict block)

Recovered from `current_cartpole/Lab 1 - Position Control/Code/s_ip02_position.mdl`
(the 25 ms attempt).  The subsystem fed Simulink's ONNX Model Predict block
(Deep Learning Toolbox) with two ring buffers built in MATLAB Function
blocks.  All five bodies, verbatim.  Settings were already 25 ms, context
50, control scale 10, FORCE output.

Note the differences from `controller.py`: the buffers start full of
zeros (the Python controller grows its window from 1 to 50 states), and the
decode block returns `mode = argmax - 2` clipped at 0 (MATLAB max() is
1-based, so this equals Python's `argmax - 1`).

```matlab
% --- MATLAB Function1 (top level): Python-in-MATLAB bridge, superseded ---
function [Vm, theta, mode] = fcn(x, x_dot)
%#codegen
coder.extrinsic('getctrl');
F  = 0; th = 0; md = 0;
[F, th, md] = getctrl(x, x_dot);
Fc = min(max(F, -41), 41);
Vm = 0.5792*Fc + 6.98*x_dot;      % force -> volts, back-EMF + Beq compensation
Vm = min(max(Vm, -24), 24);
theta = th; mode = md;
end

% --- Pole Model/MATLAB Function: virtual pole dead-reckoned from the cart ---
function [theta, theta_dot] = fcn(x_dot)
%#codegen
persistent th thd prev_xdot init
if isempty(init)
    th = single(pi + 0.3); thd = single(0); prev_xdot = single(0); init = true;
end
DT = single(0.025); G = single(9.81); L = single(0.1778);
a_cart = (single(x_dot) - prev_xdot) / DT;
prev_xdot = single(x_dot);
for k = 1:2
    h = DT / 2;
    acc = (G*sin(th) - a_cart*cos(th)) / ((4/3)*L);
    thd = thd + h*acc;
    th  = th  + h*thd;
end
th = mod(th + single(pi), single(2*pi)) - single(pi);
theta = th; theta_dot = thd;
end

% --- Transformer Controller/MATLAB Function2: features ---
function f = fcn(x, x_dot, theta, theta_dot)
%#codegen
f = single([x, x_dot/2, cos(theta), sin(theta), theta_dot/25]);
end

% --- Transformer Controller/MATLAB Function3: state buffer (50 x 5) ---
function buf = fcn(f)
%#codegen
persistent B
if isempty(B)
    B = zeros(50, 5, 'single');
end
B = [B(2:end, :); single(f)];
buf = B;
end

% --- Transformer Controller/MATLAB Function4: control buffer (50 x 2) ---
function cbuf = fcn(u, mode)
%#codegen
persistent C
if isempty(C)
    C = zeros(50, 2, 'single');
end
C = [C(2:end, :); single([u/10, mode + 1])];
cbuf = C;
end

% --- Transformer Controller/MATLAB Function5: decode ---
function [u, mode] = fcn(cp, sl)
%#codegen
u = double(cp(1, end, 1));
[~, i] = max(squeeze(sl(1, end, :)));
mode = double(i) - 2;
if mode < 0
    mode = 0;
end
end
```

The block "ONNX Model Predict" (Reference block, SID 73) took `buf` (1x50x5)
and `cbuf` (1x50x2) and returned `cp` and `sl`.  The control buffer fed the
model's control for the newest state as the previous u (not a zero row);
the Python controller pads the newest row with zeros.  Both details are
why the C S-function (rig/ort_ctrl.c) is the primary path: it reproduces
controller.py exactly.
