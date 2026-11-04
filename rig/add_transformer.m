% add_transformer.m - copy of hardwareSuccess with the transformer block wired in.
% Leaves ip02_transformer open and UNSAVED.  Look it over, then: save_system('ip02_transformer')
%
% Signal path, left to right:
%   [xc; alpha; xc_dot; alpha_dot] (base rate) -> RT to the control rate (fast -> slow, ZOH)
%   -> alpha sign -> Demux -> sfun_ort_ctrl(x, x_dot, theta, theta_dot, ARM) -> u, mode, status
% then, by MODEL_OUTPUT (model_config.m, written by export_onnx.py for the model):
%   'force'  u (N) -> RT to base rate (data integrity only) -> F_TO_V -> + KV_COMP * xc_dot
%            -> saturation +-V_LIMIT -> Amplifier Voltage Limit (the block the LQR used to drive)
%   'volts'  u (V) -> RT to base rate (DETERMINISTIC) -> saturation +-V_LIMIT -> Amplifier Voltage Limit
%
% Rate transitions.  A force model's data (25 ms) has NO actuation delay: the
% force chosen at state k acts from state k on, so its slow -> fast block is
% not deterministic (a deterministic one is a unit delay at the slow rate);
% the base-rate task picks the new force up as soon as the controller has
% computed it, and the force -> volts conversion runs at the base rate so the
% back-EMF term uses the live cart speed.  A volts model was trained with a
% delay of 0 to 1 control step, so it gets the deterministic block: exactly one
% step, inside its range, and the same on every run.  test_rate_lag.m measures
% what the blocks do in simulation; README.md says how to check it on the target.
if ~exist('MODEL_OUTPUT', 'var'), model_config; end           % normally set by setup_transformer.m
src = 'ip02_quick_start_hardwareSuccess';
mdl = 'ip02_transformer';
BASE_TS = 0.0025;                                           % CTRL_TS (25 or 75 ms) must be a whole multiple of it
if bdIsLoaded(mdl), close_system(mdl, 0); end
copyfile([src '.slx'], [mdl '.slx'], 'f');
try
    load_system(mdl);
catch e
    disp(e.message);   % without QUARC (your PC) the load callback errors; the model still loads
end
if ~bdIsLoaded(mdl), error('model did not load'); end
if ~exist('ORT_DIR', 'var'), ORT_DIR = uint8([pwd 0]); ORT_THREADS = 0; ORT_SPIN = 0; end   % block needs these to show its 5 inputs

h = @(sid) Simulink.ID.getHandle([mdl ':' num2str(sid)]);   % find blocks by SID, not by their odd names
P = @(blk) get_param(blk, 'PortHandles');
b = find_system(mdl, 'SearchDepth', 1, 'Type', 'Block');
pos = cell2mat(get_param(b, 'Position'));
x0 = min(pos(:, 1));
y0 = max(pos(:, 4)) + 100;                                  % new blocks go in a strip below the old diagram
at = @(c, r) [x0 + 170*c, y0 + 110*r, x0 + 170*c + 110, y0 + 110*r + 60];

set_param(mdl, 'FixedStep', num2str(BASE_TS));

% 1. unhook the LQR from the plant
lim = h(217);                                               % Amplifier Voltage Limit
delete_line(get_param(P(lim).Inport(1), 'Line'));

% 2. inside the plant: ARM drives the Switch instead of the upright latch
plt = h(228);                                               % SIP + IP02: Actual Plant
sw = h(284);                                                % Switch 'Threshold=0.5'
delete_line(get_param(P(sw).Inport(2), 'Line'));
sp = get_param(sw, 'Position');
armIn = add_block('simulink/Sources/Constant', [getfullname(plt) '/ARM'], 'Value', 'ARM', ...
    'SampleTime', num2str(BASE_TS), 'Position', [sp(1) - 110, sp(4) + 20, sp(1) - 50, sp(4) + 50]);
add_line(getfullname(plt), P(armIn).Outport(1), P(sw).Inport(2));

% 3. measured states -> control rate -> alpha sign -> controller
mux1 = h(226);                                              % [xc; alpha; xc_dot; alpha_dot]
rtIn = add_block('simulink/Signal Attributes/Rate Transition', [mdl '/RT to control rate'], ...
    'OutPortSampleTime', 'CTRL_TS', 'Position', at(0, 0)); % fast -> slow: a protected zero-order hold
sgn = add_block('simulink/Math Operations/Gain', [mdl '/alpha sign'], ...
    'Gain', '[1; SIGN_ALPHA; 1; SIGN_ALPHA]', 'Multiplication', 'Element-wise(K.*u)', 'Position', at(1, 0));
dmx = add_block('simulink/Signal Routing/Demux', [mdl '/Demux X'], 'Outputs', '4', 'Position', at(2, 0));
ctl = add_block('simulink/User-Defined Functions/S-Function', [mdl '/Transformer Controller'], ...
    'FunctionName', 'sfun_ort_ctrl', 'Parameters', 'ORT_DIR, ORT_THREADS, ORT_SPIN', ...
    'Position', [x0 + 510, y0, x0 + 640, y0 + 170]);
arm = add_block('simulink/Sources/Constant', [mdl '/ARM'], 'Value', 'ARM', ...
    'SampleTime', 'CTRL_TS', 'Position', at(2, 1));
add_line(mdl, P(mux1).Outport(1), P(rtIn).Inport(1));
add_line(mdl, P(rtIn).Outport(1), P(sgn).Inport(1));
add_line(mdl, P(sgn).Outport(1), P(dmx).Inport(1));
add_line(mdl, P(dmx).Outport(1), P(ctl).Inport(1));        % x
add_line(mdl, P(dmx).Outport(3), P(ctl).Inport(2));        % x_dot
add_line(mdl, P(dmx).Outport(2), P(ctl).Inport(3));        % theta
add_line(mdl, P(dmx).Outport(4), P(ctl).Inport(4));        % theta_dot
add_line(mdl, P(arm).Outport(1), P(ctl).Inport(5));        % enable

% 4. the command to the amplifier.
if strcmp(MODEL_OUTPUT, 'volts')
    % A volts model was trained with an actuation delay of 0 to 1 control
    % step, so the deterministic Rate Transition (exactly one step: the volts
    % chosen at step k act over step k+1, initial output 0 V) is inside its
    % training range and the same on every run.  No force -> volts stage.
    rtOut = add_block('simulink/Signal Attributes/Rate Transition', [mdl '/RT to base rate'], ...
        'OutPortSampleTime', num2str(BASE_TS), 'Integrity', 'on', 'Deterministic', 'on', ...
        'InitialCondition', '0', 'Position', at(4, 0));
    sat = add_block('simulink/Discontinuities/Saturation', [mdl '/V limit'], ...
        'UpperLimit', 'V_LIMIT', 'LowerLimit', '-V_LIMIT', 'Position', at(7, 0));
    add_line(mdl, P(ctl).Outport(1), P(rtOut).Inport(1));
    add_line(mdl, P(rtOut).Outport(1), P(sat).Inport(1));
    add_line(mdl, P(sat).Outport(1), P(lim).Inport(1));
else
    % force (N) -> volts at the base rate, with no control-step delay.  The
    % Rate Transition's initial output (default 0) is 0 N until the first result.
    rtOut = add_block('simulink/Signal Attributes/Rate Transition', [mdl '/RT to base rate'], ...
        'OutPortSampleTime', num2str(BASE_TS), 'Integrity', 'on', 'Deterministic', 'off', ...
        'Position', at(4, 0));
    f2v = add_block('simulink/Math Operations/Gain', [mdl '/F to V'], 'Gain', 'F_TO_V', 'Position', at(5, 0));
    dmxF = add_block('simulink/Signal Routing/Demux', [mdl '/Demux X fast'], 'Outputs', '4', 'Position', at(4, 1));
    kv = add_block('simulink/Math Operations/Gain', [mdl '/drag comp'], 'Gain', 'KV_COMP', 'Position', at(5, 1));
    sm = add_block('simulink/Math Operations/Sum', [mdl '/F to V sum'], 'Inputs', '++', 'Position', at(6, 0));
    sat = add_block('simulink/Discontinuities/Saturation', [mdl '/V limit'], ...
        'UpperLimit', 'V_LIMIT', 'LowerLimit', '-V_LIMIT', 'Position', at(7, 0));
    add_line(mdl, P(ctl).Outport(1), P(rtOut).Inport(1));
    add_line(mdl, P(rtOut).Outport(1), P(f2v).Inport(1));
    add_line(mdl, P(f2v).Outport(1), P(sm).Inport(1));
    add_line(mdl, P(mux1).Outport(1), P(dmxF).Inport(1));
    add_line(mdl, P(dmxF).Outport(3), P(kv).Inport(1));        % xc_dot at the base rate
    add_line(mdl, P(kv).Outport(1), P(sm).Inport(2));
    add_line(mdl, P(sm).Outport(1), P(sat).Inport(1));
    add_line(mdl, P(sat).Outport(1), P(lim).Inport(1));
end

% 5. watch it, and stop the model if the block reports an error
mx = add_block('simulink/Signal Routing/Mux', [mdl '/Mux ctrl'], 'Inputs', '3', 'Position', at(4, 2));
sc = add_block('simulink/Sinks/Scope', [mdl '/u mode status'], 'Position', at(5, 2));
scV = add_block('simulink/Sinks/Scope', [mdl '/V to amp'], 'Position', at(7, 1));
cmp = add_block('simulink/Logic and Bit Operations/Compare To Constant', [mdl '/status < 0'], ...
    'relop', '<', 'const', '0', 'Position', at(4, 3));
stp = add_block('simulink/Sinks/Stop Simulation', [mdl '/Stop on error'], 'Position', at(5, 3));
for k = 1:3
    add_line(mdl, P(ctl).Outport(k), P(mx).Inport(k));
end
add_line(mdl, P(mx).Outport(1), P(sc).Inport(1));
add_line(mdl, P(sat).Outport(1), P(scV).Inport(1));
add_line(mdl, P(ctl).Outport(3), P(cmp).Inport(1));
add_line(mdl, P(cmp).Outport(1), P(stp).Inport(1));

fprintf('add_transformer: edits done on %s, NOT saved\n', mdl);
