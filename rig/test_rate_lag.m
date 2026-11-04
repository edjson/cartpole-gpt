% test_rate_lag.m - measure the command delay the rig wiring actually has.
%
% add_transformer.m moves the command from the control-rate task to the base
% rate through a Rate Transition whose setting depends on the model
% (model_config.m): a force model's 25 ms data has NO actuation delay, so its
% block keeps data integrity only; a volts model was trained with 0 to 1
% control step of delay and gets the deterministic block, exactly one step.
% This builds the same two blocks around the simulation clock and reports the
% age of the value the amplifier sees, in control steps.
%
% Expected: force model at most one base step (about 0.1 control step at
% 25 ms); volts model 1.00 control step.  On the target the inference time
% adds to the force path; README.md says how to check it there.
model_config;                                % MODEL_OUTPUT, CTRL_TS of the exported model
BASE_TS = 0.0025;
deterministic = strcmp(MODEL_OUTPUT, 'volts');
mdl = 'rate_lag';
if bdIsLoaded(mdl), close_system(mdl, 0); end
new_system(mdl);
set_param(mdl, 'Solver', 'FixedStepDiscrete', 'FixedStep', num2str(BASE_TS), ...
    'StopTime', '1.5', 'ReturnWorkspaceOutputs', 'on');

% the simulation time sampled at the base rate: value == time, so the age of a
% held value reads straight off the output.  (A Digital Clock is a discrete
% source with a sample time of its own; the Ramp block has none.)
add_block('simulink/Sources/Digital Clock', [mdl '/clock'], 'SampleTime', num2str(BASE_TS), ...
    'Position', [50 50 80 80]);
% fast -> slow, the way the measured states reach the controller
add_block('simulink/Signal Attributes/Rate Transition', [mdl '/RT to control rate'], ...
    'OutPortSampleTime', num2str(CTRL_TS), 'Position', [140 50 180 80]);
% slow -> fast, the way the command reaches the amplifier (add_transformer.m)
add_block('simulink/Signal Attributes/Rate Transition', [mdl '/RT to base'], ...
    'OutPortSampleTime', num2str(BASE_TS), 'Integrity', 'on', 'Deterministic', ...
    ifelse_onoff(deterministic), 'Position', [240 50 280 80]);
add_line(mdl, 'clock/1', 'RT to control rate/1');
add_line(mdl, 'RT to control rate/1', 'RT to base/1');
for j = 1:2
    add_block('simulink/Sinks/To Workspace', sprintf('%s/out%d', mdl, j), ...
        'VariableName', sprintf('y%d', j), 'SaveFormat', 'Structure With Time', ...
        'SampleTime', num2str(BASE_TS), 'Position', [340 50+60*(j-1) 390 80+60*(j-1)]);
end
add_line(mdl, 'clock/1', 'out1/1');
add_line(mdl, 'RT to base/1', 'out2/1');

out = sim(mdl);
t = out.y2.time;  y = out.y2.signals.values;   % what the amplifier sees
k = find(y > 0, 1);
fprintf('first non-zero output at t = %.4f s  (%.2f control steps)\n', t(k), t(k) / CTRL_TS);
% in each control period, the youngest value the amplifier sees: 0 = no delay,
% one base step = the slow task's result picked up at the next base step,
% one control step = deterministic (unit delay) transfer
age = t - y;
edges = (CTRL_TS:CTRL_TS:1.0)';
lag = zeros(size(edges));
for i = 1:numel(edges)
    in_period = t >= edges(i) - BASE_TS / 2 & t < edges(i) + CTRL_TS - BASE_TS / 2;
    lag(i) = min(age(in_period)) / CTRL_TS;
end
fprintf('age of the held command: median %.2f control steps (min %.2f, max %.2f)\n', ...
    median(lag), min(lag), max(lag));
if deterministic
    if abs(median(lag) - 1) < 0.25
        fprintf('OK: one control step of delay, inside the volts model''s trained 0-1 step range.\n');
    else
        fprintf('MISMATCH: %.2f control steps of delay; the deterministic block should give 1.\n', median(lag));
    end
elseif median(lag) <= 0.15
    fprintf('OK: no control-step delay in the wiring, as the force model''s data assumes.\n');
else
    fprintf('MISMATCH: %.2f control steps of delay; the force model''s data assumes none.\n', median(lag));
end

function s = ifelse_onoff(b)
if b, s = 'on'; else, s = 'off'; end
end
