% test_ort_ctrl.m - parity: sfun_ort_ctrl (C) vs controller.py (ref.csv from make_ref.py).
% Replays the state columns of ref.csv through the S-function at the model's
% period (model_config.m), armed from the first row, and compares the command
% (N or V) and mode with the Python controller's.  Expected: max|du| below
% 1e-3, 0 mode mismatches, status 1 on the first row and MODEL_CONTEXT from
% that row on.  Run build_ort_ctrl first, with the same model's files.
ref = readmatrix('ref.csv');                 % step, x, x_dot, theta, theta_dot, u (N or V), mode
N = size(ref, 1);
model_config;                                % CTRL_TS, MODEL_CONTEXT of the exported model
t = (0:N-1)' * CTRL_TS;
ORT_DIR = uint8([pwd 0]);
ORT_THREADS = 0;
ORT_SPIN = 1;

mdl = 'ort_parity';
if bdIsLoaded(mdl), close_system(mdl, 0); end
new_system(mdl);
set_param(mdl, 'Solver', 'FixedStepDiscrete', 'FixedStep', num2str(CTRL_TS), ...
    'StopTime', num2str(t(end)), 'ReturnWorkspaceOutputs', 'on');
add_block('simulink/User-Defined Functions/S-Function', [mdl '/ctrl'], ...
    'FunctionName', 'sfun_ort_ctrl', 'Parameters', 'ORT_DIR, ORT_THREADS, ORT_SPIN');
for i = 1:4
    add_block('simulink/Sources/From Workspace', sprintf('%s/in%d', mdl, i), ...
        'VariableName', sprintf('[t ref(:,%d)]', i + 1), 'SampleTime', num2str(CTRL_TS), ...
        'Interpolate', 'off', 'OutputAfterFinalValue', 'Holding final value');
    add_line(mdl, sprintf('in%d/1', i), sprintf('ctrl/%d', i));
end
add_block('simulink/Sources/Constant', [mdl '/en'], 'Value', '1', 'SampleTime', num2str(CTRL_TS));
add_line(mdl, 'en/1', 'ctrl/5');
names = {'u_c', 'mode_c', 'status_c'};
for j = 1:3
    add_block('simulink/Sinks/To Workspace', sprintf('%s/out%d', mdl, j), ...
        'VariableName', names{j}, 'SaveFormat', 'Array');
    add_line(mdl, sprintf('ctrl/%d', j), sprintf('out%d/1', j));
end

out = sim(mdl);
du = abs(out.u_c - ref(:, 6));
mismatches = nnz(out.mode_c ~= ref(:, 7));
fprintf('rows %d   max|du| %.3g   mean|u| %.3g   mode mismatches %d   status first/last %d/%d\n', ...
    N, max(du), mean(abs(ref(:, 6))), mismatches, out.status_c(1), out.status_c(end));
if max(du) < 1e-3 && mismatches == 0 && out.status_c(1) == 1 && out.status_c(end) == min(N, MODEL_CONTEXT)
    fprintf('OK: the S-function reproduces controller.py\n');
else
    fprintf('MISMATCH: do not run this build on the hardware (see ort_ctrl.log)\n');
end
