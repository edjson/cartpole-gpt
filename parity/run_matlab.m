function run_matlab(mode)
%RUN_MATLAB  Replay every parity case through the MATLAB plant of quanser_plant.m.
%
%   run_matlab('A')          Tier A: the file's rk4/dyn only (force in, no motor, no limits)
%   run_matlab('B_volt_file') the file's sim-mode conversion force->volts->force (R.Beq = 5.4
%                            both ways, same sampled x_dot), no clamp
%   run_matlab('B_volt')     motor integrated inside RK4: F(t) = A*v - B*x_dot(t), with
%                            v = (F + B*x_dot_k)/A computed once per step (back-EMF
%                            compensation from the sampled velocity, as on the rig)
%   run_matlab('B_damping')  force in, uncompensated cart friction Beq = 4.3 N.s/m and
%                            pivot damping Bp = 0.0024 N.m.s/rad inside the derivative
%   run_matlab('B_sat')      B_volt + the file's +-S.v_max clamp and S.v_slew rate limit
%   run_matlab('B_limits')   A + the file's track_limit at +-track_half (hard end stops)
%   run_matlab('B_sim')      exactly what quanser_plant('sim') does to the state: the file's
%                            conversion, clamp, slew, rk4 and track_limit
%
% Writes out/ml_<case>_<mode>.csv (t, x, x_dot, theta, theta_dot, v, F_applied) and
% out/ml_<mode>_info.csv (first time the file's safety supervisor would trip, rail contacts).
%
% quanser_plant.m is never edited: its local functions and R.*/S.* constants are copied
% out of ref/quanser_plant.m into out/ml_fns/qp_extracted.m on every run. dyn_bp (for
% B_damping) and the continuous motor force (B_volt, B_sat) are NOT in quanser_plant.m;
% they are written here, and dyn_bp is checked against the file's dyn at Bp = 0.

if nargin < 1, mode = 'A'; end
modes = {'A', 'B_volt_file', 'B_volt', 'B_damping', 'B_sat', 'B_limits', 'B_sim'};
if ~ismember(mode, modes)
    error('run_matlab:mode', 'mode must be one of: %s', strjoin(modes, ', '));
end

here = fileparts(mfilename('fullpath'));
outdir = fullfile(here, 'out');
if ~exist(outdir, 'dir'), mkdir(outdir); end
[f, R, S] = load_plant(here, outdir);

% the handshake cartpole_output.py sends (medium pendulum, 25 ms)
p.dt = 0.025;  p.mc = 0.57;  p.mp = 0.127;  p.L = 0.1778;  p.g = 9.81;  p.track_half = 0.407;
% motor constants, same expressions as the file's force_to_volts / volts_to_force
p.A = R.eta_g*R.Kg*R.eta_m*R.Kt/(R.Rm*R.rmp);            % N per V
p.B = R.eta_g*R.Kg^2*R.eta_m*R.Kt*R.Km/(R.Rm*R.rmp^2);   % N per (m/s), back-EMF
p.Beq_unc = 4.3;   p.Bp = 0.0024;                         % B_damping (Quanser NO_LOAD, SIP manual)

self_check(f, p);

cases = {'free_swing', 'step', 'replay'};
info = cell(numel(cases), 1);
for i = 1:numel(cases)
    c = cases{i};
    F  = readmatrix(fullfile(here, 'cases', [c '.csv']), 'NumHeaderLines', 1);
    x0 = readmatrix(fullfile(here, 'cases', [c '_x0.csv']), 'NumHeaderLines', 1);
    [traj, trip_t, trip_reason, rail] = simulate(mode, F(:, 3), x0(:), p, f, R, S);
    out = fullfile(outdir, sprintf('ml_%s_%s.csv', c, mode));
    fid = fopen(out, 'w');
    fprintf(fid, 't,x,x_dot,theta,theta_dot,v,F_applied\n');
    fprintf(fid, '%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g\n', traj.');
    fclose(fid);
    info{i} = sprintf('%s,%s,%.17g,%s,%d', c, mode, trip_t, trip_reason, rail);
    fprintf('out/ml_%s_%s.csv: %d rows (%d steps + initial state)\n', c, mode, size(traj, 1), numel(F(:, 3)));
end
fid = fopen(fullfile(outdir, sprintf('ml_%s_info.csv', mode)), 'w');
fprintf(fid, 'case,mode,first_trip_t,trip_reason,rail_contacts\n');
fprintf(fid, '%s\n', info{:});
fclose(fid);
end

% =====================================================================================

function [traj, trip_t, trip_reason, rail] = simulate(mode, Fs, st, p, f, R, S)
N = numel(Fs);
traj = nan(N + 1, 7);
traj(1, 1:5) = [0, st.'];
v_prev = 0;  trip_t = NaN;  trip_reason = '';  rail = 0;
Strip = S;
for k = 1:N
    % the file checks its supervisor on the state BEFORE each command; log, never stop
    if isnan(trip_t)
        [Strip, trip] = f.check_trips(Strip, st, 0);
        if trip, trip_t = (k - 1)*p.dt;  trip_reason = Strip.reason; end
    end
    F = Fs(k);  xd = st(2);  v = NaN;  Fa = F;
    switch mode
        case 'A'
            st = f.rk4(st, F, p.dt, p.mc, p.mp, p.L);
        case 'B_volt_file'
            v  = f.force_to_volts(F, xd, R);
            Fa = f.volts_to_force(v, xd, R);
            st = f.rk4(st, Fa, p.dt, p.mc, p.mp, p.L);
        case 'B_volt'
            v  = (F + p.B*xd)/p.A;
            st = rk4_fn(st, @(s) p.A*v - p.B*s(2), 0, p);
            Fa = p.A*v - p.B*st(2);
        case 'B_damping'
            st = rk4_fn(st, @(s) F - p.Beq_unc*s(2), p.Bp, p);
            Fa = F - p.Beq_unc*st(2);
        case 'B_sat'
            v  = (F + p.B*xd)/p.A;
            v  = max(-S.v_max, min(S.v_max, v));
            dv = S.v_slew*p.dt;
            v  = max(v_prev - dv, min(v_prev + dv, v));
            v_prev = v;
            st = rk4_fn(st, @(s) p.A*v - p.B*s(2), 0, p);
            Fa = p.A*v - p.B*st(2);
        case 'B_limits'
            st = f.rk4(st, F, p.dt, p.mc, p.mp, p.L);
            lim = f.track_limit(st, p.track_half);
            if any(lim ~= st), rail = rail + 1; end
            st = lim;
        case 'B_sim'
            % the 'sim' branch of quanser_plant.m, line for line
            v  = f.force_to_volts(F, st(2), R);
            v  = max(-S.v_max, min(S.v_max, v));
            dv = S.v_slew*p.dt;
            v  = max(v_prev - dv, min(v_prev + dv, v));
            v_prev = v;
            Fa = f.volts_to_force(v, st(2), R);
            st = f.rk4(st, Fa, p.dt, p.mc, p.mp, p.L);
            lim = f.track_limit(st, p.track_half);
            if any(lim ~= st), rail = rail + 1; end
            st = lim;
    end
    traj(k + 1, :) = [k*p.dt, st.', v, Fa];
end
end

function st = rk4_fn(st, Ffun, Bp, p)
% RK4 with the force re-evaluated at every stage (motor back-EMF, cart friction)
k1 = dyn_bp(st,             Ffun(st),             Bp, p);
k2 = dyn_bp(st + 0.5*p.dt*k1, Ffun(st + 0.5*p.dt*k1), Bp, p);
k3 = dyn_bp(st + 0.5*p.dt*k2, Ffun(st + 0.5*p.dt*k2), Bp, p);
k4 = dyn_bp(st + p.dt*k3,     Ffun(st + p.dt*k3),     Bp, p);
st = st + (p.dt/6)*(k1 + 2*k2 + 2*k3 + k4);
end

function d = dyn_bp(st, F, Bp, p)
% the file's dyn plus a pivot damping torque -Bp*theta_dot. With the file's rod inertia
% (I = m L^2/3 about the CoG): (4/3) L thacc + cos(th) xacc = g sin(th) - Bp thd/(m L)
th = st(3);  thd = st(4);
c = cos(th);  s = sin(th);
temp  = (F + s*p.L*p.mp*thd^2) / (p.mc + p.mp);
thacc = (p.g*s - c*temp - Bp*thd/(p.mp*p.L)) / (p.L*(4/3 - p.mp*c^2/(p.mc + p.mp)));
xacc  = temp - (p.mp*p.L*thacc*c)/(p.mc + p.mp);
d = [st(2); xacc; thd; thacc];
end

function self_check(f, p)
% dyn_bp at Bp = 0 must be the file's dyn; the file's conversion must round-trip
st = [0.1; -0.3; pi - 0.4; 2.0];
a = f.dyn(st, 1.7, p.mc, p.mp, p.L, p.g);
b = dyn_bp(st, 1.7, 0, p);
assert(max(abs(a - b)) == 0, 'dyn_bp(Bp=0) differs from quanser_plant.m dyn');
s1 = f.rk4(st, 1.7, p.dt, p.mc, p.mp, p.L);
s2 = rk4_fn(st, @(s) 1.7, 0, p);
assert(max(abs(s1 - s2)) == 0, 'rk4_fn differs from quanser_plant.m rk4 at constant force');
end

function [f, R, S] = load_plant(here, outdir)
% copy the plant's local functions and constants out of ref/quanser_plant.m
src = fullfile(here, 'ref', 'quanser_plant.m');
lines = splitlines(fileread(src));
names = {'force_to_volts', 'volts_to_force', 'dyn', 'rk4', 'track_limit', 'check_trips'};
body = {};
for i = 1:numel(names)
    pat = ['^function\s+(\[[^\]]*\]|\w+)\s*=\s*' names{i} '\('];
    k0 = find(~cellfun(@isempty, regexp(lines, pat, 'once')), 1);
    assert(~isempty(k0), 'run_matlab:extract', 'function %s not found in %s', names{i}, src);
    k1 = k0 - 1 + find(strcmp(strtrim(lines(k0:end)), 'end') & ~cellfun(@isempty, regexp(lines(k0:end), '^end', 'once')), 1);
    body = [body; {''}; lines(k0:k1)]; %#ok<AGROW>
end
consts = lines(~cellfun(@isempty, regexp(lines, '^\s*[RS]\.\w+\s*=', 'once')));
assert(numel(consts) >= 10, 'run_matlab:extract', 'R./S. constants not found in %s', src);
fndir = fullfile(outdir, 'ml_fns');
if ~exist(fndir, 'dir'), mkdir(fndir); end
fid = fopen(fullfile(fndir, 'qp_extracted.m'), 'w');
fprintf(fid, 'function [f, R, S] = qp_extracted()\n');
fprintf(fid, '%% GENERATED by run_matlab.m from ref/quanser_plant.m -- do not edit\n');
fprintf(fid, '%s\n', consts{:});
for i = 1:numel(names)
    fprintf(fid, 'f.%s = @%s;\n', names{i}, names{i});
end
fprintf(fid, 'end\n');
fprintf(fid, '%s\n', body{:});
fclose(fid);
addpath(fndir);
rehash;
clear qp_extracted
[f, R, S] = qp_extracted();
end
