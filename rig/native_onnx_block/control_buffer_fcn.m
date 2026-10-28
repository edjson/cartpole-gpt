function cbuf = fcn(u_prev, mode_prev)
%#codegen
% Row i is the control taken at the state in row i of the state buffer:
% [u/10, mode + 1] as controller.encode_controls (divided in single, so the
% numbers match bit for bit), and row 50 is the zero row
% for the newest state, which has no control yet (controller.py pads it the
% same way).  u_prev, mode_prev are the decode outputs of the previous step
% through a Unit Delay; nothing is inserted on the first step because there
% was no previous step.
persistent C started
if isempty(C)
    C = zeros(50, 2, 'single');
    started = false;
end
if started
    C = [C(2:end-1, :); [single(u_prev) / single(10), single(mode_prev) + single(1)]; zeros(1, 2, 'single')];
end
started = true;
cbuf = C;
end
