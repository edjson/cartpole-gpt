function [u, mode] = fcn(cp, sl)
%#codegen
% Newest row of the control head and of the mode logits -> force in newtons,
% clamped to +-50 like controller.py's u_limit, and mode = max(argmax - 1, 0)
% with a 0-based argmax; MATLAB's max index is 1-based, hence the - 2.
u = min(max(double(cp(1, end, 1)) * 10, -50), 50);
[~, i] = max(squeeze(sl(1, end, :)));
mode = max(double(i) - 2, 0);
end
