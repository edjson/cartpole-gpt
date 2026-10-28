function buf = fcn(f)
%#codegen
% The 50 newest feature rows, oldest first.  Starts full of zeros, so for the
% first 49 steps the model sees zero rows where controller.py would see a
% shorter window (README).
persistent B
if isempty(B)
    B = zeros(50, 5, 'single');
end
B = [B(2:end, :); single(f)];
buf = B;
end
