function f = fcn(x, x_dot, theta, theta_dot)
%#codegen
% controller.encode_states: [x, x_dot, cos th, sin th, th_dot] / [1 2 1 1 25]
% in single, each division done in single so the numbers match bit for bit.
f = [single(x), single(x_dot) / single(2), single(cos(theta)), single(sin(theta)), ...
     single(theta_dot) / single(25)];
end
