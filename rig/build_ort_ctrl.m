% build_ort_ctrl.m - turns ort_ctrl.c into the S-function block sfun_ort_ctrl.
% Run it in this folder with the ONNX Runtime headers in .\onnxruntime\include
% (the same release as the onnxruntime.dll next to the .onnx) and a C compiler
% set up for MEX (mex -setup C).  The DLL is not linked here: ort_ctrl.c loads
% it at run time from ORT_DIR (setup_transformer.m).  Sample time 25 ms, the
% data's dt.
def = legacy_code('initialize');
def.SFunctionName    = 'sfun_ort_ctrl';
def.StartFcnSpec     = 'void ort_ctrl_start(uint8 p1[], double p2, double p3)';
def.OutputFcnSpec    = 'void ort_ctrl_step(double u1, double u2, double u3, double u4, double u5, double y1[1], double y2[1], double y3[1])';
def.TerminateFcnSpec = 'void ort_ctrl_term()';
def.HeaderFiles      = {'ort_ctrl.h'};
def.SourceFiles      = {'ort_ctrl.c'};
def.IncPaths         = {fullfile(pwd, 'onnxruntime', 'include')};
def.SrcPaths         = {pwd};
def.SampleTime       = [0.025 0];
legacy_code('sfcn_cmex_generate', def);
legacy_code('compile', def);
legacy_code('sfcn_tlc_generate', def);
legacy_code('rtwmakecfg_generate', def);
