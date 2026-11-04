% model_config.m - written by rig/export_onnx.py for the exported model; do not edit.
MODEL_OUTPUT = 'force';      % 'force': N, converted to volts in the diagram; 'volts': straight to the amplifier
CTRL_TS = 0.025;          % controller period (s)
MODEL_CONTEXT = 50;      % steps of history (MAX_CTX in ort_ctrl.c)
U_SCALE = 10.0;          % command scale the model was trained with (N)
U_LIMIT = 50.0;           % |command| clamp inside the S-function (N)
