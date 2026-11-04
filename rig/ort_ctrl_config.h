/* ort_ctrl_config.h - written by rig/export_onnx.py for the exported model; do not edit. */
#ifndef ORT_CTRL_CONFIG_H
#define ORT_CTRL_CONFIG_H
#define MODEL_OUTPUT_FORCE 1
#define MAX_CTX 50          /* context length in steps */
#define U_SCALE 10.0       /* control head scale, N */
#define U_CLIP 50.0        /* |command| clamp, N */
#define CTRL_TS 0.025       /* control period, s */
#endif
