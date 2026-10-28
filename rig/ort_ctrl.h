#ifndef ORT_CTRL_H
#define ORT_CTRL_H
#ifdef __cplusplus
extern "C" {
#endif

/* dir: absolute folder holding the ONNX Runtime library (onnxruntime.dll on
   Windows, libonnxruntime.so elsewhere) and cartpole_transformer.onnx, as a
   zero-terminated uint8 array.  threads: 0 = ONNX Runtime default.
   spin: 1 = idle worker threads spin, 0 = sleep. */
void ort_ctrl_start(const unsigned char *dir, double threads, double spin);

/* Once per 25 ms step.  Units: m, m/s, rad, rad/s; theta 0 = upright.
   u is cart FORCE in newtons, clamped to +-50 N; mode 0 = swing-up,
   1 = stabilize.  The first armed call already infers from one state, exactly
   like controller.Controller.step(); nothing is delayed inside.
   enable < 0.5: disarmed, history cleared, u = 0, status 0.
   status: states in the window (1..50), negative = error (see ort_ctrl.log). */
void ort_ctrl_step(double x, double x_dot, double theta, double theta_dot, double enable,
                   double *u, double *mode, double *status);

void ort_ctrl_term(void);

#ifdef __cplusplus
}
#endif
#endif
