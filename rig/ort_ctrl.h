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

/* Once per control step (CTRL_TS in ort_ctrl_config.h: 25 ms for a force
   model, the run's period for a volts model).  Units: m, m/s, rad, rad/s;
   theta 0 = upright.  u is the model's command, clamped to +-U_CLIP: cart
   FORCE in newtons for a force model, motor VOLTS for a volts model.
   mode 0 = swing-up, 1 = stabilize.  The first armed call already infers from
   one state, exactly like controller.Controller.step(); nothing is delayed
   inside.  enable < 0.5: disarmed, history cleared, u = 0, status 0.
   status: states in the window (1..MAX_CTX), negative = error (ort_ctrl.log). */
void ort_ctrl_step(double x, double x_dot, double theta, double theta_dot, double enable,
                   double *u, double *mode, double *status);

void ort_ctrl_term(void);

#ifdef __cplusplus
}
#endif
#endif
