# native_onnx_block - the controller without a C compiler

The fallback when `build_ort_ctrl.m` cannot be built on the rig PC: Simulink's
ONNX Model Predict block (Deep Learning Toolbox Converter for ONNX) fed by
MATLAB Function blocks.  The four bodies here replace the ones recovered from
the 25 ms Lab-1 model (`docs/legacy_simulink_native_blocks.md`); the only
change of substance is the control buffer, which now carries a zero row for
the newest state, as `controller.py` does, instead of the previous command.

Wiring, all at `CTRL_TS` (0.025 s), inside one subsystem:

    x, x_dot, theta, theta_dot  -> feature_fcn -> state_buffer_fcn -> buf  (50 x 5)
    u_prev, mode_prev           -> control_buffer_fcn              -> cbuf (50 x 2)
    buf, cbuf -> ONNX Model Predict (cartpole_transformer.onnx; inputs states [1 50 5],
                 controls [1 50 2]; outputs cp = control_pred [1 50 1], sl = switch_logits [1 50 3])
    cp, sl -> decode_fcn -> u (N), mode
    u, mode -> Unit Delay (initial 0, sample CTRL_TS) -> u_prev, mode_prev

Set the block's input sizes to the fixed 50-row window (the ONNX file has
dynamic axes; the block needs numbers) and reshape `buf`/`cbuf` to 1x50x5 and
1x50x2 if the block does not accept 50x5 and 50x2 directly.  Downstream of
`u` the diagram is the one `add_transformer.m` builds: Rate Transition
(integrity only), `F_TO_V`, `+ KV_COMP * x_dot`, saturation `+-V_LIMIT`.

## Caveat: the first 50 steps

The buffers start full of zeros and shift, so until 50 steps have passed the
model sees a 50-row window of zero rows followed by the real history,
whereas `controller.py` (and `ort_ctrl.c`) feed a window that grows from 1
to 50 rows.  Zero state rows are not a physical state (cos theta = 0), so the
commands of the first 49 steps differ from the Python controller's;
`tests/test_rig.py::test_native_block_bodies_match_after_fill` prints the
size of that difference on the reference run and checks that from step 50
on the window and the outputs are the Python controller's exactly.  If the
first second matters, pre-fill the state buffer with the first measured
state instead of zeros (one line in `state_buffer_fcn.m`): a pole hanging at
rest for 50 steps is what the training data's passive prefix looks like.
Disarming has to reset the two persistent buffers (and the Unit Delays): put
the subsystem in an enabled subsystem with states reset on enable.
