/* float32 reference of the same 3x32 ReLU controller (no quantization).
   Input: the int8 test vector a is mapped to z = a/127 (the same scaled state the integer controller sees).
   Returns the raw network output (the integer controller returns its int32 accumulator; both are
   multiplied by a constant outside the timed function to get the control u).
   On Cortex-M0+ (no FPU) every float operation is a software routine. */
#include <stdint.h>
#include "ctrl_params_f.h"

float ctrl_infer_f(const int8_t *a)
{
    float buf[2][32];
    int cur = 0;
    for (uint32_t i = 0; i < CTRL_NIN; i++) buf[0][i] = (float)a[i] * (1.0f / 127.0f);

#define LAYER(W, B, NIN, NOUT, RELU)                                  \
    for (uint32_t j = 0; j < (NOUT); j++) {                           \
        float acc = (B)[j];                                           \
        const float *w = (W) + j * (NIN);                             \
        for (uint32_t i = 0; i < (NIN); i++) acc += buf[cur][i] * w[i]; \
        if (RELU && acc < 0.0f) acc = 0.0f;                           \
        buf[cur ^ 1][j] = acc;                                        \
    }                                                                 \
    cur ^= 1;

    LAYER(L0_W, L0_B, CTRL_NIN, 32, 1)
    LAYER(L1_W, L1_B, 32, 32, 1)
    LAYER(L2_W, L2_B, 32, 32, 1)
    LAYER(L3_W, L3_B, 32, 1, 0)
    return buf[cur][0];
}
