// Integer (4/5 bit) and float32 controllers, same vectors, same timer, one firmware.
#include <stdio.h>
#include <stdlib.h>
#include "pico/stdlib.h"
#include "hardware/sync.h"
#include "hardware/clocks.h"
#include "hardware/structs/systick.h"
#include "vectors.h"
#include "configs.h"

#define DECL_I(n) int32_t ctrl_infer_##n(const int8_t *x);
#define DECL_F(n) float   ctrl_infer_##n(const int8_t *x);
INT_CFGS(DECL_I)
F32_CFGS(DECL_F)
typedef struct { const char *name; int32_t (*fi)(const int8_t *); float (*ff)(const int8_t *); } cfg_t;
#define ENT_I(n) { #n, ctrl_infer_##n, 0 },
#define ENT_F(n) { #n, 0, ctrl_infer_##n },
static const cfg_t CFG[] = { INT_CFGS(ENT_I) F32_CFGS(ENT_F) };
#define NCFG (sizeof(CFG) / sizeof(CFG[0]))
#define REPS 301

#ifndef FLOAT_IMPL
#define FLOAT_IMPL "unknown"
#endif

static inline uint32_t cyc_now(void) { return systick_hw->cvr & 0xFFFFFF; }
static int cmp(const void *a, const void *b) {
  uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
  return (x > y) - (x < y);
}

int main(void) {
  stdio_init_all();
  while (!stdio_usb_connected()) sleep_ms(100);
  sleep_ms(1000);
  systick_hw->rvr = 0xFFFFFF;
  systick_hw->csr = 0x5;
  printf("\n#### RUN %s | float impl: %s | sys clock %lu Hz ####\n", BENCH_LOC, FLOAT_IMPL,
         (unsigned long)clock_get_hz(clk_sys));
  static uint32_t c[REPS];
  for (int r = 0; r < REPS; r++) { uint32_t s = cyc_now(); uint32_t e = cyc_now(); c[r] = (s - e) & 0xFFFFFF; }
  qsort(c, REPS, 4, cmp);
  uint32_t ovh = c[REPS / 2];
  printf("timer overhead = %lu cycles (subtracted)\n", (unsigned long)ovh);

  for (unsigned k = 0; k < NCFG; k++) {
    printf("== %s | %s ==\n", CFG[k].name, BENCH_LOC);
    for (int i = 0; i < NVEC; i++) {
      volatile int32_t yi = 0; volatile float yf = 0;
      for (int r = 0; r < REPS; r++) {
        uint32_t irq = save_and_disable_interrupts();
        uint32_t s = cyc_now();
        if (CFG[k].fi) yi = CFG[k].fi(TEST_IN[i]); else yf = CFG[k].ff(TEST_IN[i]);
        uint32_t e = cyc_now();
        restore_interrupts(irq);
        c[r] = ((s - e) & 0xFFFFFF) - ovh;
      }
      qsort(c, REPS, 4, cmp);
      if (CFG[k].fi) printf("in[%d] out=%ld", i, (long)yi);
      else { union { float f; uint32_t u; } v; v.f = yf; printf("in[%d] outbits=%08lx out=%.7f", i, (unsigned long)v.u, (double)yf); }
      printf(" cycles min=%lu med=%lu max=%lu (%.3f ms)\n",
             (unsigned long)c[0], (unsigned long)c[REPS / 2], (unsigned long)c[REPS - 1], c[REPS / 2] / 125000.0);
    }
  }
  printf("#### ALL DONE (%s, %s) ####\n", BENCH_LOC, FLOAT_IMPL);
  while (1) tight_loop_contents();
}
