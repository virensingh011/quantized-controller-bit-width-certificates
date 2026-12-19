// Exhaustive on-chip check of the integer controllers of the 2-state plant (pendulum):
// all 255*255 = 65,025 int8 inputs, FNV-1a checksum of every output, plus min/max/mean cycles per call.
// The checksum must equal expected_exhaustive.txt (computed on the host from the same controller.c).
#include <stdio.h>
#include <stdlib.h>
#include "pico/stdlib.h"
#include "hardware/sync.h"
#include "hardware/clocks.h"
#include "hardware/structs/systick.h"

int32_t ctrl_infer_pendulum_4b(const int8_t *x);
int32_t ctrl_infer_pendulum_5b(const int8_t *x);
typedef struct { const char *name; int32_t (*f)(const int8_t *); } cfg_t;
static const cfg_t CFG[] = { {"pendulum_4b", ctrl_infer_pendulum_4b}, {"pendulum_5b", ctrl_infer_pendulum_5b} };

static inline uint32_t cyc_now(void) { return systick_hw->cvr & 0xFFFFFF; }
static uint32_t fnv(uint32_t h, int32_t v) {
  uint32_t u = (uint32_t)v;
  for (int i = 0; i < 4; i++) { h ^= (u >> (8 * i)) & 0xFF; h *= 16777619u; }
  return h;
}

int main(void) {
  stdio_init_all();
  while (!stdio_usb_connected()) sleep_ms(100);
  sleep_ms(1000);
  systick_hw->rvr = 0xFFFFFF;
  systick_hw->csr = 0x5;
  printf("\n#### EXHAUSTIVE RUN %s | sys clock %lu Hz ####\n", BENCH_LOC, (unsigned long)clock_get_hz(clk_sys));
  uint32_t ovh = 0;
  { uint32_t m = 0xFFFFFFFF; for (int r = 0; r < 100; r++) { uint32_t s = cyc_now(), e = cyc_now(); uint32_t d = (s - e) & 0xFFFFFF; if (d < m) m = d; } ovh = m; }
  printf("timer overhead = %lu cycles (subtracted)\n", (unsigned long)ovh);
  for (unsigned k = 0; k < sizeof(CFG) / sizeof(CFG[0]); k++) {
    uint32_t h = 2166136261u, cmin = 0xFFFFFFFF, cmax = 0; uint64_t csum = 0; int32_t omin = 0x7FFFFFFF, omax = -0x7FFFFFFF; uint32_t n = 0;
    for (int a0 = -127; a0 <= 127; a0++) for (int a1 = -127; a1 <= 127; a1++) {
      int8_t x[2] = { (int8_t)a0, (int8_t)a1 };
      uint32_t irq = save_and_disable_interrupts();
      uint32_t s = cyc_now();
      volatile int32_t y = CFG[k].f(x);
      uint32_t e = cyc_now();
      restore_interrupts(irq);
      uint32_t c = ((s - e) & 0xFFFFFF) - ovh;
      if (c < cmin) cmin = c; if (c > cmax) cmax = c; csum += c;
      int32_t yy = y; if (yy < omin) omin = yy; if (yy > omax) omax = yy;
      h = fnv(h, yy); n++;
    }
    printf("== %s | %lu inputs | fnv=%08lx out_min=%ld out_max=%ld | cycles min=%lu max=%lu mean=%lu ==\n", CFG[k].name,
           (unsigned long)n, (unsigned long)h, (long)omin, (long)omax, (unsigned long)cmin, (unsigned long)cmax,
           (unsigned long)(csum / n));
  }
  printf("#### ALL DONE (EXHAUSTIVE %s) ####\n", BENCH_LOC);
  while (1) tight_loop_contents();
}
