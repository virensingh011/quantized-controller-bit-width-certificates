// Host reference for main_exhaustive.c (same loop order and FNV-1a over the int32 outputs, little-endian)
#include <stdio.h>
#include <stdint.h>
int32_t ctrl_infer_pendulum_4b(const int8_t *x);
int32_t ctrl_infer_pendulum_5b(const int8_t *x);
static uint32_t fnv(uint32_t h, int32_t v){ uint32_t u=(uint32_t)v; for(int i=0;i<4;i++){h^=(u>>(8*i))&0xFF;h*=16777619u;} return h; }
#define RUN(F,NAME) { uint32_t h=2166136261u,n=0; int32_t omin=0x7FFFFFFF,omax=-0x7FFFFFFF; \
  for(int a0=-127;a0<=127;a0++) for(int a1=-127;a1<=127;a1++){ int8_t x[2]={(int8_t)a0,(int8_t)a1}; int32_t y=F(x); \
    if(y<omin)omin=y; if(y>omax)omax=y; h=fnv(h,y); n++; } \
  printf("%s | %lu inputs | fnv=%08lx out_min=%ld out_max=%ld\n",NAME,(unsigned long)n,(unsigned long)h,(long)omin,(long)omax); }
int main(void){ RUN(ctrl_infer_pendulum_4b,"pendulum_4b") RUN(ctrl_infer_pendulum_5b,"pendulum_5b") return 0; }
