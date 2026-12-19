#include <stdio.h>
#include <stdint.h>
#include "vectors.h"
#include "configs.h"
#define DECL_I(n) int32_t ctrl_infer_##n(const int8_t *x);
#define DECL_F(n) float   ctrl_infer_##n(const int8_t *x);
INT_CFGS(DECL_I)
F32_CFGS(DECL_F)
#define RI(n) printf("### %s\n",#n); for(int i=0;i<NVEC;i++) printf("in[%d] out=%ld\n",i,(long)ctrl_infer_##n(TEST_IN[i]));
#define RF(n) printf("### %s\n",#n); for(int i=0;i<NVEC;i++){ float y=ctrl_infer_##n(TEST_IN[i]); uint32_t u; __builtin_memcpy(&u,&y,4); printf("in[%d] outbits=%08lx out=%.7f\n",i,(unsigned long)u,(double)y);}
int main(void){ INT_CFGS(RI) F32_CFGS(RF) return 0; }
