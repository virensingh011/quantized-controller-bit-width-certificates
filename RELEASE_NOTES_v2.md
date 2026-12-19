# v2: hardware validation on RP2040

New
- embedded/pico/: Pico SDK benchmark (integer 4/5 bit vs float32, SRAM and flash), parameter sets, host reference, reader script
- embedded/controller_f32.c: float32 reference of the same seed-0 network
- embedded/gen_pico_params.py: regenerates all six parameter headers
- embedded/pico/results/: raw serial logs + summary.csv

Unchanged: all verification code, results and figures of v1.

Measured (RP2040, 125 MHz): integer controller ~0.80-0.83 ms, bit-exact vs host;
4.9-5.3x fewer cycles than libgcc soft-float float32, 3.5x vs SDK ROM float (SRAM).
