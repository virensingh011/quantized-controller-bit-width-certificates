# RP2040 (Raspberry Pi Pico) benchmark: integer controllers vs float32

Measures the integer-only controller (`../controller.c`, 4 and 5 bits) and a float32 reference of the same
seed-0 network (`../controller_f32.c`) on a Cortex-M0+ (no FPU, 125 MHz), pendulum and bicycle, six fixed inputs.

Setup used for the paper: Windows, Pico SDK 1.5.1, arm-none-eabi-gcc 10.3.1, CMake + Ninja, Release, `-Os`.

## Build
    cd embedded/pico
    mkdir build && cd build
    cmake -G Ninja -DCMAKE_BUILD_TYPE=Release ..
    ninja
Four images: bench_ram_gcc, bench_ram_rom, bench_flash_gcc, bench_flash_rom (.uf2)
 - ram/flash: program and data run from SRAM, or executed in place from flash
 - gcc/rom: float32 via plain libgcc soft-float, or the SDK's ROM float routines

## Run
Hold BOOTSEL, plug in, copy the .uf2 to the RPI-RP2 drive, then
    powershell -ExecutionPolicy Bypass -File read_all.ps1 COM4 ram_gcc
(saves results_ram_gcc.txt; stops at ALL DONE). Compare out= / outbits= with expected_outputs.txt.

## Regenerate parameters
    cd embedded && python gen_pico_params.py        # writes pico/params/* (seed 0)
`host_check.c` + expected_outputs.txt give the host reference for the six inputs.

## Notes
 - Timing: SysTick, interrupts disabled around each call, 2-cycle timer overhead subtracted, 301 calls per input.
 - Flash sizes in the paper (Table III) come from a separate arm-none-eabi-gcc 13.2.1 -Os build, not from this harness.
 - Energy was not measured.

## Flash sizes (Table III)
    python flash_size.py build/bench_flash_gcc.elf arm-none-eabi-nm
prints code + library routines + constant data per controller (output saved in results/flash_size_bench_flash_gcc.txt).
Library routines are found by following the machine-code calls from each controller (including linker veneers); harness,
USB and printf code are excluded.

## Exhaustive on-chip check (pendulum, 2-state plant)
`exh_ram.uf2` / `exh_flash.uf2` run all 255*255 = 65,025 inputs per network (4 and 5 bit), print an FNV-1a checksum of
all outputs and min/max/mean cycles. The checksum must equal `expected_exhaustive.txt` (from `host_exhaustive.c`).
About a minute per network. Read with:  powershell -ExecutionPolicy Bypass -File read_all.ps1 COM4 exh_ram
(the reader stops at "ALL DONE").

## Host check (optional, needs a host gcc)
    bash host_check.sh
Compiles copies of the controllers and compares with `expected_outputs.txt` and `expected_exhaustive.txt`.
Note: `controller.c` includes `"ctrl_params.h"` with quotes, so never compile `../controller.c` in place with `-Iparams/<set>`:
the repository's own `embedded/ctrl_params.h` would be picked up first (CMake and host_check.sh avoid this by compiling copies).
