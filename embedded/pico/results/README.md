Copy your ORIGINAL serial logs here, unedited (the files written by read_all.ps1):
  results_ram_gcc.txt     (bench_ram_gcc)     results_ram_rom.txt   (bench_ram_rom)
  results_flash_gcc.txt   (bench_flash_gcc)   results_exh_flash.txt (earlier exhaustive run, XIP flash;
                                               it was saved as results_exh_ram.txt, rename it)
Optional: results_ram.txt and results_flash.txt (earlier integer-only four-network firmware).

summary.csv has the figures used in Table III and Section VII-E (float32 = mean over the six inputs).
flash_size_bench_flash_gcc.txt is the output of `python flash_size.py bench_flash_gcc.elf`.

On-board exhaustive result (pendulum, all 65,025 int8 inputs, XIP flash, from the earlier exhaustive firmware):
  pendulum_4b  fnv=331c7059  out_min=-1810 out_max=1227   (host: identical)
  pendulum_5b  fnv=10a1038c  out_min=-2469 out_max=2291   (host: identical)
The bicycle lines of that log (102,000 sampled inputs) are not host-verified and are not claimed.
