#!/usr/bin/env bash
# Host reference check (needs a host gcc). Compiles COPIES of controller.c / controller_f32.c so that the repository's
# default embedded/ctrl_params.h is not picked up, then compares with expected_outputs.txt and expected_exhaustive.txt.
set -e
cd "$(dirname "$0")"; T=$(mktemp -d); cp ../controller.c ../controller_f32.c "$T"/
objs=""
for P in pendulum_4b pendulum_5b bicycle_4b bicycle_5b; do gcc -O1 -c "$T/controller.c" -Iparams/$P -Dctrl_infer=ctrl_infer_$P -o "$T/$P.o"; objs="$objs $T/$P.o"; done
for P in pendulum_f32 bicycle_f32; do gcc -O1 -ffp-contract=off -c "$T/controller_f32.c" -Iparams/$P -Dctrl_infer_f=ctrl_infer_$P -o "$T/$P.o"; objs="$objs $T/$P.o"; done
gcc -O1 -I. host_check.c $objs -o "$T/hc" && "$T/hc" | diff - expected_outputs.txt && echo "host_check: OK"
gcc -O1 host_exhaustive.c "$T/pendulum_4b.o" "$T/pendulum_5b.o" -o "$T/he" && "$T/he" | diff - expected_exhaustive.txt && echo "host_exhaustive: OK"
rm -rf "$T"
