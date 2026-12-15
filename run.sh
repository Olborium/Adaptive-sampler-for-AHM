#!/bin/bash
set -e
cd "$(dirname "$0")"

# Frozen model geometry: these three parameters must remain fixed.
SIZE=50
N_x=1024
G2=1.0

# Adjustable physical and run parameters.
TEMP=0.1
N_ENS=16                  # Independent HMC chains in this job.
M=100                     # Measurements per chain AFTER thermalisation.
N_THREADS=4               # Match the allocated CPUs per task.

# Run bash build.sh once before starting cluster jobs.
# Each invocation creates a unique directory below Out.
exec ./measure.out "$N_ENS" "$M" "$N_THREADS" "$TEMP" "$N_x" "$SIZE" "$G2"
