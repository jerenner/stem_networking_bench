# Look-back recorder prototype.
#   make                 # native GPU arch of the build machine (nvcc -arch=native)
#   make ARCH=sm_75      # RTX 2070 (cisneros)
#   make ARCH=sm_120     # RTX 5060 Ti (laguar)
#   make ARCH=sm_86      # RTX A6000 (IGX Orin)
NVCC ?= /usr/local/cuda/bin/nvcc
ARCH ?= native
# -fmad=false keeps every float product rounded as in the NumPy reference;
# -ffp-contract=off does the same for the host-side trigger engine.
NVFLAGS = -O3 -std=c++17 -arch=$(ARCH) -fmad=false -lineinfo -Xcompiler -ffp-contract=off,-Wall,-pthread
SRC = bench.cu recorder.cu kernels.cu
HDR = lookback.h engine_core.h kernels.cuh recorder.h

lookback_bench: $(SRC) $(HDR)
	$(NVCC) $(NVFLAGS) -o $@ $(SRC) -lpthread

# Host-only check of the trigger engine against lookback_py/trigger_ref.py (no CUDA needed).
engine_test: engine_test.cpp lookback.h engine_core.h
	$(CXX) -O2 -std=c++17 -ffp-contract=off -Wall -o $@ engine_test.cpp

clean:
	rm -f lookback_bench engine_test

.PHONY: clean
