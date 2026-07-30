NVCC := nvcc

ifeq ($(OS),Windows_NT)
  EXE := .exe
endif
TARGET := flashattn$(EXE)

SM   ?= 86
ARCH := -arch=sm_$(SM)

NVCCFLAGS := -O3 -DNDEBUG -std=c++17 $(ARCH) -lineinfo --ptxas-options=-v -Iinclude

SRCS := src/main.cu src/naive_attention.cu src/flash_attention_v1.cu
HDRS := $(wildcard include/*.h)

.PHONY: all check run bench profile trace clean

all: $(TARGET)

$(TARGET): $(SRCS) $(HDRS)
	$(NVCC) $(NVCCFLAGS) $(SRCS) -o $@

check: $(TARGET)
	./$(TARGET) --check-only

run: $(TARGET)
	./$(TARGET)

bench: $(TARGET)
	./$(TARGET) --N 512  --iters 50
	./$(TARGET) --N 1024 --iters 50
	./$(TARGET) --N 2048 --iters 20 --no-naive
	./$(TARGET) --N 4096 --iters 10 --no-naive
	./$(TARGET) --N 2048 --iters 20 --no-naive --causal

profile: $(TARGET)
	ncu --set full -f -k flash_attention_v1_kernel \
	    -o flash_v1_report \
	    ./$(TARGET) --N 1024 --iters 1 --no-naive

trace: $(TARGET)
	nsys profile -o flash_v1_trace --force-overwrite true \
	    ./$(TARGET) --N 1024 --iters 5 --no-naive

clean:
	rm -f flashattn flashattn.exe *.exp *.lib *.pdb *.ncu-rep *.nsys-rep *.sqlite
