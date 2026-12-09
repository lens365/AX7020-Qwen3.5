CC = gcc
ARCH_FLAGS ?= -mcpu=cortex-a9 -mfpu=neon -mfloat-abi=hard -DUSE_NEON
CFLAGS ?= -O3
OMP_FLAGS ?= -fopenmp

.PHONY: all clean check-attn
all: libtokenizer.so libqwen_kernels.so libqwen_attn.so libqwen_sampling.so

libtokenizer.so: tokenizer.c tokenizer.h
	$(CC) $(CPPFLAGS) $(CFLAGS) $(ARCH_FLAGS) -fPIC -shared -o $@ tokenizer.c $(LDFLAGS)

libqwen_kernels.so: qwen_kernels_opt.c bfp8_gemv_batch.c
	$(CC) $(CPPFLAGS) $(CFLAGS) $(ARCH_FLAGS) $(OMP_FLAGS) -fPIC -shared -o $@ $^ $(LDFLAGS) -lm -lrt

libqwen_attn.so: qwen_attn.c
	$(CC) $(CPPFLAGS) $(CFLAGS) $(ARCH_FLAGS) $(OMP_FLAGS) -fPIC -shared -o $@ $< $(LDFLAGS) -lm

libqwen_sampling.so: qwen_sampling.c
	$(CC) $(CPPFLAGS) $(CFLAGS) $(ARCH_FLAGS) $(OMP_FLAGS) -fPIC -shared -o $@ $< $(LDFLAGS) -lm

check-attn: qwen_attn.c
	$(CC) $(CPPFLAGS) $(CFLAGS) $(ARCH_FLAGS) $(OMP_FLAGS) -DATTN_SELFTEST -o attn_selftest $< $(LDFLAGS) -lm
	./attn_selftest

clean:
	$(RM) libtokenizer.so libqwen_kernels.so libqwen_attn.so libqwen_sampling.so attn_selftest
