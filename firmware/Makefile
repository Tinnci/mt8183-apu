TOOLCHAIN ?= $(CURDIR)/../.toolchain/xtensa-sample_controller_zephyr-elf/bin/xtensa-sample_controller_zephyr-elf-
CC      := $(TOOLCHAIN)gcc
READELF := $(TOOLCHAIN)readelf
OBJDUMP := $(TOOLCHAIN)objdump

# Base Xtensa LX7 + verified hardware MUL32 (-DUSE_HW_MUL32) for MVPU6_0226
CFLAGS_BASE := -mabi=call0 -mlongcalls -mtext-section-literals \
               -O3 -ffreestanding -nostdlib -fno-builtin -Wall -Wextra -Werror \
               -DUSE_HW_MUL32
LDFLAGS     := -nostdlib -Wl,--build-id=none

SRCS := start.S tcm_dot.S rsc_table.c trace.c hw_probe.c mpu.c virtio_rpmsg.c ops.c main.c

all: build/apu0.elf build/apu1.elf

build:
	mkdir -p build

build/core0.ld: linker.ld.in | build
	sed -e 's/@SROM_BASE@/0x50000000/g' \
	    -e 's/@SROM_SIZE@/0x00010000/g' \
	    -e 's/@SRAM_BASE@/0x60000000/g' \
	    -e 's/@SRAM_SIZE@/0x00200000/g' $< > $@

build/core1.ld: linker.ld.in | build
	sed -e 's/@SROM_BASE@/0x50800000/g' \
	    -e 's/@SROM_SIZE@/0x00010000/g' \
	    -e 's/@SRAM_BASE@/0x68000000/g' \
	    -e 's/@SRAM_SIZE@/0x00200000/g' $< > $@

build/apu0.elf: $(SRCS) build/core0.ld apu_config.h apu_cmd.h idma.h hw_probe.h mpu.h trace.h virtio_rpmsg.h ops.h | build
	$(CC) $(CFLAGS_BASE) $(EXTRA_CFLAGS) -DCORE_ID=0 -T build/core0.ld $(SRCS) $(LDFLAGS) -o $@

build/apu1.elf: $(SRCS) build/core1.ld apu_config.h apu_cmd.h idma.h hw_probe.h mpu.h trace.h virtio_rpmsg.h ops.h | build
	$(CC) $(CFLAGS_BASE) $(EXTRA_CFLAGS) -DCORE_ID=1 -T build/core1.ld $(SRCS) $(LDFLAGS) -o $@

build/apu1_probe.elf: $(SRCS) flix_probe.c build/core1.ld apu_config.h apu_cmd.h idma.h hw_probe.h mpu.h trace.h virtio_rpmsg.h ops.h | build
	$(CC) $(CFLAGS_BASE) $(EXTRA_CFLAGS) -DCORE_ID=1 -DPROBE_FLIX -T build/core1.ld $(SRCS) flix_probe.c $(LDFLAGS) -o $@

verify: all
	$(READELF) -h -l build/apu0.elf
	$(READELF) -S build/apu0.elf | grep -E "ResetVector|vectors|resource_table|text|rodata|data|bss"
	$(OBJDUMP) -d build/apu0.elf | grep -E "\b(mull|muluh|mulsh|mul16|quos|quou|rems|remu|nsa|nsau|entry|retw)\b" || echo "Clean: zero extended/windowed insns"

clean:
	rm -rf build

.PHONY: all verify clean
