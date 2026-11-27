CC ?= gcc
DRM_CFLAGS := $(shell pkg-config --cflags libdrm 2>/dev/null || echo -I/usr/include/libdrm)
CFLAGS := -O2 -Wall -Wextra -Werror -fPIC -D_GNU_SOURCE $(DRM_CFLAGS)
LDFLAGS := -lpthread -lm

all: libmtk_apu.so mtk-apu-test

libmtk_apu.so: mtk_apu_user.c mtk_apu_user.h apu_drm.h ../firmware/apu_cmd.h
	$(CC) $(CFLAGS) -shared mtk_apu_user.c -lpthread -o $@

mtk-apu-test: mtk-apu-test.c libmtk_apu.so
	$(CC) $(CFLAGS) mtk-apu-test.c -L. -Wl,-rpath,'$$ORIGIN' -lmtk_apu $(LDFLAGS) -o $@

clean:
	rm -f libmtk_apu.so mtk-apu-test

.PHONY: all clean
