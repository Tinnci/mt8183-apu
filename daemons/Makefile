CC ?= gcc
CXX ?= g++
PYMICRO_DIR ?= /tmp/pymicro-features

CFLAGS ?= -O3 -Wall -Wextra -Werror -fPIC
CXXFLAGS ?= -O2 -fPIC -DFIXED_POINT=16 -I$(PYMICRO_DIR) -I$(PYMICRO_DIR)/kissfft

MF_LIB_DIR := $(PYMICRO_DIR)/tensorflow/lite/experimental/microfrontend/lib
MF_CXX_SRCS := \
	$(MF_LIB_DIR)/kiss_fft_int16.cc \
	$(MF_LIB_DIR)/fft.cc \
	$(MF_LIB_DIR)/fft_util.cc \
	$(MF_LIB_DIR)/filterbank.cc \
	$(MF_LIB_DIR)/filterbank_util.cc \
	$(MF_LIB_DIR)/frontend.cc \
	$(MF_LIB_DIR)/frontend_util.cc \
	$(MF_LIB_DIR)/log_lut.cc \
	$(MF_LIB_DIR)/log_scale.cc \
	$(MF_LIB_DIR)/log_scale_util.cc \
	$(MF_LIB_DIR)/noise_reduction.cc \
	$(MF_LIB_DIR)/noise_reduction_util.cc \
	$(MF_LIB_DIR)/pcan_gain_control.cc \
	$(MF_LIB_DIR)/pcan_gain_control_util.cc \
	$(MF_LIB_DIR)/window.cc \
	$(MF_LIB_DIR)/window_util.cc \
	$(PYMICRO_DIR)/kissfft/kiss_fft.cc \
	$(PYMICRO_DIR)/kissfft/tools/kiss_fftr.cc

MF_OBJS := $(patsubst %.cc,obj/%.o,$(notdir $(MF_CXX_SRCS))) obj/micro_fe_wrap.o

all: libv4l2_cam.so

libv4l2_cam.so: v4l2_cam.c
	$(CC) $(CFLAGS) -shared $< -lm -o $@

obj:
	mkdir -p $@

obj/micro_fe_wrap.o: micro_fe_wrap.c | obj
	$(CC) $(CFLAGS) -I$(PYMICRO_DIR) -c $< -o $@

$(patsubst %.cc,obj/%.o,$(notdir $(MF_CXX_SRCS))): obj/%.o: | obj
	@src=$$(echo "$(MF_CXX_SRCS)" | tr ' ' '\n' | grep "/$*.cc$$" | head -n1); \
	$(CXX) $(CXXFLAGS) -c "$$src" -o "$@"

libmicro_frontend.so: $(MF_OBJS)
	$(CXX) -shared $(MF_OBJS) -lm -o $@

clean:
	rm -rf obj libv4l2_cam.so libmicro_frontend.so

.PHONY: all clean
