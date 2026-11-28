/*
 * Benchmark MT8183 dedicated fixed-function media ASICs (zero GPU / zero CPU):
 *   1) /dev/video8 (mtk-jpeg-enc): Hardware JPEG compression (YUYV -> JFIF JPEG)
 *   2) /dev/video3 (mtk-mdp3:m2m): Hardware resize, CSC, and HFlip via V4L2 M2M
 */
#define _POSIX_C_SOURCE 200809L

#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
#include <linux/videodev2.h>

static int xioctl(int fd, unsigned long req, void *arg)
{
	int r;
	do {
		r = ioctl(fd, req, arg);
	} while (r == -1 && errno == EINTR);
	return r;
}

static double now_ms(void)
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

struct m2m_buf {
	void *ptr;
	size_t length;
};

static void fill_yuyv_pattern(uint8_t *dst, uint32_t w, uint32_t h)
{
	for (uint32_t y = 0; y < h; y++) {
		uint8_t *row = dst + (size_t)y * w * 2;
		for (uint32_t x = 0; x < w; x += 2) {
			uint8_t y0 = (uint8_t)((x + y) & 0xffU);
			uint8_t y1 = (uint8_t)((x + 1U + y) & 0xffU);
			uint8_t u = (uint8_t)(64 + ((x * 128U) / (w ? w : 1)));
			uint8_t v = (uint8_t)(64 + ((y * 128U) / (h ? h : 1)));
			row[x * 2 + 0] = y0;
			row[x * 2 + 1] = u;
			row[x * 2 + 2] = y1;
			row[x * 2 + 3] = v;
		}
	}
}

static void fill_rgb24_pattern(uint8_t *dst, uint32_t w, uint32_t h)
{
	for (uint32_t y = 0; y < h; y++) {
		uint8_t *row = dst + (size_t)y * w * 3;
		for (uint32_t x = 0; x < w; x++) {
			row[x * 3 + 0] = (uint8_t)((x * 255U) / (w ? w : 1));
			row[x * 3 + 1] = (uint8_t)((y * 255U) / (h ? h : 1));
			row[x * 3 + 2] = (uint8_t)((x ^ y) & 0xffU);
		}
	}
}

static int run_m2m_bench(const char *dev, const char *label,
			 uint32_t in_w, uint32_t in_h, uint32_t in_fmt,
			 uint32_t out_w, uint32_t out_h, uint32_t out_fmt,
			 int set_jpeg_q, int hflip, int is_jpeg, int iters)
{
	int fd = open(dev, O_RDWR | O_CLOEXEC);
	if (fd < 0) {
		fprintf(stderr, "[SKIP] %s (%s): open failed: %s\n", label, dev, strerror(errno));
		return -1;
	}

	if (set_jpeg_q > 0) {
		struct v4l2_control ctrl = {.id = V4L2_CID_JPEG_COMPRESSION_QUALITY, .value = set_jpeg_q};
		if (xioctl(fd, VIDIOC_S_CTRL, &ctrl) < 0)
			fprintf(stderr, "[WARN] %s: S_CTRL quality=%d failed: %s\n", label, set_jpeg_q, strerror(errno));
	}
	if (hflip >= 0) {
		struct v4l2_control ctrl = {.id = V4L2_CID_HFLIP, .value = hflip};
		if (xioctl(fd, VIDIOC_S_CTRL, &ctrl) < 0)
			fprintf(stderr, "[WARN] %s: S_CTRL hflip=%d failed: %s\n", label, hflip, strerror(errno));
	}

	struct v4l2_format fmt_out = {0};
	fmt_out.type = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE;
	fmt_out.fmt.pix_mp.width = in_w;
	fmt_out.fmt.pix_mp.height = in_h;
	fmt_out.fmt.pix_mp.pixelformat = in_fmt;
	fmt_out.fmt.pix_mp.field = V4L2_FIELD_NONE;
	fmt_out.fmt.pix_mp.num_planes = 1;
	if (!is_jpeg)
		fmt_out.fmt.pix_mp.colorspace = (in_fmt == V4L2_PIX_FMT_YUYV) ? V4L2_COLORSPACE_REC709 : V4L2_COLORSPACE_SRGB;
	if (xioctl(fd, VIDIOC_S_FMT, &fmt_out) < 0) {
		fprintf(stderr, "[FAIL] %s: S_FMT OUTPUT failed: %s\n", label, strerror(errno));
		close(fd);
		return -1;
	}

	struct v4l2_format fmt_cap = {0};
	fmt_cap.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
	fmt_cap.fmt.pix_mp.width = out_w;
	fmt_cap.fmt.pix_mp.height = out_h;
	fmt_cap.fmt.pix_mp.pixelformat = out_fmt;
	fmt_cap.fmt.pix_mp.field = V4L2_FIELD_NONE;
	fmt_cap.fmt.pix_mp.num_planes = 1;
	if (is_jpeg)
		fmt_cap.fmt.pix_mp.plane_fmt[0].sizeimage = in_w * in_h * 2;
	else
		fmt_cap.fmt.pix_mp.colorspace = (out_fmt == V4L2_PIX_FMT_YUYV || out_fmt == V4L2_PIX_FMT_GREY) ? V4L2_COLORSPACE_REC709 : V4L2_COLORSPACE_SRGB;
	if (xioctl(fd, VIDIOC_S_FMT, &fmt_cap) < 0) {
		fprintf(stderr, "[FAIL] %s: S_FMT CAPTURE failed: %s\n", label, strerror(errno));
		close(fd);
		return -1;
	}
	if (!is_jpeg) {
		struct v4l2_selection sel = {
			.type = V4L2_BUF_TYPE_VIDEO_OUTPUT,
			.target = V4L2_SEL_TGT_CROP,
			.r = {.left = 0, .top = 0, .width = in_w, .height = in_h},
		};
		if (xioctl(fd, VIDIOC_S_SELECTION, &sel) < 0 && errno != ENOTTY)
			fprintf(stderr, "[WARN] %s: S_SELECTION CROP failed: %s\n", label, strerror(errno));
		struct v4l2_selection sel_cap = {
			.type = V4L2_BUF_TYPE_VIDEO_CAPTURE,
			.target = V4L2_SEL_TGT_COMPOSE,
			.r = {.left = 0, .top = 0, .width = out_w, .height = out_h},
		};
		if (xioctl(fd, VIDIOC_S_SELECTION, &sel_cap) < 0 && errno != ENOTTY)
			fprintf(stderr, "[WARN] %s: S_SELECTION COMPOSE failed: %s\n", label, strerror(errno));
	}

	struct v4l2_requestbuffers req_out = {.count = 1, .type = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE, .memory = V4L2_MEMORY_MMAP};
	struct v4l2_requestbuffers req_cap = {.count = 1, .type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE, .memory = V4L2_MEMORY_MMAP};
	if (xioctl(fd, VIDIOC_REQBUFS, &req_out) < 0 || xioctl(fd, VIDIOC_REQBUFS, &req_cap) < 0) {
		fprintf(stderr, "[FAIL] %s: REQBUFS failed: %s\n", label, strerror(errno));
		close(fd);
		return -1;
	}

	struct m2m_buf buf_out = {0}, buf_cap = {0};
	struct v4l2_plane p_out = {0}, p_cap = {0};
	struct v4l2_buffer q_out = {.type = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE, .memory = V4L2_MEMORY_MMAP, .index = 0, .m = {.planes = &p_out}, .length = 1};
	struct v4l2_buffer q_cap = {.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE, .memory = V4L2_MEMORY_MMAP, .index = 0, .m = {.planes = &p_cap}, .length = 1};

	if (xioctl(fd, VIDIOC_QUERYBUF, &q_out) < 0 || xioctl(fd, VIDIOC_QUERYBUF, &q_cap) < 0) {
		fprintf(stderr, "[FAIL] %s: QUERYBUF failed: %s\n", label, strerror(errno));
		close(fd);
		return -1;
	}
	buf_out.length = p_out.length;
	buf_out.ptr = mmap(NULL, p_out.length, PROT_READ | PROT_WRITE, MAP_SHARED, fd, p_out.m.mem_offset);
	buf_cap.length = p_cap.length;
	buf_cap.ptr = mmap(NULL, p_cap.length, PROT_READ | PROT_WRITE, MAP_SHARED, fd, p_cap.m.mem_offset);
	if (buf_out.ptr == MAP_FAILED || buf_cap.ptr == MAP_FAILED) {
		fprintf(stderr, "[FAIL] %s: mmap failed\n", label);
		close(fd);
		return -1;
	}

	uint32_t in_bytes = fmt_out.fmt.pix_mp.plane_fmt[0].sizeimage;
	if (in_fmt == V4L2_PIX_FMT_YUYV)
		fill_yuyv_pattern((uint8_t *)buf_out.ptr, fmt_out.fmt.pix_mp.width, fmt_out.fmt.pix_mp.height);
	else
		fill_rgb24_pattern((uint8_t *)buf_out.ptr, fmt_out.fmt.pix_mp.width, fmt_out.fmt.pix_mp.height);

	enum v4l2_buf_type t_out = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE;
	enum v4l2_buf_type t_cap = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
	if (xioctl(fd, VIDIOC_STREAMON, &t_out) < 0 || xioctl(fd, VIDIOC_STREAMON, &t_cap) < 0) {
		fprintf(stderr, "[FAIL] %s: STREAMON failed: %s\n", label, strerror(errno));
		goto out_unmap;
	}

	double sum_ms = 0.0, min_ms = 1e9;
	uint32_t last_bytesused = 0;
	uint64_t last_cksum = 0;
	int total_runs = iters + 1; /* +1 warmup */
	for (int it = 0; it < total_runs; it++) {
		memset(&p_out, 0, sizeof(p_out));
		memset(&p_cap, 0, sizeof(p_cap));
		p_out.bytesused = in_bytes;
		p_out.length = buf_out.length;
		p_cap.length = buf_cap.length;

		struct v4l2_buffer bo = {.type = t_out, .memory = V4L2_MEMORY_MMAP, .index = 0, .m = {.planes = &p_out}, .length = 1};
		struct v4l2_buffer bc = {.type = t_cap, .memory = V4L2_MEMORY_MMAP, .index = 0, .m = {.planes = &p_cap}, .length = 1};

		double t0 = now_ms();
		if (xioctl(fd, VIDIOC_QBUF, &bc) < 0 || xioctl(fd, VIDIOC_QBUF, &bo) < 0) {
			fprintf(stderr, "[FAIL] %s: QBUF failed at iter %d: %s\n", label, it, strerror(errno));
			break;
		}
		if (xioctl(fd, VIDIOC_DQBUF, &bc) < 0 || xioctl(fd, VIDIOC_DQBUF, &bo) < 0) {
			fprintf(stderr, "[FAIL] %s: DQBUF failed at iter %d: %s\n", label, it, strerror(errno));
			break;
		}
		double dt = now_ms() - t0;

		uint32_t used = p_cap.bytesused;
		const uint8_t *cp = (const uint8_t *)buf_cap.ptr;
		uint32_t valid_len = used;
		if (is_jpeg) {
			if (used < 4 || cp[0] != 0xff || cp[1] != 0xd8) {
				fprintf(stderr, "[FAIL] %s: Invalid JPEG SOI (len=%u, head=%02x%02x)\n",
					label, used, cp[0], cp[1]);
				break;
			}
			uint32_t eoi = 0;
			for (uint32_t k = used; k >= 2; k--) {
				if (cp[k - 2] == 0xff && cp[k - 1] == 0xd9) {
					eoi = k;
					break;
				}
			}
			if (eoi == 0) {
				fprintf(stderr, "[FAIL] %s: Missing JPEG EOI 0xffd9 (len=%u)\n", label, used);
				break;
			}
			valid_len = eoi;
		} else {
			if (used == 0) {
				fprintf(stderr, "[FAIL] %s: zero bytes output\n", label);
				break;
			}
		}
		if (it > 0) {
			sum_ms += dt;
			if (dt < min_ms)
				min_ms = dt;
		}
		last_bytesused = valid_len;
		uint64_t sum = 0;
		for (uint32_t k = 0; k < valid_len; k++)
			sum += cp[k];
		last_cksum = sum;
	}

	xioctl(fd, VIDIOC_STREAMOFF, &t_out);
	xioctl(fd, VIDIOC_STREAMOFF, &t_cap);
	if (min_ms < 1e8) {
		printf("[%s] %-34s in=%ux%u out=%ux%u used=%u B avg=%.2f ms min=%.2f ms cksum=%llu\n",
		       last_cksum > 0 ? "PASS" : "WARN",
		       label,
		       fmt_out.fmt.pix_mp.width, fmt_out.fmt.pix_mp.height,
		       fmt_cap.fmt.pix_mp.width, fmt_cap.fmt.pix_mp.height,
		       last_bytesused, sum_ms / iters, min_ms,
		       (unsigned long long)last_cksum);
	} else {
		fprintf(stderr, "[FAIL] %s: completed 0 measured iterations (bytesused=%u)\n", label, last_bytesused);
	}

out_unmap:
	munmap(buf_out.ptr, buf_out.length);
	munmap(buf_cap.ptr, buf_cap.length);
	close(fd);
	return 0;
}

int main(void)
{
	printf("=== MT8183 Dedicated Fixed-Function Media ASIC Benchmarks (Zero GPU) ===\n");
	run_m2m_bench("/dev/video8", "mtk-jpeg-enc YUYV->JPEG 320x240",
		      320, 240, V4L2_PIX_FMT_YUYV, 320, 240, V4L2_PIX_FMT_JPEG, 85, -1, 1, 10);
	run_m2m_bench("/dev/video8", "mtk-jpeg-enc YUYV->JPEG 640x480",
		      640, 480, V4L2_PIX_FMT_YUYV, 640, 480, V4L2_PIX_FMT_JPEG, 85, -1, 1, 10);
	run_m2m_bench("/dev/video3", "mtk-mdp3 YUYV 320x240->160x120",
		      320, 240, V4L2_PIX_FMT_YUYV, 160, 120, V4L2_PIX_FMT_YUYV, -1, 0, 0, 10);
	run_m2m_bench("/dev/video3", "mtk-mdp3 YUYV 640x480->RGB3 96",
		      640, 480, V4L2_PIX_FMT_YUYV, 96, 96, V4L2_PIX_FMT_RGB24, -1, 0, 0, 10);
	run_m2m_bench("/dev/video3", "mtk-mdp3 YUYV->GREY+HFLIP 96x96",
		      640, 480, V4L2_PIX_FMT_YUYV, 96, 96, V4L2_PIX_FMT_GREY, -1, 1, 0, 10);
	run_m2m_bench("/dev/video3", "mtk-mdp3 RGB3 640x480->96x96",
		      640, 480, V4L2_PIX_FMT_RGB24, 96, 96, V4L2_PIX_FMT_RGB24, -1, 0, 0, 10);
	return 0;
}
