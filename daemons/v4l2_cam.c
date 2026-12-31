#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <linux/videodev2.h>
#include <math.h>
#include <poll.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

#ifndef V4L2_PIX_FMT_MTISP_SRGGB10
#define V4L2_PIX_FMT_MTISP_SRGGB10 v4l2_fourcc('M', 'B', 'R', 'A')
#endif
#ifndef V4L2_PIX_FMT_MTISP_SRGGB8
#define V4L2_PIX_FMT_MTISP_SRGGB8 v4l2_fourcc('M', 'B', 'R', '8')
#endif
#ifndef V4L2_PIX_FMT_MTISP_SBGGR8
#define V4L2_PIX_FMT_MTISP_SBGGR8 v4l2_fourcc('M', 'B', 'B', '8')
#endif

#define N_BUFS 3

typedef struct {
	void *start;
	size_t length;
} v4l2_buf_map_t;

typedef struct v4l2_cam {
	int vfd;
	int sfd;
	uint32_t width;
	uint32_t height;
	uint32_t stride;
	v4l2_buf_map_t bufs[N_BUFS];
	int nbufs;
	int streaming;
	int is_10bit;
	int vblank;
	int max_exposure;
	int isp_gamma_lsc;
	int isp_clahe;
	int black_level_8b;
	int crop_x0;
	int crop_y0;
	int crop_w;
	int crop_h;
	float als_lux;
	uint32_t awb_r_q8;
	uint32_t awb_b_q8;
	uint8_t srgb_lut[4096];
	uint16_t lsc_lut[96 * 96];
} v4l2_cam_t;

static int xioctl(int fd, unsigned long req, void *arg)
{
	int r;
	do {
		r = ioctl(fd, req, arg);
	} while (r < 0 && errno == EINTR);
	return r < 0 ? -errno : 0;
}

static int normalize_rot_deg(int rot)
{
	if (rot == 1 || rot == 180)
		return 180;
	if (rot == 90)
		return 90;
	if (rot == 270)
		return 270;
	return 0;
}

static int find_ov02a10_subdev(char *out, size_t out_sz)
{
	char sys_path[128], name[128];
	for (int i = 0; i < 32; i++) {
		snprintf(sys_path, sizeof(sys_path), "/sys/class/video4linux/v4l-subdev%d/name", i);
		FILE *f = fopen(sys_path, "r");
		if (!f)
			continue;
		size_t n = fread(name, 1, sizeof(name) - 1, f);
		fclose(f);
		name[n] = '\0';
		if (strncmp(name, "ov02a10", 7) == 0) {
			snprintf(out, out_sz, "/dev/v4l-subdev%d", i);
			return 0;
		}
	}
	return -ENOENT;
}

static int set_subdev_ctrl(int sfd, uint32_t id, int32_t val)
{
	struct v4l2_control ctrl = { .id = id, .value = val };
	return xioctl(sfd, VIDIOC_S_CTRL, &ctrl);
}

int v4l2_cam_set_vblank(v4l2_cam_t *cam, int vblank)
{
	if (!cam || cam->sfd < 0)
		return -EINVAL;
	if (vblank < 190) vblank = 190;
	if (vblank > 7151) vblank = 7151;
	int rc = set_subdev_ctrl(cam->sfd, 0x009e0901U, vblank);
	if (rc < 0)
		return rc;
	cam->vblank = vblank;
	int max_exp = (int)cam->height + vblank - 4;
	if (max_exp < 4) max_exp = 4;
	if (max_exp > 7196) max_exp = 7196;
	cam->max_exposure = max_exp;
	return 0;
}

int v4l2_cam_set_isp(v4l2_cam_t *cam, int enable_gamma_lsc, int enable_clahe, int black_level_8b)
{
	if (!cam)
		return -EINVAL;
	if (black_level_8b < 0) black_level_8b = 0;
	if (black_level_8b > 32) black_level_8b = 32;
	cam->isp_gamma_lsc = enable_gamma_lsc ? 1 : 0;
	cam->isp_clahe = enable_clahe ? 1 : 0;
	cam->black_level_8b = black_level_8b;
	return 0;
}

int v4l2_cam_set_als_lux(v4l2_cam_t *cam, float lux)
{
	if (!cam)
		return -EINVAL;
	cam->als_lux = lux;
	return 0;
}

int v4l2_cam_set_crop(v4l2_cam_t *cam, int x0, int y0, int w, int h)
{
	if (!cam)
		return -EINVAL;
	if (w <= 0 || h <= 0) {
		cam->crop_x0 = 0;
		cam->crop_y0 = 0;
		cam->crop_w = 0;
		cam->crop_h = 0;
		return 0;
	}
	int max_w = (int)(cam->width & ~3U);
	int max_h = (int)(cam->height & ~1U);
	if (max_w < 96 || max_h < 96)
		return -EINVAL;
	if (x0 < 0) x0 = 0;
	if (y0 < 0) y0 = 0;
	x0 &= ~3;
	y0 &= ~1;
	if (x0 > max_w - 96) x0 = (max_w - 96) & ~3;
	if (y0 > max_h - 96) y0 = (max_h - 96) & ~1;
	w &= ~3;
	h &= ~1;
	if (w < 96) w = 96;
	if (h < 96) h = 96;
	if (x0 + w > max_w) w = (max_w - x0) & ~3;
	if (y0 + h > max_h) h = (max_h - y0) & ~1;
	if (w < 96 || h < 96)
		return -EINVAL;
	cam->crop_x0 = x0;
	cam->crop_y0 = y0;
	cam->crop_w = w;
	cam->crop_h = h;
	return 0;
}

int v4l2_cam_get_info(v4l2_cam_t *cam, int *is_10bit_out, int *awb_r_q8_out, int *awb_b_q8_out)
{
	if (!cam)
		return -EINVAL;
	if (is_10bit_out) *is_10bit_out = cam->is_10bit;
	if (awb_r_q8_out) *awb_r_q8_out = (int)cam->awb_r_q8;
	if (awb_b_q8_out) *awb_b_q8_out = (int)cam->awb_b_q8;
	return 0;
}

v4l2_cam_t *v4l2_cam_open(const char *video_dev, const char *subdev_path)
{
	char auto_subdev[64];
	const char *vdev = (video_dev && video_dev[0]) ? video_dev : "/dev/video1";
	const char *sdev = subdev_path;

	if (!sdev || !sdev[0]) {
		if (find_ov02a10_subdev(auto_subdev, sizeof(auto_subdev)) == 0)
			sdev = auto_subdev;
		else
			sdev = "/dev/v4l-subdev4";
	}

	v4l2_cam_t *cam = calloc(1, sizeof(*cam));
	if (!cam)
		return NULL;
	cam->vfd = -1;
	cam->sfd = -1;
	cam->isp_gamma_lsc = 1;
	cam->isp_clahe = 1;
	cam->black_level_8b = 12;
	cam->als_lux = -1.0f;
	cam->awb_r_q8 = 302U;
	cam->awb_b_q8 = 320U;

	/* Precompute 12-bit soft-knee + standard sRGB OETF lookup table */
	for (int i = 0; i < 4096; i++) {
		float x = (float)i / 4095.0f;
		if (x > 0.90f)
			x = 0.90f + 0.10f * tanhf((x - 0.90f) / 0.15f);
		float y = (x <= 0.0031308f)
			? (12.92f * x)
			: (1.055f * powf(x, 1.0f / 2.4f) - 0.055f);
		int v = (int)(y * 255.0f + 0.5f);
		if (v < 0) v = 0;
		if (v > 255) v = 255;
		cam->srgb_lut[i] = (uint8_t)v;
	}

	/* Precompute radial vignette lens shading correction (Q8, 1.0x center -> 1.30x corners) */
	const float inv_r2max = 1.0f / (47.5f * 47.5f + 47.5f * 47.5f);
	for (int y = 0; y < 96; y++) {
		float dy = (float)y - 47.5f;
		for (int x = 0; x < 96; x++) {
			float dx = (float)x - 47.5f;
			float r2 = (dx * dx + dy * dy) * inv_r2max;
			float gain = 1.0f + 0.30f * r2;
			cam->lsc_lut[y * 96 + x] = (uint16_t)(gain * 256.0f + 0.5f);
		}
	}

	cam->vfd = open(vdev, O_RDWR | O_CLOEXEC);
	if (cam->vfd < 0)
		goto fail;

	cam->sfd = open(sdev, O_RDWR | O_CLOEXEC);
	if (cam->sfd < 0)
		goto fail;

	static const uint32_t fmts[] = {
		V4L2_PIX_FMT_MTISP_SRGGB10,
		V4L2_PIX_FMT_MTISP_SRGGB8,
		V4L2_PIX_FMT_MTISP_SBGGR8,
		V4L2_PIX_FMT_SRGGB8,
	};
	struct v4l2_format fmt;
	int fmt_ok = 0;
	for (size_t fi = 0; fi < sizeof(fmts) / sizeof(fmts[0]); fi++) {
		memset(&fmt, 0, sizeof(fmt));
		fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
		fmt.fmt.pix_mp.width = 1600;
		fmt.fmt.pix_mp.height = 1200;
		fmt.fmt.pix_mp.pixelformat = fmts[fi];
		fmt.fmt.pix_mp.field = V4L2_FIELD_NONE;
		fmt.fmt.pix_mp.num_planes = 1;
		if (xioctl(cam->vfd, VIDIOC_S_FMT, &fmt) == 0 &&
		    fmt.fmt.pix_mp.pixelformat == fmts[fi]) {
			cam->is_10bit = (fmts[fi] == V4L2_PIX_FMT_MTISP_SRGGB10) ? 1 : 0;
			fmt_ok = 1;
			break;
		}
	}
	if (!fmt_ok)
		goto fail;

	cam->width = fmt.fmt.pix_mp.width;
	cam->height = fmt.fmt.pix_mp.height;
	cam->stride = fmt.fmt.pix_mp.plane_fmt[0].bytesperline;
	if (cam->is_10bit) {
		uint32_t min_bpl = (cam->width * 5U) >> 2;
		if (cam->stride < min_bpl)
			cam->stride = min_bpl;
	} else if (cam->stride < cam->width) {
		cam->stride = cam->width;
	}

	/* Default to VBLANK=2000 (~76.6 ms / 13.1 FPS) for responsive streaming */
	if (v4l2_cam_set_vblank(cam, 2000) < 0) {
		cam->vblank = 2000;
		cam->max_exposure = 3196;
	}

	struct v4l2_requestbuffers req;
	memset(&req, 0, sizeof(req));
	req.count = N_BUFS;
	req.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
	req.memory = V4L2_MEMORY_MMAP;
	if (xioctl(cam->vfd, VIDIOC_REQBUFS, &req) < 0 || req.count == 0)
		goto fail;
	cam->nbufs = (int)(req.count < N_BUFS ? req.count : N_BUFS);

	for (int i = 0; i < cam->nbufs; i++) {
		struct v4l2_buffer buf;
		struct v4l2_plane planes[1];
		memset(&buf, 0, sizeof(buf));
		memset(planes, 0, sizeof(planes));
		buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
		buf.memory = V4L2_MEMORY_MMAP;
		buf.index = (uint32_t)i;
		buf.length = 1;
		buf.m.planes = planes;
		if (xioctl(cam->vfd, VIDIOC_QUERYBUF, &buf) < 0)
			goto fail;

		void *p = mmap(NULL, planes[0].length, PROT_READ | PROT_WRITE,
			       MAP_SHARED, cam->vfd, (off_t)planes[0].m.mem_offset);
		if (p == MAP_FAILED)
			goto fail;
		cam->bufs[i].start = p;
		cam->bufs[i].length = planes[0].length;

		if (xioctl(cam->vfd, VIDIOC_QBUF, &buf) < 0)
			goto fail;
	}

	enum v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
	if (xioctl(cam->vfd, VIDIOC_STREAMON, &type) < 0)
		goto fail;
	cam->streaming = 1;
	return cam;

fail:
	for (int i = 0; i < cam->nbufs; i++) {
		if (cam->bufs[i].start && cam->bufs[i].start != MAP_FAILED)
			munmap(cam->bufs[i].start, cam->bufs[i].length);
	}
	if (cam->sfd >= 0)
		close(cam->sfd);
	if (cam->vfd >= 0)
		close(cam->vfd);
	free(cam);
	return NULL;
}

int v4l2_cam_set_exposure(v4l2_cam_t *cam, int exposure, int gain)
{
	if (!cam || cam->sfd < 0)
		return -EINVAL;
	int max_exp = cam->max_exposure > 4 ? cam->max_exposure : 1386;
	if (exposure < 4) exposure = 4;
	if (exposure > max_exp) exposure = max_exp;
	if (gain < 16) gain = 16;
	if (gain > 248) gain = 248;
	int r1 = set_subdev_ctrl(cam->sfd, 0x00980911U, exposure);
	int r2 = set_subdev_ctrl(cam->sfd, 0x009e0903U, gain);
	return r1 < 0 ? r1 : r2;
}

static void apply_clahe_96x96(uint8_t *img)
{
	uint8_t tile_lut[4][4][64];
	const uint32_t clip_lim = 24U;
	const uint32_t tile_pix = 24U * 24U;

	for (int ty = 0; ty < 4; ty++) {
		int y0 = ty * 24;
		for (int tx = 0; tx < 4; tx++) {
			int x0 = tx * 24;
			uint32_t hist[64];
			memset(hist, 0, sizeof(hist));
			for (int y = y0; y < y0 + 24; y++) {
				const uint8_t *row = img + y * 96 + x0;
				for (int x = 0; x < 24; x++)
					hist[row[x] >> 2]++;
			}
			uint32_t excess = 0;
			for (int b = 0; b < 64; b++) {
				if (hist[b] > clip_lim) {
					excess += hist[b] - clip_lim;
					hist[b] = clip_lim;
				}
			}
			uint32_t add = excess >> 6;
			uint32_t rem = excess & 63U;
			for (uint32_t b = 0; b < 64U; b++)
				hist[b] += add + (b < rem ? 1U : 0U);

			uint32_t csum = 0;
			for (int b = 0; b < 64; b++) {
				csum += hist[b];
				uint32_t mv = (csum * 255U + (tile_pix >> 1)) / tile_pix;
				if (mv > 255U) mv = 255U;
				tile_lut[ty][tx][b] = (uint8_t)mv;
			}
		}
	}

	uint8_t out_tmp[96 * 96];
	for (int y = 0; y < 96; y++) {
		int ty0, ty1, ay;
		if (y <= 12) {
			ty0 = ty1 = 0; ay = 0;
		} else if (y >= 84) {
			ty0 = ty1 = 3; ay = 0;
		} else {
			int rel = y - 12;
			ty0 = rel / 24;
			ty1 = ty0 + 1;
			ay = rel - ty0 * 24;
		}
		int wy0 = 24 - ay;

		for (int x = 0; x < 96; x++) {
			int tx0, tx1, ax;
			if (x <= 12) {
				tx0 = tx1 = 0; ax = 0;
			} else if (x >= 84) {
				tx0 = tx1 = 3; ax = 0;
			} else {
				int rel = x - 12;
				tx0 = rel / 24;
				tx1 = tx0 + 1;
				ax = rel - tx0 * 24;
			}
			int wx0 = 24 - ax;
			uint8_t orig = img[y * 96 + x];
			uint8_t bin = orig >> 2;
			uint32_t v00 = tile_lut[ty0][tx0][bin];
			uint32_t v01 = tile_lut[ty0][tx1][bin];
			uint32_t v10 = tile_lut[ty1][tx0][bin];
			uint32_t v11 = tile_lut[ty1][tx1][bin];
			uint32_t top = v00 * (uint32_t)wx0 + v01 * (uint32_t)ax;
			uint32_t bot = v10 * (uint32_t)wx0 + v11 * (uint32_t)ax;
			uint32_t clahe_v = (top * (uint32_t)wy0 + bot * (uint32_t)ay + 288U) / 576U;
			out_tmp[y * 96 + x] = (uint8_t)(((uint32_t)orig + clahe_v + 1U) >> 1);
		}
	}
	memcpy(img, out_tmp, sizeof(out_tmp));
}

static inline void finish_bayer_pixel(v4l2_cam_t *cam, int ox, int oy,
				      uint32_t acc_r, uint32_t acc_g, uint32_t acc_b,
				      uint32_t n_quads, int is_10bit, int use_isp,
				      int bl12, int denom12, int grid_w, int grid_h,
				      uint8_t *dst, int dw, int dh, int is_rgb, int rot,
				      int roi_x0, int roi_x1, int roi_y0, int roi_y1,
				      uint64_t *frame_r_sum, uint64_t *frame_g_sum,
				      uint64_t *frame_b_sum, uint32_t *awb_pix,
				      uint64_t *roi_sum, uint32_t *roi_cnt, uint32_t *roi_hist)
{
	int dx, dy;
	if (rot == 90) {
		dx = (dw - 1) - oy;
		dy = ox;
	} else if (rot == 180) {
		dx = (dw - 1) - ox;
		dy = (dh - 1) - oy;
	} else if (rot == 270) {
		dx = oy;
		dy = (dh - 1) - ox;
	} else {
		dx = ox;
		dy = oy;
	}

	uint8_t val = 0;
	if (n_quads > 0U) {
		int r_lin = is_10bit
			? ((int)((acc_r << 2) / n_quads) - bl12)
			: ((int)((acc_r << 4) / n_quads) - bl12);
		int g_lin = is_10bit
			? ((int)((acc_g << 1) / n_quads) - bl12)
			: ((int)((acc_g << 3) / n_quads) - bl12);
		int b_lin = is_10bit
			? ((int)((acc_b << 2) / n_quads) - bl12)
			: ((int)((acc_b << 4) / n_quads) - bl12);
		if (r_lin < 0) r_lin = 0;
		if (g_lin < 0) g_lin = 0;
		if (b_lin < 0) b_lin = 0;

		/* Highlight- & shadow-excluded Gray-World accumulation */
		if (g_lin > 220 && g_lin < 3600) {
			*frame_r_sum += (uint64_t)r_lin;
			*frame_g_sum += (uint64_t)g_lin;
			*frame_b_sum += (uint64_t)b_lin;
			(*awb_pix)++;
		}

		int r12 = (r_lin * (int)cam->awb_r_q8) >> 8;
		int g12 = g_lin;
		int b12 = (b_lin * (int)cam->awb_b_q8) >> 8;

		if (is_rgb) {
			r12 = (r12 * 4095) / denom12;
			g12 = (g12 * 4095) / denom12;
			b12 = (b12 * 4095) / denom12;
			if (grid_w == 96 && grid_h == 96) {
				int lsc = (int)cam->lsc_lut[oy * 96 + ox];
				r12 = (r12 * lsc) >> 8;
				g12 = (g12 * lsc) >> 8;
				b12 = (b12 * lsc) >> 8;
			}
			int rc = (287 * r12 - 15 * g12 - 16 * b12) >> 8;
			int gc = (-15 * r12 + 287 * g12 - 16 * b12) >> 8;
			int bc = (-16 * r12 - 15 * g12 + 287 * b12) >> 8;
			if (rc < 0) rc = 0;
			if (rc > 4095) rc = 4095;
			if (gc < 0) gc = 0;
			if (gc > 4095) gc = 4095;
			if (bc < 0) bc = 0;
			if (bc > 4095) bc = 4095;
			uint8_t rv = cam->srgb_lut[rc];
			uint8_t gv = cam->srgb_lut[gc];
			uint8_t bv = cam->srgb_lut[bc];
			size_t p_off = ((size_t)dy * (size_t)dw + (size_t)dx) * 3U;
			dst[p_off + 0U] = rv;
			dst[p_off + 1U] = gv;
			dst[p_off + 2U] = bv;
			val = (uint8_t)((77U * rv + 150U * gv + 29U * bv) >> 8);
		} else {
			if (use_isp) {
				int y12 = (77 * r12 + 150 * g12 + 29 * b12) >> 8;
				y12 = (y12 * 4095) / denom12;
				if (grid_w == 96 && grid_h == 96)
					y12 = (y12 * (int)cam->lsc_lut[oy * 96 + ox]) >> 8;
				if (y12 < 0) y12 = 0;
				if (y12 > 4095) y12 = 4095;
				val = cam->srgb_lut[y12];
			} else {
				int lin = (r_lin + 2 * g_lin + b_lin) >> 2;
				int v8 = (lin * 255) / denom12;
				if (v8 < 0) v8 = 0;
				if (v8 > 255) v8 = 255;
				val = (uint8_t)v8;
			}
			dst[dy * dw + dx] = val;
		}
	} else if (is_rgb) {
		size_t p_off = ((size_t)dy * (size_t)dw + (size_t)dx) * 3U;
		dst[p_off + 0U] = 0;
		dst[p_off + 1U] = 0;
		dst[p_off + 2U] = 0;
	} else {
		dst[dy * dw + dx] = 0;
	}

	if (oy >= roi_y0 && oy < roi_y1 && ox >= roi_x0 && ox < roi_x1) {
		*roi_sum += val;
		(*roi_cnt)++;
		roi_hist[val]++;
	}
}

static void downsample_bayer_common(v4l2_cam_t *cam, const uint8_t *src,
				    uint32_t sw, uint32_t sh, uint32_t stride,
				    uint8_t *dst, int dw, int dh, int is_rgb, int rot_in,
				    float *mean_luma_out, float *p50_out, float *p98_out)
{
	int rot = normalize_rot_deg(rot_in);
	int grid_w = (rot == 90 || rot == 270) ? dh : dw;
	int grid_h = (rot == 90 || rot == 270) ? dw : dh;

	uint32_t crop_w = sw & ~1U;
	uint32_t crop_h = sh & ~1U;
	uint32_t crop_x0 = 0U;
	uint32_t crop_y0 = 0U;

	if (cam->crop_w >= 96 && cam->crop_h >= 96 &&
	    (uint32_t)cam->crop_x0 + (uint32_t)cam->crop_w <= sw &&
	    (uint32_t)cam->crop_y0 + (uint32_t)cam->crop_h <= sh) {
		crop_x0 = (uint32_t)cam->crop_x0 & ~3U;
		crop_y0 = (uint32_t)cam->crop_y0 & ~1U;
		crop_w = (uint32_t)cam->crop_w & ~3U;
		crop_h = (uint32_t)cam->crop_h & ~1U;
	} else if (grid_w == grid_h && sw > sh) {
		crop_w = crop_h;
		crop_x0 = ((sw - crop_w) >> 1) & ~1U;
	} else if (grid_w == grid_h && sh > sw) {
		crop_h = crop_w;
		crop_y0 = ((sh - crop_h) >> 1) & ~1U;
	}

	int roi_y0 = grid_h / 5;
	int roi_y1 = grid_h - roi_y0;
	int roi_x0 = grid_w / 5;
	int roi_x1 = grid_w - roi_x0;
	uint64_t roi_sum = 0;
	uint32_t roi_cnt = 0;
	uint32_t roi_hist[256];
	memset(roi_hist, 0, sizeof(roi_hist));

	uint64_t frame_r_sum = 0;
	uint64_t frame_g_sum = 0;
	uint64_t frame_b_sum = 0;
	uint32_t awb_pix = 0;

	int use_isp = cam->isp_gamma_lsc;
	int is_10bit = cam->is_10bit;
	int bl12 = cam->black_level_8b << 4;
	int denom12 = 4095 - bl12;
	if (denom12 < 1)
		denom12 = 1;

	if (grid_w > 0 && grid_w <= 640) {
		uint32_t sx0_arr[640], sx1_arr[640];
		uint32_t base_x = sw;
		uint32_t end_x = 0;

		for (int ox = 0; ox < grid_w; ox++) {
			uint32_t sx0 = crop_x0 + (uint32_t)((ox * (uint64_t)crop_w) / (uint32_t)grid_w);
			uint32_t sx1 = crop_x0 + (uint32_t)(((ox + 1) * (uint64_t)crop_w) / (uint32_t)grid_w);
			if (is_10bit) {
				sx0 &= ~3U;
				sx1 = (sx1 + 3U) & ~3U;
				if (sx1 > (sw & ~3U)) sx1 = sw & ~3U;
				if (sx1 <= sx0 && sx0 + 4U <= sw) sx1 = sx0 + 4U;
			} else {
				sx0 &= ~1U;
				sx1 &= ~1U;
				if (sx1 <= sx0) sx1 = sx0 + 2U;
				if (sx1 > sw) sx1 = sw & ~1U;
			}
			sx0_arr[ox] = sx0;
			sx1_arr[ox] = sx1;
			if (sx0 < base_x) base_x = sx0;
			if (sx1 > end_x) end_x = sx1;
		}

		size_t base_bo = is_10bit ? (((size_t)base_x >> 2) * 5U) : (size_t)base_x;
		size_t copy_len = (end_x >= base_x)
			? (is_10bit ? (((size_t)(end_x - base_x) >> 2) * 5U) : (size_t)(end_x - base_x))
			: 0U;

		if (copy_len > 0U && copy_len <= 2048U) {
			uint32_t acc_r[640], acc_g[640], acc_b[640], nq[640];
			_Alignas(64) uint8_t row0_buf[2048];
			_Alignas(64) uint8_t row1_buf[2048];

			for (int oy = 0; oy < grid_h; oy++) {
				uint32_t sy0 = (crop_y0 + (uint32_t)((oy * (uint64_t)crop_h) / (uint32_t)grid_h)) & ~1U;
				uint32_t sy1 = (crop_y0 + (uint32_t)(((oy + 1) * (uint64_t)crop_h) / (uint32_t)grid_h)) & ~1U;
				if (sy1 <= sy0) sy1 = sy0 + 2U;
				if (sy1 > sh) sy1 = sh & ~1U;
				uint32_t bin_h = (sy1 > sy0) ? (sy1 - sy0) : 0U;
				uint32_t y_step = (bin_h >= 12U) ? 6U : ((bin_h >= 6U) ? 4U : 2U);
				uint32_t y_start = (bin_h >= 12U) ? (sy0 + 2U) : sy0;
				if (y_start + 1U >= sy1) y_start = sy0;

				memset(acc_r, 0, (size_t)grid_w * sizeof(uint32_t));
				memset(acc_g, 0, (size_t)grid_w * sizeof(uint32_t));
				memset(acc_b, 0, (size_t)grid_w * sizeof(uint32_t));
				memset(nq, 0, (size_t)grid_w * sizeof(uint32_t));

				for (uint32_t y = y_start; y + 1U < sy1; y += y_step) {
					/* Burst-copy WC/uncached DMA scanlines into L1 stack buffers */
					memcpy(row0_buf, src + (size_t)y * stride + base_bo, copy_len);
					memcpy(row1_buf, src + (size_t)(y + 1U) * stride + base_bo, copy_len);

					for (int ox = 0; ox < grid_w; ox++) {
						uint32_t xs = sx0_arr[ox];
						uint32_t xe = sx1_arr[ox];
						if (is_10bit) {
							for (uint32_t x = xs; x + 3U < xe; x += 4U) {
								size_t bo = ((size_t)(x - base_x) >> 2) * 5U;
								uint32_t w0, w1;
								memcpy(&w0, row0_buf + bo, 4);
								memcpy(&w1, row1_buf + bo, 4);
								uint64_t v0 = (uint64_t)w0 | ((uint64_t)row0_buf[bo + 4] << 32);
								uint64_t v1 = (uint64_t)w1 | ((uint64_t)row1_buf[bo + 4] << 32);
								uint32_t r_p0 = (uint32_t)(v0 & 0x3FFU);
								uint32_t r_p1 = (uint32_t)((v0 >> 10) & 0x3FFU);
								uint32_t r_p2 = (uint32_t)((v0 >> 20) & 0x3FFU);
								uint32_t r_p3 = (uint32_t)((v0 >> 30) & 0x3FFU);
								uint32_t b_p0 = (uint32_t)(v1 & 0x3FFU);
								uint32_t b_p1 = (uint32_t)((v1 >> 10) & 0x3FFU);
								uint32_t b_p2 = (uint32_t)((v1 >> 20) & 0x3FFU);
								uint32_t b_p3 = (uint32_t)((v1 >> 30) & 0x3FFU);
								acc_r[ox] += r_p0 + r_p2;
								acc_g[ox] += r_p1 + r_p3 + b_p0 + b_p2;
								acc_b[ox] += b_p1 + b_p3;
								nq[ox] += 2U;
							}
						} else {
							const uint8_t *r0 = row0_buf + (size_t)(xs - base_x);
							const uint8_t *r1 = row1_buf + (size_t)(xs - base_x);
							uint32_t len = xe - xs;
							uint32_t k = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
							for (; k + 31U < len; k += 32U) {
								uint8x16x2_t a0 = vld2q_u8(r0 + k);
								uint8x16x2_t a1 = vld2q_u8(r1 + k);
								acc_r[ox] += vaddlvq_u8(a0.val[0]);
								acc_g[ox] += (uint32_t)vaddlvq_u8(a0.val[1]) + (uint32_t)vaddlvq_u8(a1.val[0]);
								acc_b[ox] += vaddlvq_u8(a1.val[1]);
								nq[ox] += 16U;
							}
#endif
							for (; k + 1U < len; k += 2U) {
								acc_r[ox] += (uint32_t)r0[k];
								acc_g[ox] += (uint32_t)r0[k + 1U] + (uint32_t)r1[k];
								acc_b[ox] += (uint32_t)r1[k + 1U];
								nq[ox]++;
							}
						}
					}
				}

				for (int ox = 0; ox < grid_w; ox++) {
					finish_bayer_pixel(cam, ox, oy, acc_r[ox], acc_g[ox], acc_b[ox], nq[ox],
							   is_10bit, use_isp, bl12, denom12, grid_w, grid_h,
							   dst, dw, dh, is_rgb, rot, roi_x0, roi_x1, roi_y0, roi_y1,
							   &frame_r_sum, &frame_g_sum, &frame_b_sum, &awb_pix,
							   &roi_sum, &roi_cnt, roi_hist);
				}
			}
			goto post_downsample;
		}
	}

	for (int oy = 0; oy < grid_h; oy++) {
		uint32_t sy0 = (crop_y0 + (uint32_t)((oy * (uint64_t)crop_h) / (uint32_t)grid_h)) & ~1U;
		uint32_t sy1 = (crop_y0 + (uint32_t)(((oy + 1) * (uint64_t)crop_h) / (uint32_t)grid_h)) & ~1U;
		if (sy1 <= sy0) sy1 = sy0 + 2U;
		if (sy1 > sh) sy1 = sh & ~1U;

		for (int ox = 0; ox < grid_w; ox++) {
			uint32_t sx0 = crop_x0 + (uint32_t)((ox * (uint64_t)crop_w) / (uint32_t)grid_w);
			uint32_t sx1 = crop_x0 + (uint32_t)(((ox + 1) * (uint64_t)crop_w) / (uint32_t)grid_w);
			uint32_t acc_r = 0, acc_g = 0, acc_b = 0;
			uint32_t n_quads = 0;

			if (is_10bit) {
				sx0 &= ~3U;
				sx1 = (sx1 + 3U) & ~3U;
				if (sx1 > (sw & ~3U)) sx1 = sw & ~3U;
				if (sx1 <= sx0 && sx0 + 4U <= sw) sx1 = sx0 + 4U;

				for (uint32_t y = sy0; y + 1U < sy1; y += 2U) {
					const uint8_t *r0 = src + (size_t)y * stride;
					const uint8_t *r1 = r0 + stride;
					for (uint32_t x = sx0; x + 3U < sx1; x += 4U) {
						size_t bo = ((size_t)x >> 2) * 5U;
						const uint8_t *q0 = r0 + bo;
						const uint8_t *q1 = r1 + bo;
						uint32_t r_p0 = (uint32_t)q0[0] | (((uint32_t)q0[1] & 3U) << 8);
						uint32_t r_p1 = ((uint32_t)q0[1] >> 2) | (((uint32_t)q0[2] & 15U) << 6);
						uint32_t r_p2 = ((uint32_t)q0[2] >> 4) | (((uint32_t)q0[3] & 63U) << 4);
						uint32_t r_p3 = ((uint32_t)q0[3] >> 6) | ((uint32_t)q0[4] << 2);
						uint32_t b_p0 = (uint32_t)q1[0] | (((uint32_t)q1[1] & 3U) << 8);
						uint32_t b_p1 = ((uint32_t)q1[1] >> 2) | (((uint32_t)q1[2] & 15U) << 6);
						uint32_t b_p2 = ((uint32_t)q1[2] >> 4) | (((uint32_t)q1[3] & 63U) << 4);
						uint32_t b_p3 = ((uint32_t)q1[3] >> 6) | ((uint32_t)q1[4] << 2);
						acc_r += r_p0 + r_p2;
						acc_g += r_p1 + r_p3 + b_p0 + b_p2;
						acc_b += b_p1 + b_p3;
						n_quads += 2U;
					}
				}
			} else {
				sx0 &= ~1U;
				sx1 &= ~1U;
				if (sx1 <= sx0) sx1 = sx0 + 2U;
				if (sx1 > sw) sx1 = sw & ~1U;

				for (uint32_t y = sy0; y + 1U < sy1; y += 2U) {
					const uint8_t *r0 = src + (size_t)y * stride;
					const uint8_t *r1 = r0 + stride;
					uint32_t x = sx0;
#if defined(__ARM_NEON) || defined(__aarch64__)
					for (; x + 31U < sx1; x += 32U) {
						uint8x16x2_t a0 = vld2q_u8(r0 + x);
						uint8x16x2_t a1 = vld2q_u8(r1 + x);
						acc_r += vaddlvq_u8(a0.val[0]);
						acc_g += (uint32_t)vaddlvq_u8(a0.val[1]) + (uint32_t)vaddlvq_u8(a1.val[0]);
						acc_b += vaddlvq_u8(a1.val[1]);
						n_quads += 16U;
					}
#endif
					for (; x + 1U < sx1; x += 2U) {
						acc_r += (uint32_t)r0[x];
						acc_g += (uint32_t)r0[x + 1U] + (uint32_t)r1[x];
						acc_b += (uint32_t)r1[x + 1U];
						n_quads++;
					}
				}
			}

			finish_bayer_pixel(cam, ox, oy, acc_r, acc_g, acc_b, n_quads,
					   is_10bit, use_isp, bl12, denom12, grid_w, grid_h,
					   dst, dw, dh, is_rgb, rot, roi_x0, roi_x1, roi_y0, roi_y1,
					   &frame_r_sum, &frame_g_sum, &frame_b_sum, &awb_pix,
					   &roi_sum, &roi_cnt, roi_hist);
		}
	}

post_downsample:

	/* Highlight-excluded + ALS-anchored Gray-World AWB (75% prev + 18% GW + 7% ALS) */
	uint32_t als_r = 302U, als_b = 320U;
	if (cam->als_lux >= 0.0f) {
		float t = (cam->als_lux - 25.0f) / 125.0f;
		if (t < 0.0f) t = 0.0f;
		if (t > 1.0f) t = 1.0f;
		als_r = (uint32_t)(285.0f + 30.0f * t + 0.5f);
		als_b = (uint32_t)(345.0f - 50.0f * t + 0.5f);
	}
	if (awb_pix > 128U && frame_g_sum > 0ULL && frame_r_sum > 0ULL && frame_b_sum > 0ULL) {
		uint64_t gw_r = (frame_g_sum << 8) / frame_r_sum;
		uint64_t gw_b = (frame_g_sum << 8) / frame_b_sum;
		if (gw_r < 160ULL) gw_r = 160ULL;
		if (gw_r > 600ULL) gw_r = 600ULL;
		if (gw_b < 160ULL) gw_b = 160ULL;
		if (gw_b > 600ULL) gw_b = 600ULL;
		uint32_t target_r = (uint32_t)((gw_r * 72ULL + (uint64_t)als_r * 28ULL) / 100ULL);
		uint32_t target_b = (uint32_t)((gw_b * 72ULL + (uint64_t)als_b * 28ULL) / 100ULL);
		cam->awb_r_q8 = (uint32_t)((cam->awb_r_q8 * 3U + target_r + 2U) >> 2);
		cam->awb_b_q8 = (uint32_t)((cam->awb_b_q8 * 3U + target_b + 2U) >> 2);
	}

	if (mean_luma_out)
		*mean_luma_out = roi_cnt ? (float)roi_sum / (float)roi_cnt : 0.0f;

	if (p50_out || p98_out) {
		float p50 = 0.0f, p98 = 0.0f;
		if (roi_cnt > 0U) {
			uint32_t t50 = (roi_cnt + 1U) >> 1;
			uint32_t t98 = (roi_cnt * 98U + 99U) / 100U;
			uint32_t cum = 0;
			int got50 = 0, got98 = 0;
			for (int b = 0; b < 256; b++) {
				cum += roi_hist[b];
				if (!got50 && cum >= t50) {
					p50 = (float)b;
					got50 = 1;
				}
				if (!got98 && cum >= t98) {
					p98 = (float)b;
					got98 = 1;
					break;
				}
			}
		}
		if (p50_out) *p50_out = p50;
		if (p98_out) *p98_out = p98;
	}

	if (!is_rgb && cam->isp_clahe && dw == 96 && dh == 96)
		apply_clahe_96x96(dst);
}

static int grab_common(v4l2_cam_t *cam, uint8_t *out, int out_w, int out_h,
		       int is_rgb, int rotate_deg, int wait_fresh,
		       float *mean_luma_out, float *p50_out, float *p98_out)
{
	if (!cam || !cam->streaming || !out || out_w <= 0 || out_h <= 0)
		return -EINVAL;

	struct pollfd pfd = { .fd = cam->vfd, .events = POLLIN };
	int drained = 0;

	/* Drain any stale queued buffers; when wait_fresh==0 keep the latest ready one */
	for (;;) {
		int pr = poll(&pfd, 1, 0);
		if (pr <= 0 || !(pfd.revents & POLLIN))
			break;
		struct v4l2_buffer buf;
		struct v4l2_plane planes[1];
		memset(&buf, 0, sizeof(buf));
		memset(planes, 0, sizeof(planes));
		buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
		buf.memory = V4L2_MEMORY_MMAP;
		buf.length = 1;
		buf.m.planes = planes;
		if (xioctl(cam->vfd, VIDIOC_DQBUF, &buf) < 0)
			break;

		if (!wait_fresh && (drained + 1 >= cam->nbufs || poll(&pfd, 1, 0) <= 0 || !(pfd.revents & POLLIN))) {
			downsample_bayer_common(cam, (const uint8_t *)cam->bufs[buf.index].start,
						cam->width, cam->height, cam->stride,
						out, out_w, out_h, is_rgb, rotate_deg,
						mean_luma_out, p50_out, p98_out);
			xioctl(cam->vfd, VIDIOC_QBUF, &buf);
			return 0;
		}
		if (xioctl(cam->vfd, VIDIOC_QBUF, &buf) < 0)
			return -errno;
		if (++drained >= cam->nbufs)
			break;
	}

	int pr = poll(&pfd, 1, 2000);
	if (pr == 0)
		return -ETIMEDOUT;
	if (pr < 0)
		return -errno;

	struct v4l2_buffer buf;
	struct v4l2_plane planes[1];
	memset(&buf, 0, sizeof(buf));
	memset(planes, 0, sizeof(planes));
	buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
	buf.memory = V4L2_MEMORY_MMAP;
	buf.length = 1;
	buf.m.planes = planes;
	int rc = xioctl(cam->vfd, VIDIOC_DQBUF, &buf);
	if (rc < 0)
		return rc;

	downsample_bayer_common(cam, (const uint8_t *)cam->bufs[buf.index].start,
				cam->width, cam->height, cam->stride,
				out, out_w, out_h, is_rgb, rotate_deg,
				mean_luma_out, p50_out, p98_out);
	xioctl(cam->vfd, VIDIOC_QBUF, &buf);
	return 0;
}

int v4l2_cam_grab_gray_stats(v4l2_cam_t *cam, uint8_t *out, int out_w, int out_h,
			     int rotate_deg, int wait_fresh,
			     float *mean_luma_out, float *p50_out, float *p98_out)
{
	return grab_common(cam, out, out_w, out_h, 0, rotate_deg, wait_fresh,
			   mean_luma_out, p50_out, p98_out);
}

int v4l2_cam_grab_rgb_stats(v4l2_cam_t *cam, uint8_t *out_rgb, int out_w, int out_h,
			    int rotate_deg, int wait_fresh,
			    float *mean_luma_out, float *p50_out, float *p98_out)
{
	return grab_common(cam, out_rgb, out_w, out_h, 1, rotate_deg, wait_fresh,
			   mean_luma_out, p50_out, p98_out);
}

int v4l2_cam_grab_gray(v4l2_cam_t *cam, uint8_t *out, int out_w, int out_h,
		       int rotate_180, int wait_fresh, float *mean_luma_out)
{
	return grab_common(cam, out, out_w, out_h, 0, rotate_180, wait_fresh,
			   mean_luma_out, NULL, NULL);
}

float v4l2_cam_motion_mad(const uint8_t *a, const uint8_t *b, int n)
{
	if (!a || !b || n <= 0)
		return 0.0f;

	uint64_t sum = 0;
	int i = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
	uint32x4_t acc32 = vdupq_n_u32(0);
	for (; i + 15 < n; i += 16) {
		uint8x16_t va = vld1q_u8(a + i);
		uint8x16_t vb = vld1q_u8(b + i);
		uint8x16_t diff = vabdq_u8(va, vb);
		uint16x8_t p16 = vpaddlq_u8(diff);
		acc32 = vpadalq_u16(acc32, p16);
	}
	sum += (uint64_t)vaddvq_u32(acc32);
#endif
	for (; i < n; i++) {
		int d = (int)a[i] - (int)b[i];
		sum += (uint64_t)(d < 0 ? -d : d);
	}
	return (float)sum / (float)n;
}

int v4l2_cam_center_zoom_u8(const uint8_t *src, int w, int h, float frac, uint8_t *dst)
{
	if (!src || !dst || w < 2 || h < 2)
		return -1;
	int cw = (int)((float)w * frac);
	int ch = (int)((float)h * frac);
	if (cw < 2)
		cw = 2;
	if (ch < 2)
		ch = 2;
	if (cw > w)
		cw = w;
	if (ch > h)
		ch = h;
	int x0 = (w - cw) / 2;
	int y0 = (h - ch) / 2;
	float sx = (float)(cw - 1) / (float)(w - 1);
	float sy = (float)(ch - 1) / (float)(h - 1);

	for (int dy = 0; dy < h; dy++) {
		float fy = (float)y0 + (float)dy * sy;
		int iy0 = (int)fy;
		int iy1 = (iy0 + 1 < h) ? (iy0 + 1) : (h - 1);
		int wy = (int)((fy - (float)iy0) * 256.0f + 0.5f);
		int wyi = 256 - wy;
		const uint8_t *row0 = src + iy0 * w;
		const uint8_t *row1 = src + iy1 * w;
		uint8_t *out = dst + dy * w;
		for (int dx = 0; dx < w; dx++) {
			float fx = (float)x0 + (float)dx * sx;
			int ix0 = (int)fx;
			int ix1 = (ix0 + 1 < w) ? (ix0 + 1) : (w - 1);
			int wx = (int)((fx - (float)ix0) * 256.0f + 0.5f);
			int wxi = 256 - wx;
			int v0 = (int)row0[ix0] * wxi + (int)row0[ix1] * wx;
			int v1 = (int)row1[ix0] * wxi + (int)row1[ix1] * wx;
			out[dx] = (uint8_t)((v0 * wyi + v1 * wy + 32768) >> 16);
		}
	}
	return 0;
}

void v4l2_cam_close(v4l2_cam_t *cam)
{
	if (!cam)
		return;
	if (cam->streaming && cam->vfd >= 0) {
		enum v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
		xioctl(cam->vfd, VIDIOC_STREAMOFF, &type);
	}
	for (int i = 0; i < cam->nbufs; i++) {
		if (cam->bufs[i].start && cam->bufs[i].start != MAP_FAILED)
			munmap(cam->bufs[i].start, cam->bufs[i].length);
	}
	if (cam->sfd >= 0)
		close(cam->sfd);
	if (cam->vfd >= 0)
		close(cam->vfd);
	free(cam);
}
