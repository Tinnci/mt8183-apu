#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <linux/videodev2.h>
#include <poll.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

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
} v4l2_cam_t;

static int xioctl(int fd, unsigned long req, void *arg)
{
	int r;
	do {
		r = ioctl(fd, req, arg);
	} while (r < 0 && errno == EINTR);
	return r < 0 ? -errno : 0;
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

	cam->vfd = open(vdev, O_RDWR | O_CLOEXEC);
	if (cam->vfd < 0)
		goto fail;

	cam->sfd = open(sdev, O_RDWR | O_CLOEXEC);
	if (cam->sfd < 0)
		goto fail;

	struct v4l2_format fmt;
	memset(&fmt, 0, sizeof(fmt));
	fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
	fmt.fmt.pix_mp.width = 1600;
	fmt.fmt.pix_mp.height = 1200;
	fmt.fmt.pix_mp.pixelformat = V4L2_PIX_FMT_MTISP_SBGGR8;
	fmt.fmt.pix_mp.field = V4L2_FIELD_NONE;
	fmt.fmt.pix_mp.num_planes = 1;
	if (xioctl(cam->vfd, VIDIOC_S_FMT, &fmt) < 0) {
		fmt.fmt.pix_mp.pixelformat = V4L2_PIX_FMT_SRGGB8;
		if (xioctl(cam->vfd, VIDIOC_S_FMT, &fmt) < 0)
			goto fail;
	}
	cam->width = fmt.fmt.pix_mp.width;
	cam->height = fmt.fmt.pix_mp.height;
	cam->stride = fmt.fmt.pix_mp.plane_fmt[0].bytesperline;
	if (cam->stride < cam->width)
		cam->stride = cam->width;

	/* Throttle sensor FPS (~5.5 FPS) via VBLANK for low ambient power draw */
	set_subdev_ctrl(cam->sfd, 0x009e0901U, 6000);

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
	if (exposure < 4) exposure = 4;
	if (exposure > 1386) exposure = 1386;
	if (gain < 16) gain = 16;
	if (gain > 248) gain = 248;
	int r1 = set_subdev_ctrl(cam->sfd, 0x00980911U, exposure);
	int r2 = set_subdev_ctrl(cam->sfd, 0x009e0903U, gain);
	return r1 < 0 ? r1 : r2;
}

static void downsample_bayer_to_gray(const uint8_t *src, uint32_t sw, uint32_t sh,
				     uint32_t stride, uint8_t *dst, int dw, int dh,
				     int rotate_180, float *mean_luma_out)
{
	uint64_t total_sum = 0;
	for (int oy = 0; oy < dh; oy++) {
		uint32_t sy0 = (uint32_t)((oy * (uint64_t)sh) / (uint32_t)dh);
		uint32_t sy1 = (uint32_t)(((oy + 1) * (uint64_t)sh) / (uint32_t)dh);
		if (sy1 <= sy0) sy1 = sy0 + 1;
		int dy = rotate_180 ? (dh - 1 - oy) : oy;

		for (int ox = 0; ox < dw; ox++) {
			uint32_t sx0 = (uint32_t)((ox * (uint64_t)sw) / (uint32_t)dw);
			uint32_t sx1 = (uint32_t)(((ox + 1) * (uint64_t)sw) / (uint32_t)dw);
			if (sx1 <= sx0) sx1 = sx0 + 1;

			uint32_t acc = 0;
			uint32_t cnt = 0;
			for (uint32_t y = sy0; y < sy1; y += 2) {
				const uint8_t *row = src + (size_t)y * stride;
				for (uint32_t x = sx0; x < sx1; x += 2) {
					acc += row[x];
					cnt++;
				}
			}
			uint8_t val = cnt ? (uint8_t)((acc + (cnt >> 1)) / cnt) : 0;
			int dx = rotate_180 ? (dw - 1 - ox) : ox;
			dst[dy * dw + dx] = val;
			total_sum += val;
		}
	}
	if (mean_luma_out)
		*mean_luma_out = (float)total_sum / (float)(dw * dh);
}

int v4l2_cam_grab_gray(v4l2_cam_t *cam, uint8_t *out, int out_w, int out_h,
		       int rotate_180, int wait_fresh, float *mean_luma_out)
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

		if (!wait_fresh && (poll(&pfd, 1, 0) <= 0 || !(pfd.revents & POLLIN))) {
			downsample_bayer_to_gray((const uint8_t *)cam->bufs[buf.index].start,
						 cam->width, cam->height, cam->stride,
						 out, out_w, out_h, rotate_180, mean_luma_out);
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

	downsample_bayer_to_gray((const uint8_t *)cam->bufs[buf.index].start,
				 cam->width, cam->height, cam->stride,
				 out, out_w, out_h, rotate_180, mean_luma_out);
	xioctl(cam->vfd, VIDIOC_QBUF, &buf);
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
