// The D435i V4L2 timestamp stays attached to its JPEG through encoding and SSH.
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <linux/videodev2.h>
#include <poll.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
#include <jpeglib.h>

static void fail(const char *reason) { fprintf(stderr, "D435i: %s\n", reason); exit(1); }

static void ctl(int fd, unsigned long req, void *arg) {
    while (ioctl(fd, req, arg) == -1) {
        if (errno == EINTR) continue;
        perror("D435i ioctl"); exit(1);
    }
}
static long long mono(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t)) fail("clock_gettime failed");
    return (long long)t.tv_sec * 1000000000LL + t.tv_nsec;
}
static void send_frame(const unsigned char *pixels, unsigned stride, struct v4l2_buffer buf) {
    struct jpeg_compress_struct jpg;
    struct jpeg_error_mgr err;
    unsigned char *jpeg = NULL;
    unsigned long len = 0;
    jpg.err = jpeg_std_error(&err);
    jpeg_create_compress(&jpg);
    jpeg_mem_dest(&jpg, &jpeg, &len);
    jpg.image_width = 640; jpg.image_height = 480;
    jpg.input_components = 3; jpg.in_color_space = JCS_YCbCr;
    jpeg_set_defaults(&jpg);
    jpeg_set_quality(&jpg, 90, TRUE);
    jpeg_start_compress(&jpg, TRUE);
    unsigned char row[640 * 3];
    while (jpg.next_scanline < jpg.image_height) {
        const unsigned char *p = pixels + stride * jpg.next_scanline;
        for (unsigned i = 0; i < 640; i += 2, p += 4) {
            unsigned char *dst = row + 3*i;
            dst[0]=p[0]; dst[1]=p[1]; dst[2]=p[3];
            dst[3]=p[2]; dst[4]=p[1]; dst[5]=p[3];
        }
        JSAMPROW rows[1] = {row};
        jpeg_write_scanlines(&jpg, rows, 1);
    }
    jpeg_finish_compress(&jpg);
    long long stamp = (long long)buf.timestamp.tv_sec * 1000000000LL + buf.timestamp.tv_usec * 1000LL;
    if (stamp <= 0 || (buf.flags & V4L2_BUF_FLAG_TIMESTAMP_MASK) != V4L2_BUF_FLAG_TIMESTAMP_MONOTONIC)
        fail("driver did not supply a monotonic capture timestamp");
    printf("F %lld %u %u %lu\n", stamp, buf.sequence, buf.flags & V4L2_BUF_FLAG_TSTAMP_SRC_MASK, len);
    if (fwrite(jpeg, 1, len, stdout) != len || fflush(stdout)) fail("frame write failed");
    jpeg_destroy_compress(&jpg);
    free(jpeg);
}
int main(int argc, char **argv) {
    if (argc != 2) fail("expected a camera device");
    int fd = open(argv[1], O_RDWR | O_NONBLOCK);
    if (fd < 0) { perror(argv[1]); return 1; }
    struct v4l2_format fmt = {.type = V4L2_BUF_TYPE_VIDEO_CAPTURE};
    fmt.fmt.pix.width=640; fmt.fmt.pix.height=480;
    fmt.fmt.pix.pixelformat=V4L2_PIX_FMT_YUYV;
    fmt.fmt.pix.field=V4L2_FIELD_ANY;
    ctl(fd, VIDIOC_S_FMT, &fmt);
    if (fmt.fmt.pix.width!=640 || fmt.fmt.pix.height!=480 || fmt.fmt.pix.pixelformat!=V4L2_PIX_FMT_YUYV ||
        fmt.fmt.pix.bytesperline < 1280) fail("expected 640x480 YUYV");
    struct v4l2_streamparm parm = {.type=fmt.type};
    parm.parm.capture.timeperframe=(struct v4l2_fract){1,30};
    ctl(fd, VIDIOC_S_PARM, &parm);
    struct v4l2_requestbuffers req = {.count=4,.type=fmt.type,.memory=V4L2_MEMORY_MMAP};
    ctl(fd, VIDIOC_REQBUFS, &req);
    if (!req.count || req.count>4) fail("buffer allocation failed");
    void *mem[4]; size_t sizes[4];
    for (unsigned i=0;i<req.count;i++) {
        struct v4l2_buffer b = {.type=fmt.type,.memory=req.memory,.index=i};
        ctl(fd, VIDIOC_QUERYBUF, &b);
        mem[i]=mmap(NULL,b.length,PROT_READ|PROT_WRITE,MAP_SHARED,fd,b.m.offset);
        if (mem[i]==MAP_FAILED) fail("mmap failed");
        sizes[i]=b.length;
        ctl(fd, VIDIOC_QBUF, &b);
    }
    ctl(fd, VIDIOC_STREAMON, &fmt.type);
    puts("READY"); fflush(stdout);
    for (;;) {
        struct pollfd fds[2]={{STDIN_FILENO,POLLIN,0},{fd,POLLIN,0}};
        if (poll(fds,2,-1)<0) { if(errno==EINTR) continue; fail("poll failed"); }
        if (fds[0].revents & (POLLIN|POLLHUP)) {
            unsigned char ping;
            if (read(STDIN_FILENO,&ping,1)!=1) break;
            printf("P %lld\n", mono()); fflush(stdout);
        }
        if (fds[1].revents & (POLLERR|POLLHUP|POLLNVAL)) fail("video device disconnected");
        if (fds[1].revents & POLLIN) {
            struct v4l2_buffer b={.type=fmt.type,.memory=req.memory};
            ctl(fd, VIDIOC_DQBUF, &b);
            if (!(b.flags & V4L2_BUF_FLAG_ERROR) && b.index<req.count &&
                b.bytesused<=sizes[b.index] && b.bytesused>=(size_t)fmt.fmt.pix.bytesperline*479+1280)
                send_frame(mem[b.index],fmt.fmt.pix.bytesperline,b);
            ctl(fd, VIDIOC_QBUF, &b);
        }
    }
    ctl(fd, VIDIOC_STREAMOFF, &fmt.type);
    close(fd);
    return 0;
}
