/* Regression test: clEnqueue{Read,Write,Copy}BufferRect with a Y (and Z)
   origin and the default slice pitch (0). The default slice pitch is
   region[1] * row_pitch, which the CUDA driver passed to cuMemcpy3D as
   srcHeight/dstHeight = region[1], so any Y origin > 0 failed the
   Y + Height <= srcHeight/dstHeight check and aborted with
   CUDA_ERROR_INVALID_VALUE.

   Copyright (c) 2026 PoCL developers. MIT license, see COPYING. */

#include "pocl_opencl.h"
#define CL_HPP_ENABLE_EXCEPTIONS
#include <CL/opencl.hpp>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static const size_t BufSize = 2048;
static const size_t RowPitch = 64;

struct Case {
  const char *name;
  size_t src_origin[3], dst_origin[3], region[3];
};

/* Reference copy with the default slice pitch (region[1] * row_pitch). */
static std::vector<unsigned char> expected(const Case &c,
                                           const std::vector<unsigned char> &src) {
  std::vector<unsigned char> dst(BufSize, 0);
  size_t slice = c.region[1] * RowPitch;
  for (size_t z = 0; z < c.region[2]; ++z)
    for (size_t y = 0; y < c.region[1]; ++y)
      std::memcpy(&dst[(c.dst_origin[2] + z) * slice +
                       (c.dst_origin[1] + y) * RowPitch + c.dst_origin[0]],
                  &src[(c.src_origin[2] + z) * slice +
                       (c.src_origin[1] + y) * RowPitch + c.src_origin[0]],
                  c.region[0]);
  return dst;
}

static int report(const char *op, const Case &c,
                  const std::vector<unsigned char> &got,
                  const std::vector<unsigned char> &want) {
  bool ok = got == want;
  std::printf("%-24s %-16s %s\n", op, c.name, ok ? "OK" : "FAIL (wrong data)");
  return ok ? 0 : 1;
}

int main() {
  cl::Device device = cl::Device::getDefault();
  cl::Context context(device);
  cl::CommandQueue queue(context, device);

  const Case cases[] = {
      {"2D, Y origin", {4, 2, 0}, {8, 3, 0}, {32, 8, 1}},
      {"3D, Y+Z origin", {4, 1, 1}, {8, 2, 1}, {32, 6, 2}},
  };

  std::vector<unsigned char> pattern(BufSize), zeros(BufSize, 0);
  for (size_t i = 0; i < BufSize; ++i)
    pattern[i] = (unsigned char)(i * 7 + 1);

  int bad = 0;
  for (const Case &c : cases) {
    std::vector<unsigned char> want = expected(c, pattern), got(BufSize);

    cl::Buffer src(context, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, BufSize,
                   pattern.data());
    cl::Buffer dst(context, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, BufSize,
                   zeros.data());
    queue.enqueueCopyBufferRect(src, dst, {c.src_origin[0], c.src_origin[1], c.src_origin[2]},
                                {c.dst_origin[0], c.dst_origin[1], c.dst_origin[2]},
                                {c.region[0], c.region[1], c.region[2]},
                                RowPitch, 0, RowPitch, 0);
    queue.enqueueReadBuffer(dst, CL_TRUE, 0, BufSize, got.data());
    bad += report("clEnqueueCopyBufferRect", c, got, want);

    std::fill(got.begin(), got.end(), 0);
    queue.enqueueReadBufferRect(src, CL_TRUE,
                                {c.src_origin[0], c.src_origin[1], c.src_origin[2]},
                                {c.dst_origin[0], c.dst_origin[1], c.dst_origin[2]},
                                {c.region[0], c.region[1], c.region[2]},
                                RowPitch, 0, RowPitch, 0, got.data());
    bad += report("clEnqueueReadBufferRect", c, got, want);

    cl::Buffer dst2(context, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, BufSize,
                    zeros.data());
    queue.enqueueWriteBufferRect(dst2, CL_TRUE,
                                 {c.dst_origin[0], c.dst_origin[1], c.dst_origin[2]},
                                 {c.src_origin[0], c.src_origin[1], c.src_origin[2]},
                                 {c.region[0], c.region[1], c.region[2]},
                                 RowPitch, 0, RowPitch, 0, pattern.data());
    queue.enqueueReadBuffer(dst2, CL_TRUE, 0, BufSize, got.data());
    bad += report("clEnqueueWriteBufferRect", c, got, want);
  }

  queue.finish();
  if (bad) {
    std::printf("FAIL: %d rect copy(s) gave wrong data\n", bad);
    return EXIT_FAILURE;
  }
  std::printf("OK\n");
  return EXIT_SUCCESS;
}
