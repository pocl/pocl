/* Updating and querying mutable ND-range commands
   (cl_khr_command_buffer_mutable_dispatch).

   Copyright (c) 2026 PoCL developers

   Permission is hereby granted, free of charge, to any person obtaining a copy
   of this software and associated documentation files (the "Software"), to
   deal in the Software without restriction, including without limitation the
   rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
   sell copies of the Software, and to permit persons to whom the Software is
   furnished to do so, subject to the following conditions:

   The above copyright notice and this permission notice shall be included in
   all copies or substantial portions of the Software.

   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
   FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
   IN THE SOFTWARE.
*/

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "command_buffer_common.h"
#include "poclu.h"

#define STR(x) #x

#define ELEMENTS 64

struct fixture
{
  struct cmdbuf_ext ext;
  cl_platform_id platform;
  cl_device_id device;
  cl_mutable_dispatch_fields_khr caps;
  cl_context context;
  cl_command_queue queue;
  cl_kernel kernel;
  cl_mem buffer;
};

static cl_command_buffer_khr
create_mutable_command_buffer (struct fixture *f)
{
  cl_command_buffer_properties_khr props[]
    = { CL_COMMAND_BUFFER_FLAGS_KHR, CL_COMMAND_BUFFER_MUTABLE_KHR, 0 };
  cl_int error;
  cl_command_buffer_khr command_buffer
    = f->ext.clCreateCommandBufferKHR (1, &f->queue, props, &error);
  return error == CL_SUCCESS ? command_buffer : NULL;
}

static cl_int
record (struct fixture *f,
        cl_command_buffer_khr command_buffer,
        const cl_command_properties_khr *props,
        size_t global,
        const size_t *local,
        cl_mutable_command_khr *command)
{
  return f->ext.clCommandNDRangeKernelKHR (command_buffer, NULL, props,
                                           f->kernel, 1, NULL, &global, local,
                                           0, NULL, NULL, command);
}

static int
run_and_check (struct fixture *f,
               cl_command_buffer_khr command_buffer,
               size_t expected_items)
{
  cl_int minus_one = -1;
  CHECK_CL_ERROR (
    clEnqueueFillBuffer (f->queue, f->buffer, &minus_one, sizeof (minus_one),
                         0, ELEMENTS * sizeof (cl_int), 0, NULL, NULL));
  CHECK_CL_ERROR (f->ext.clEnqueueCommandBufferKHR (
    1, &f->queue, command_buffer, 0, NULL, NULL));
  cl_int result[ELEMENTS];
  CHECK_CL_ERROR (clEnqueueReadBuffer (
    f->queue, f->buffer, CL_TRUE, 0, sizeof (result), result, 0, NULL, NULL));
  for (size_t i = 0; i < ELEMENTS; ++i)
    TEST_ASSERT (result[i] == (i < expected_items ? (cl_int)i : -1));
  return EXIT_SUCCESS;
}

/* The command's own properties are returned, or none if it had none. */
static int
test_properties_query (struct fixture *f)
{
  cl_command_buffer_khr command_buffer = create_mutable_command_buffer (f);
  TEST_ASSERT (command_buffer != NULL);
  cl_command_properties_khr props[]
    = { CL_MUTABLE_DISPATCH_UPDATABLE_FIELDS_KHR,
        CL_MUTABLE_DISPATCH_GLOBAL_SIZE_KHR, 0 };
  cl_mutable_command_khr with_props, without_props;
  CHECK_CL_ERROR (
    record (f, command_buffer, props, ELEMENTS, NULL, &with_props));
  CHECK_CL_ERROR (
    record (f, command_buffer, NULL, ELEMENTS, NULL, &without_props));

  cl_command_properties_khr ret_props[8];
  size_t ret_size = 0;
  CHECK_CL_ERROR (f->ext.clGetMutableCommandInfoKHR (
    with_props, CL_MUTABLE_COMMAND_PROPERTIES_ARRAY_KHR, sizeof (ret_props),
    ret_props, &ret_size));
  TEST_ASSERT (ret_size == sizeof (props));
  TEST_ASSERT (memcmp (ret_props, props, sizeof (props)) == 0);
  CHECK_CL_ERROR (f->ext.clGetMutableCommandInfoKHR (
    without_props, CL_MUTABLE_COMMAND_PROPERTIES_ARRAY_KHR, 0, NULL,
    &ret_size));
  TEST_ASSERT (ret_size == 0);

  CHECK_CL_ERROR (f->ext.clReleaseCommandBufferKHR (command_buffer));
  return EXIT_SUCCESS;
}

static int
test_recording_errors (struct fixture *f)
{
  cl_command_buffer_khr command_buffer = create_mutable_command_buffer (f);
  TEST_ASSERT (command_buffer != NULL);
  cl_mutable_command_khr command;

  /* Updatable fields the device does not support. */
  const cl_mutable_dispatch_fields_khr all_fields
    = CL_MUTABLE_DISPATCH_GLOBAL_OFFSET_KHR
      | CL_MUTABLE_DISPATCH_GLOBAL_SIZE_KHR
      | CL_MUTABLE_DISPATCH_LOCAL_SIZE_KHR | CL_MUTABLE_DISPATCH_ARGUMENTS_KHR
      | CL_MUTABLE_DISPATCH_EXEC_INFO_KHR;
  cl_mutable_dispatch_fields_khr unsupported = all_fields & ~f->caps;
  if (unsupported != 0)
    {
      cl_command_properties_khr props[]
        = { CL_MUTABLE_DISPATCH_UPDATABLE_FIELDS_KHR, unsupported, 0 };
      TEST_ASSERT (record (f, command_buffer, props, ELEMENTS, NULL, &command)
                   == CL_INVALID_OPERATION);
    }

  /* A repeated property. */
  cl_command_properties_khr repeated[]
    = { CL_MUTABLE_DISPATCH_UPDATABLE_FIELDS_KHR,
        CL_MUTABLE_DISPATCH_GLOBAL_SIZE_KHR,
        CL_MUTABLE_DISPATCH_UPDATABLE_FIELDS_KHR,
        CL_MUTABLE_DISPATCH_GLOBAL_SIZE_KHR, 0 };
  TEST_ASSERT (record (f, command_buffer, repeated, ELEMENTS, NULL, &command)
               == CL_INVALID_VALUE);

  /* No additional work-groups can only be asserted with a local size. */
  cl_command_properties_khr asserts[]
    = { CL_MUTABLE_DISPATCH_ASSERTS_KHR,
        CL_MUTABLE_DISPATCH_ASSERT_NO_ADDITIONAL_WORK_GROUPS_KHR, 0 };
  TEST_ASSERT (record (f, command_buffer, asserts, ELEMENTS, NULL, &command)
               == CL_INVALID_VALUE);

  /* An invalid property value is rejected without touching the caller's
     uninitialized handle. */
  cl_command_properties_khr unknown_field[]
    = { CL_MUTABLE_DISPATCH_UPDATABLE_FIELDS_KHR, (cl_ulong)1 << 40, 0 };
  command = (cl_mutable_command_khr)(uintptr_t)1;
  TEST_ASSERT (
    record (f, command_buffer, unknown_field, ELEMENTS, NULL, &command)
    == CL_INVALID_VALUE);

  CHECK_CL_ERROR (f->ext.clReleaseCommandBufferKHR (command_buffer));
  return EXIT_SUCCESS;
}

/* Remapping re-records the command with its own properties. */
static int
test_remap (struct fixture *f)
{
  cl_platform_command_buffer_capabilities_khr platform_caps = 0;
  clGetPlatformInfo (f->platform, CL_PLATFORM_COMMAND_BUFFER_CAPABILITIES_KHR,
                     sizeof (platform_caps), &platform_caps, NULL);
  if (f->ext.clRemapCommandBufferKHR == NULL
      || !(platform_caps & CL_COMMAND_BUFFER_PLATFORM_REMAP_QUEUES_KHR))
    return EXIT_SUCCESS;

  cl_command_buffer_khr command_buffer = create_mutable_command_buffer (f);
  TEST_ASSERT (command_buffer != NULL);
  cl_mutable_command_khr command;
  CHECK_CL_ERROR (record (f, command_buffer, NULL, ELEMENTS, NULL, &command));
  CHECK_CL_ERROR (f->ext.clFinalizeCommandBufferKHR (command_buffer));

  cl_int error;
  cl_command_buffer_khr remapped = f->ext.clRemapCommandBufferKHR (
    command_buffer, CL_TRUE, 1, &f->queue, 0, NULL, NULL, &error);
  CHECK_CL_ERROR (error);
  if (run_and_check (f, remapped, ELEMENTS))
    return EXIT_FAILURE;

  CHECK_CL_ERROR (f->ext.clReleaseCommandBufferKHR (remapped));
  CHECK_CL_ERROR (f->ext.clReleaseCommandBufferKHR (command_buffer));
  return EXIT_SUCCESS;
}

int
main (int _argc, char **_argv)
{
#if defined(cl_khr_command_buffer_mutable_dispatch)                           \
  && cl_khr_command_buffer_mutable_dispatch == 1
  struct fixture f = { 0 };

  CHECK_CL_ERROR (clGetPlatformIDs (1, &f.platform, NULL));
  CHECK_CL_ERROR (
    clGetDeviceIDs (f.platform, CL_DEVICE_TYPE_ALL, 1, &f.device, NULL));

  int skip = cmdbuf_load_ext (f.platform, &f.ext);
  if (skip != 0)
    return skip;

  clGetDeviceInfo (f.device, CL_DEVICE_MUTABLE_DISPATCH_CAPABILITIES_KHR,
                   sizeof (f.caps), &f.caps, NULL);
  if (f.ext.clUpdateMutableCommandsKHR == NULL
      || !(f.caps & CL_MUTABLE_DISPATCH_GLOBAL_SIZE_KHR)
      || !(f.caps & CL_MUTABLE_DISPATCH_GLOBAL_OFFSET_KHR))
    {
      printf ("Mutable global size and offset not supported, skipping\n");
      return 77;
    }

  cl_int error;
  f.context = clCreateContext (NULL, 1, &f.device, NULL, NULL, &error);
  CHECK_CL_ERROR (error);
  f.queue = clCreateCommandQueue (f.context, f.device, 0, &error);
  CHECK_CL_ERROR (error);

  const char *code = STR (kernel void write_id (global int *out) {
    out[get_global_id (0)] = (int)get_global_id (0);
  });
  const size_t length = strlen (code);
  cl_program program
    = clCreateProgramWithSource (f.context, 1, &code, &length, &error);
  CHECK_CL_ERROR (error);
  CHECK_CL_ERROR (clBuildProgram (program, 1, &f.device, NULL, NULL, NULL));
  f.kernel = clCreateKernel (program, "write_id", &error);
  CHECK_CL_ERROR (error);

  f.buffer = clCreateBuffer (f.context, CL_MEM_READ_WRITE,
                             ELEMENTS * sizeof (cl_int), NULL, &error);
  CHECK_CL_ERROR (error);
  CHECK_CL_ERROR (clSetKernelArg (f.kernel, 0, sizeof (f.buffer), &f.buffer));

  if (test_properties_query (&f) || test_recording_errors (&f)
      || test_remap (&f))
    return EXIT_FAILURE;

  CHECK_CL_ERROR (clReleaseCommandQueue (f.queue));
  CHECK_CL_ERROR (clReleaseMemObject (f.buffer));
  CHECK_CL_ERROR (clReleaseKernel (f.kernel));
  CHECK_CL_ERROR (clReleaseProgram (program));
  CHECK_CL_ERROR (clReleaseContext (f.context));

  CHECK_CL_ERROR (clUnloadPlatformCompiler (f.platform));

  printf ("OK\n");
  return EXIT_SUCCESS;
#else
  return 77;
#endif
}
