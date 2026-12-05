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

#if !defined(__MINGW32__) && !defined(__STDC_NO_THREADS__)                    \
  && (__STDC_VERSION__ >= 201112L)
#include <threads.h>
typedef thrd_t thread_t;
typedef mtx_t mutex_t;
#define THREAD_RET int
#define THREAD_CREATE(t, f, a) thrd_create (t, f, a)
#define THREAD_JOIN(t) thrd_join (t, NULL)
#define MUTEX_INIT(m) mtx_init (m, mtx_plain)
#define MUTEX_LOCK(m) mtx_lock (m)
#define MUTEX_UNLOCK(m) mtx_unlock (m)
#else
#include <pthread.h>
typedef pthread_t thread_t;
typedef pthread_mutex_t mutex_t;
#define THREAD_RET void *
#define THREAD_CREATE(t, f, a) pthread_create (t, NULL, f, a)
#define THREAD_JOIN(t) pthread_join (t, NULL)
#define MUTEX_INIT(m) pthread_mutex_init (m, NULL)
#define MUTEX_LOCK(m) pthread_mutex_lock (m)
#define MUTEX_UNLOCK(m) pthread_mutex_unlock (m)
#endif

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

/* Prime: the local size picked for ELEMENTS work-items does not divide it. */
#define UPDATED_ELEMENTS 61

static int
test_update (struct fixture *f)
{
  cl_command_buffer_khr command_buffer = create_mutable_command_buffer (f);
  TEST_ASSERT (command_buffer != NULL);
  cl_command_properties_khr props[]
    = { CL_MUTABLE_DISPATCH_UPDATABLE_FIELDS_KHR,
        CL_MUTABLE_DISPATCH_GLOBAL_SIZE_KHR, 0 };
  cl_mutable_command_khr command;
  CHECK_CL_ERROR (record (f, command_buffer, props, ELEMENTS, NULL, &command));
  CHECK_CL_ERROR (f->ext.clFinalizeCommandBufferKHR (command_buffer));

  /* The global offset is not updatable: the whole call fails, and the valid
     global size update is not applied either. */
  const size_t updated_global = UPDATED_ELEMENTS;
  const size_t offset = 1;
  cl_mutable_dispatch_config_khr size_config = { 0 };
  size_config.command = command;
  size_config.global_work_size = &updated_global;
  cl_mutable_dispatch_config_khr offset_config = { 0 };
  offset_config.command = command;
  offset_config.global_work_offset = &offset;
  cl_command_buffer_update_type_khr types[]
    = { CL_STRUCTURE_TYPE_MUTABLE_DISPATCH_CONFIG_KHR,
        CL_STRUCTURE_TYPE_MUTABLE_DISPATCH_CONFIG_KHR };
  const void *configs[] = { &size_config, &offset_config };
  TEST_ASSERT (
    f->ext.clUpdateMutableCommandsKHR (command_buffer, 2, types, configs)
    == CL_INVALID_OPERATION);

  size_t ret_global = 0;
  CHECK_CL_ERROR (f->ext.clGetMutableCommandInfoKHR (
    command, CL_MUTABLE_DISPATCH_GLOBAL_WORK_SIZE_KHR, sizeof (ret_global),
    &ret_global, NULL));
  TEST_ASSERT (ret_global == ELEMENTS);

  /* The local size was picked by the implementation, so it is picked again
     for the new global size. */
  CHECK_CL_ERROR (
    f->ext.clUpdateMutableCommandsKHR (command_buffer, 1, types, configs));
  CHECK_CL_ERROR (f->ext.clGetMutableCommandInfoKHR (
    command, CL_MUTABLE_DISPATCH_GLOBAL_WORK_SIZE_KHR, sizeof (ret_global),
    &ret_global, NULL));
  TEST_ASSERT (ret_global == UPDATED_ELEMENTS);
  if (run_and_check (f, command_buffer, UPDATED_ELEMENTS))
    return EXIT_FAILURE;

  CHECK_CL_ERROR (f->ext.clReleaseCommandBufferKHR (command_buffer));
  return EXIT_SUCCESS;
}

static int
test_update_errors (struct fixture *f)
{
  cl_command_buffer_khr command_buffer = create_mutable_command_buffer (f);
  TEST_ASSERT (command_buffer != NULL);
  cl_command_buffer_khr other_buffer = create_mutable_command_buffer (f);
  TEST_ASSERT (other_buffer != NULL);
  cl_mutable_command_khr command, other_command;
  CHECK_CL_ERROR (record (f, command_buffer, NULL, ELEMENTS, NULL, &command));
  CHECK_CL_ERROR (
    record (f, other_buffer, NULL, ELEMENTS, NULL, &other_command));
  CHECK_CL_ERROR (f->ext.clFinalizeCommandBufferKHR (command_buffer));
  CHECK_CL_ERROR (f->ext.clFinalizeCommandBufferKHR (other_buffer));

  cl_mutable_dispatch_config_khr config = { 0 };
  config.command = command;
  cl_command_buffer_update_type_khr type
    = CL_STRUCTURE_TYPE_MUTABLE_DISPATCH_CONFIG_KHR;
  const void *configs[] = { &config };

  /* The arrays must be NULL exactly when their count is zero. */
  TEST_ASSERT (
    f->ext.clUpdateMutableCommandsKHR (command_buffer, 1, NULL, configs)
    == CL_INVALID_VALUE);
  TEST_ASSERT (
    f->ext.clUpdateMutableCommandsKHR (command_buffer, 1, &type, NULL)
    == CL_INVALID_VALUE);
  TEST_ASSERT (
    f->ext.clUpdateMutableCommandsKHR (command_buffer, 0, &type, NULL)
    == CL_INVALID_VALUE);
  TEST_ASSERT (
    f->ext.clUpdateMutableCommandsKHR (command_buffer, 0, NULL, configs)
    == CL_INVALID_VALUE);

  cl_command_buffer_update_type_khr bad_type
    = ~(cl_command_buffer_update_type_khr)0;
  TEST_ASSERT (
    f->ext.clUpdateMutableCommandsKHR (command_buffer, 1, &bad_type, configs)
    == CL_INVALID_VALUE);

  /* The command must be one of this command buffer. */
  config.command = NULL;
  TEST_ASSERT (
    f->ext.clUpdateMutableCommandsKHR (command_buffer, 1, &type, configs)
    == CL_INVALID_MUTABLE_COMMAND_KHR);
  config.command = other_command;
  TEST_ASSERT (
    f->ext.clUpdateMutableCommandsKHR (command_buffer, 1, &type, configs)
    == CL_INVALID_MUTABLE_COMMAND_KHR);
  config.command = command;

  /* The number of dimensions cannot change. */
  config.work_dim = 2;
  TEST_ASSERT (
    f->ext.clUpdateMutableCommandsKHR (command_buffer, 1, &type, configs)
    == CL_INVALID_OPERATION);
  config.work_dim = 0;

  /* Lists must be NULL exactly when their count is zero. */
  cl_mutable_dispatch_arg_khr arg = { 0 };
  cl_mutable_dispatch_exec_info_khr exec_info = { 0 };
  config.arg_list = &arg;
  TEST_ASSERT (
    f->ext.clUpdateMutableCommandsKHR (command_buffer, 1, &type, configs)
    == CL_INVALID_VALUE);
  config.arg_list = NULL;
  config.arg_svm_list = &arg;
  TEST_ASSERT (
    f->ext.clUpdateMutableCommandsKHR (command_buffer, 1, &type, configs)
    == CL_INVALID_VALUE);
  config.arg_svm_list = NULL;
  config.exec_info_list = &exec_info;
  TEST_ASSERT (
    f->ext.clUpdateMutableCommandsKHR (command_buffer, 1, &type, configs)
    == CL_INVALID_VALUE);
  config.exec_info_list = NULL;

  /* None of the failed calls changed the command. */
  CHECK_CL_ERROR (
    f->ext.clUpdateMutableCommandsKHR (command_buffer, 1, &type, configs));
  if (run_and_check (f, command_buffer, ELEMENTS))
    return EXIT_FAILURE;

  CHECK_CL_ERROR (f->ext.clReleaseCommandBufferKHR (other_buffer));
  CHECK_CL_ERROR (f->ext.clReleaseCommandBufferKHR (command_buffer));
  return EXIT_SUCCESS;
}

#define CONCURRENT_ELEMENTS 256
#define CONCURRENT_RUNS 200

struct updater
{
  struct cmdbuf_ext *ext;
  cl_command_buffer_khr command_buffer;
  cl_mutable_command_khr command;
  mutex_t lock;
  int stop;
  cl_int error;
};

static int
should_stop (struct updater *u)
{
  MUTEX_LOCK (&u->lock);
  int stop = u->stop;
  MUTEX_UNLOCK (&u->lock);
  return stop;
}

/* Alternates between 64 work-items in groups of 8 and 32 in one group. */
/* Alternates between 64 work-items in groups of 8 and 32 in one group. */
/* Alternates between 64 work-items in groups of 8 and 32 in one group. */
static THREAD_RET
update_loop (void *arg)
{
  struct updater *u = arg;
  const size_t globals[2] = { 64, 32 };
  const size_t locals[2] = { 8, 32 };
  cl_command_buffer_update_type_khr type
    = CL_STRUCTURE_TYPE_MUTABLE_DISPATCH_CONFIG_KHR;
  for (int i = 0; !should_stop (u) && u->error == CL_SUCCESS; ++i)
    {
      cl_mutable_dispatch_config_khr config = { 0 };
      config.command = u->command;
      config.global_work_size = &globals[i % 2];
      config.local_work_size = &locals[i % 2];
      const void *configs[] = { &config };
      u->error = u->ext->clUpdateMutableCommandsKHR (u->command_buffer, 1,
                                                     &type, configs);
    }
  return 0;
}

/* Updates racing with enqueues: each run uses one of the two configurations,
   never the local size of one with the work-group count of the other. */
static int
test_concurrent_updates (struct fixture *f)
{
  struct cmdbuf_ext *ext = &f->ext;
  cl_context context = f->context;
  cl_command_queue queue = f->queue;
  cl_kernel kernel = f->kernel;
  cl_int error;
  cl_mem buffer
    = clCreateBuffer (context, CL_MEM_READ_WRITE,
                      CONCURRENT_ELEMENTS * sizeof (cl_int), NULL, &error);
  CHECK_CL_ERROR (error);
  CHECK_CL_ERROR (clSetKernelArg (kernel, 0, sizeof (buffer), &buffer));

  cl_command_buffer_properties_khr cmdbuf_props[]
    = { CL_COMMAND_BUFFER_FLAGS_KHR, CL_COMMAND_BUFFER_MUTABLE_KHR, 0 };
  cl_command_buffer_khr command_buffer
    = ext->clCreateCommandBufferKHR (1, &queue, cmdbuf_props, &error);
  CHECK_CL_ERROR (error);
  const size_t global = 64, local = 8;
  struct updater u = { 0 };
  u.ext = ext;
  u.command_buffer = command_buffer;
  MUTEX_INIT (&u.lock);
  CHECK_CL_ERROR (ext->clCommandNDRangeKernelKHR (
    command_buffer, NULL, NULL, kernel, 1, NULL, &global, &local, 0, NULL,
    NULL, &u.command));
  CHECK_CL_ERROR (ext->clFinalizeCommandBufferKHR (command_buffer));

  thread_t thread;
  TEST_ASSERT (THREAD_CREATE (&thread, update_loop, &u) == 0);
  cl_int result[CONCURRENT_ELEMENTS];
  for (int run = 0; run < CONCURRENT_RUNS; ++run)
    {
      cl_int minus_one = -1;
      CHECK_CL_ERROR (clEnqueueFillBuffer (queue, buffer, &minus_one,
                                           sizeof (minus_one), 0,
                                           sizeof (result), 0, NULL, NULL));
      CHECK_CL_ERROR (ext->clEnqueueCommandBufferKHR (
        1, &queue, command_buffer, 0, NULL, NULL));
      CHECK_CL_ERROR (clEnqueueReadBuffer (
        queue, buffer, CL_TRUE, 0, sizeof (result), result, 0, NULL, NULL));
      size_t items = 0;
      while (items < CONCURRENT_ELEMENTS && result[items] == (cl_int)items)
        ++items;
      TEST_ASSERT (items == 64 || items == 32);
      for (size_t i = items; i < CONCURRENT_ELEMENTS; ++i)
        TEST_ASSERT (result[i] == -1);
    }
  MUTEX_LOCK (&u.lock);
  u.stop = 1;
  MUTEX_UNLOCK (&u.lock);
  THREAD_JOIN (thread);
  CHECK_CL_ERROR (u.error);

  CHECK_CL_ERROR (ext->clReleaseCommandBufferKHR (command_buffer));
  CHECK_CL_ERROR (clReleaseMemObject (buffer));
  CHECK_CL_ERROR (clSetKernelArg (kernel, 0, sizeof (f->buffer), &f->buffer));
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

  if (test_update (&f) || test_update_errors (&f))
    return EXIT_FAILURE;

  size_t max_wg_size = 0;
  CHECK_CL_ERROR (clGetDeviceInfo (f.device, CL_DEVICE_MAX_WORK_GROUP_SIZE,
                                   sizeof (max_wg_size), &max_wg_size, NULL));
  if ((f.caps & CL_MUTABLE_DISPATCH_LOCAL_SIZE_KHR) && max_wg_size >= 32
      && test_concurrent_updates (&f))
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
