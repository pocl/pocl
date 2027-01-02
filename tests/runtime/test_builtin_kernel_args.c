/* Test the metadata of a builtin kernel with scalar arguments, when the
   program is created by kernel name with clCreateProgramWithBuiltInKernels.

   Needs a device with the pocl.dnn.dense.relu.i8 kernel; run with the almaif
   emulation device, POCL_DEVICES=almaif POCL_ALMAIF0_PARAMETERS=0xE,10.
   Returns 77 (skip) when the device doesn't have the kernel.

   Copyright (c) 2027 PoCL developers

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

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "poclu.h"

#define KERNEL_NAME "pocl.dnn.dense.relu.i8"
#define NUM_ARGS 9
#define FIRST_SCALAR_ARG 4

int
main (void)
{
  cl_int err;
  cl_platform_id platform = NULL;
  cl_context ctx = NULL;
  cl_device_id dev = NULL;
  cl_command_queue queue = NULL;

  CHECK_CL_ERROR (poclu_get_any_device2 (&ctx, &dev, &queue, &platform));

  char builtin_kernels[1024];
  CHECK_CL_ERROR (clGetDeviceInfo (dev, CL_DEVICE_BUILT_IN_KERNELS,
                                   sizeof (builtin_kernels), builtin_kernels,
                                   NULL));
  if (strstr (builtin_kernels, KERNEL_NAME) == NULL)
    {
      printf ("SKIP: the device doesn't have " KERNEL_NAME "\n");
      return 77;
    }

  cl_program program
    = clCreateProgramWithBuiltInKernels (ctx, 1, &dev, KERNEL_NAME, &err);
  CHECK_OPENCL_ERROR_IN ("clCreateProgramWithBuiltInKernels");
  CHECK_CL_ERROR (clBuildProgram (program, 1, &dev, NULL, NULL, NULL));
  cl_kernel kernel = clCreateKernel (program, KERNEL_NAME, &err);
  CHECK_OPENCL_ERROR_IN ("clCreateKernel");

  cl_uint num_args = 0;
  CHECK_CL_ERROR (clGetKernelInfo (kernel, CL_KERNEL_NUM_ARGS,
                                   sizeof (num_args), &num_args, NULL));
  TEST_ASSERT (num_args == NUM_ARGS);

  for (cl_uint i = FIRST_SCALAR_ARG; i < NUM_ARGS; ++i)
    {
      char type_name[32];
      cl_uint value = i;
      cl_ulong too_big = i;

      CHECK_CL_ERROR (clGetKernelArgInfo (kernel, i, CL_KERNEL_ARG_TYPE_NAME,
                                          sizeof (type_name), type_name,
                                          NULL));
      TEST_ASSERT (strcmp (type_name, "unsigned") == 0);

      CHECK_CL_ERROR (clSetKernelArg (kernel, i, sizeof (value), &value));
      err = clSetKernelArg (kernel, i, sizeof (too_big), &too_big);
      TEST_ASSERT (err == CL_INVALID_ARG_SIZE);
    }

  CHECK_CL_ERROR (clReleaseKernel (kernel));
  CHECK_CL_ERROR (clReleaseProgram (program));
  CHECK_CL_ERROR (clReleaseCommandQueue (queue));
  CHECK_CL_ERROR (clReleaseContext (ctx));
  CHECK_CL_ERROR (clUnloadPlatformCompiler (platform));

  printf ("OK\n");
  return EXIT_SUCCESS;
}
