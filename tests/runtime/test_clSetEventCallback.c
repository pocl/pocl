/* Tests clSetEventCallback()

   Copyright (c) 2013 Ville Korhonen / Tampere University of Technology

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
#include <string.h>
#include <stdio.h>
#include <stdlib.h>
#if _MSC_VER
#include <windows.h>
#define sleep(x) Sleep ((x) * 1000)
#else
#include <unistd.h>
#endif

#if !defined(__MINGW32__) && !defined(__STDC_NO_THREADS__) && (__STDC_VERSION__ >= 201112L)
#include <threads.h>
mtx_t mutex;
static void
init_mutex ()
{
  mtx_init (&mutex, mtx_plain);
}
#define LOCK mtx_lock (&mutex)
#define UNLOCK mtx_unlock (&mutex)
#else
#include <pthread.h>
pthread_mutex_t mutex = PTHREAD_MUTEX_INITIALIZER;
static void
init_mutex ()
{
}
#define LOCK pthread_mutex_lock (&mutex)
#define UNLOCK pthread_mutex_unlock (&mutex)
#endif

#include "poclu.h"

int submit = 0;
int running = 0;
int complete = 0;

void callback_function(cl_event event, 
                       cl_int   event_command_exec_status, 
                       void     *user_data)
{
  printf("%s ", (const char *)user_data);
  LOCK;
  if(event_command_exec_status == CL_SUBMITTED)
    {
      printf("CL_SUBMITTED\n");
      submit = 1;
    }
  if(event_command_exec_status == CL_RUNNING)
    {
      printf("CL_RUNNING\n");
      running = 1;
    }
  if(event_command_exec_status == CL_COMPLETE)
    {
      printf("CL_COMPLETE\n");
      complete = 1;
    }
  UNLOCK;
  fflush(stdout);
  return;
}

typedef struct
{
  cl_int status;   /* the status that the callback got */
  cl_event called; /* user event, completed by the callback */
} callback_result;

static void CL_CALLBACK
store_status (cl_event event, cl_int event_command_status, void *user_data)
{
  callback_result *result = (callback_result *)user_data;
  result->status = event_command_status;
  clSetUserEventStatus (result->called, CL_COMPLETE);
}

/* When a command is terminated by an error, its callbacks must get the error
 * code instead of the status they were registered for. */
static int
test_error_status (cl_context context, cl_command_queue queue)
{
  enum
  {
    BEFORE,
    DEPENDENT,
    AFTER,
    AFTER_RUNNING,
    NUM_CALLBACKS
  };
  callback_result results[NUM_CALLBACKS];
  cl_event called[NUM_CALLBACKS];
  cl_int marker_status = CL_QUEUED;
  cl_event user_event = NULL, marker = NULL;
  cl_int err;
  int i;

  for (i = 0; i < NUM_CALLBACKS; ++i)
    {
      called[i] = clCreateUserEvent (context, &err);
      CHECK_OPENCL_ERROR_IN ("clCreateUserEvent");
      results[i].status = CL_QUEUED;
      results[i].called = called[i];
    }

  user_event = clCreateUserEvent (context, &err);
  CHECK_OPENCL_ERROR_IN ("clCreateUserEvent");
  CHECK_CL_ERROR (
    clEnqueueMarkerWithWaitList (queue, 1, &user_event, &marker));
  CHECK_CL_ERROR (clFlush (queue));

  /* registered before the event fails */
  CHECK_CL_ERROR (clSetEventCallback (user_event, CL_COMPLETE, store_status,
                                      &results[BEFORE]));
  CHECK_CL_ERROR (clSetEventCallback (marker, CL_COMPLETE, store_status,
                                      &results[DEPENDENT]));

  CHECK_CL_ERROR (clSetUserEventStatus (user_event, CL_OUT_OF_RESOURCES));

  /* registered when the event has already failed */
  CHECK_CL_ERROR (clSetEventCallback (user_event, CL_COMPLETE, store_status,
                                      &results[AFTER]));
  CHECK_CL_ERROR (clSetEventCallback (user_event, CL_RUNNING, store_status,
                                      &results[AFTER_RUNNING]));

  /* Waiting for user_event and marker isn't enough, their callbacks can still
   * be running after that. */
  CHECK_CL_ERROR (clWaitForEvents (NUM_CALLBACKS, called));

  CHECK_CL_ERROR (clGetEventInfo (marker, CL_EVENT_COMMAND_EXECUTION_STATUS,
                                  sizeof (marker_status), &marker_status,
                                  NULL));
  TEST_ASSERT (marker_status < 0);

  TEST_ASSERT (results[BEFORE].status == CL_OUT_OF_RESOURCES);
  TEST_ASSERT (results[DEPENDENT].status == marker_status);
  TEST_ASSERT (results[AFTER].status == CL_OUT_OF_RESOURCES);
  TEST_ASSERT (results[AFTER_RUNNING].status == CL_OUT_OF_RESOURCES);

  for (i = 0; i < NUM_CALLBACKS; ++i)
    CHECK_CL_ERROR (clReleaseEvent (called[i]));
  CHECK_CL_ERROR (clReleaseEvent (marker));
  CHECK_CL_ERROR (clReleaseEvent (user_event));

  return EXIT_SUCCESS;
}

/* TODO this test relied on output of printf() from kernel
 * appearing in specific order WRT event state callbacks,
 * which is likely UB. OpenCL states printf()
 * should happen "at clFinish time" but AFAICT
 * does not state, if it should happen before
 * or after the event-completed callback call.
 * -> test disabled for now. */
char kernelASourceCode[] = 
"kernel \n"
"void test_kernel(constant char* input) {\n"
"    if (input[0] == 'X') printf(\"match\");\n"
"}\n";

int main()
{
  size_t global_work_size[1] = { 1 }, local_work_size[1]= { 1 };
  cl_int err;
  cl_program program = NULL;
  cl_kernel kernel = NULL;
  char input[] = "kernel in execution\n";
  char *user_data = "Callback function: event status:";
  cl_mem inputBuffer = NULL;
  /* events */
  cl_event an_event = NULL;
  int i;

  cl_platform_id platform = NULL;
  cl_context context = NULL;
  cl_device_id device = NULL;
  cl_command_queue queue = NULL;

  init_mutex ();

  CHECK_CL_ERROR (
    poclu_get_any_device2 (&context, &device, &queue, &platform));
  TEST_ASSERT( context );
  TEST_ASSERT( device );
  TEST_ASSERT( queue );

  CHECK_CL_ERROR(clGetContextInfo(context, CL_CONTEXT_DEVICES,
                         sizeof(cl_device_id), &device, NULL));

  inputBuffer = clCreateBuffer(context, 
                               CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, 
                               strlen (input)+1, (void *) input, &err);
  CHECK_OPENCL_ERROR_IN("clCreateBuffer");

  size_t kernel_size = strlen (kernelASourceCode);
  char* kernel_buffer = kernelASourceCode;
  
  program = clCreateProgramWithSource (context, 1, 
                                       (const char**)&kernel_buffer, 
                                       &kernel_size, &err);
  CHECK_OPENCL_ERROR_IN("clCreateProgramWithSource");

  CHECK_CL_ERROR(clBuildProgram (program, 1, &device, NULL, NULL, NULL));

  kernel = clCreateKernel (program, "test_kernel", &err);
  CHECK_OPENCL_ERROR_IN("clCreateKernel");
  
  CHECK_CL_ERROR(clSetKernelArg (kernel, 0, sizeof (cl_mem), &inputBuffer));
 
  /* launch kernel*/
  CHECK_CL_ERROR(clEnqueueNDRangeKernel (queue, kernel, 1, NULL, global_work_size,
                                local_work_size, 0, NULL, &an_event));

  CHECK_CL_ERROR(clSetEventCallback(an_event, CL_SUBMITTED, callback_function, user_data));
  CHECK_CL_ERROR(clSetEventCallback(an_event, CL_RUNNING, callback_function, user_data));
  CHECK_CL_ERROR(clSetEventCallback(an_event, CL_COMPLETE, callback_function, user_data));

  CHECK_CL_ERROR(clFinish(queue));

  i = 0;
  LOCK;
  int all_done = submit + running + complete;
  UNLOCK;
  while (all_done != 3)
    {
      sleep(1);
      ++i;
      if (i >= 10)
        {
          puts("Callback functions were not called in 10s -> assume FAIL\n");
          return EXIT_FAILURE;
        }
      LOCK;
      all_done = submit + running + complete;
      UNLOCK;
    }

  CHECK_CL_ERROR (clReleaseEvent (an_event));

  TEST_ASSERT (test_error_status (context, queue) == EXIT_SUCCESS);

  CHECK_CL_ERROR (clReleaseCommandQueue (queue));
  CHECK_CL_ERROR (clReleaseMemObject (inputBuffer));

  CHECK_CL_ERROR (clReleaseKernel (kernel));
  CHECK_CL_ERROR (clReleaseProgram (program));

  CHECK_CL_ERROR (clReleaseContext (context));
  CHECK_CL_ERROR (clUnloadPlatformCompiler (platform));

  printf ("OK\n");
  return EXIT_SUCCESS;
}
