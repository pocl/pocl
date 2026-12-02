/* OpenCL runtime library: clCreateCommandBufferKHR()

   Copyright (c) 2022-2024 Jan Solanti / Tampere University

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

#include "pocl_cl.h"
#include "pocl_debug.h"
#include "pocl_util.h"
#include "pocl_shared.h"

#include <CL/cl_ext.h>

/* Whether dev reports device-side synchronization with the devices of all
 * queues. */
static int
can_sync_device_side (cl_device_id dev,
                      cl_uint num_queues,
                      const cl_command_queue *queues)
{
  cl_uint num_sync = 0;
  if (POname (clGetDeviceInfo) (dev,
                                CL_DEVICE_COMMAND_BUFFER_NUM_SYNC_DEVICES_KHR,
                                sizeof (num_sync), &num_sync, NULL)
        != CL_SUCCESS
      || num_sync == 0)
    return 0;
  cl_device_id *sync = alloca (num_sync * sizeof (cl_device_id));
  if (POname (clGetDeviceInfo) (dev, CL_DEVICE_COMMAND_BUFFER_SYNC_DEVICES_KHR,
                                num_sync * sizeof (cl_device_id), sync, NULL)
      != CL_SUCCESS)
    return 0;

  for (cl_uint i = 0; i < num_queues; ++i)
    {
      cl_device_id root = pocl_real_dev (queues[i]->device);
      int listed = 0;
      for (cl_uint j = 0; j < num_sync; ++j)
        listed |= (sync[j] == root);
      if (!listed)
        return 0;
    }
  return 1;
}

CL_API_ENTRY cl_command_buffer_khr CL_API_CALL
POname (clCreateCommandBufferKHR) (
    cl_uint num_queues, const cl_command_queue *queues,
    const cl_command_buffer_properties_khr *properties,
    cl_int *errcode_ret) CL_API_SUFFIX__VERSION_1_2
{
  int errcode = 0;
  cl_command_buffer_khr cmdbuf = NULL;
  POCL_GOTO_ERROR_COND ((num_queues == 0), CL_INVALID_VALUE);
  POCL_GOTO_ERROR_COND ((queues == NULL), CL_INVALID_VALUE);

  if (num_queues > 1)
    {
      for (cl_uint i = 0; i < num_queues; ++i)
        POCL_GOTO_ERROR_COND ((strstr (queues[i]->device->extensions,
                                       "cl_khr_command_buffer_multi_device")
                               == NULL),
                              CL_INVALID_VALUE);
    }

  /* All queues must have the same OpenCL context */
  cl_context ref_ctx = queues[0]->context;

  for (unsigned i = 0; i < num_queues; ++i)
    {
      /* All queues must be valid Command queue objects */
      POCL_GOTO_ERROR_COND ((!IS_CL_OBJECT_VALID (queues[i])),
                            CL_INVALID_COMMAND_QUEUE);

      POCL_GOTO_ERROR_COND ((queues[i]->device == NULL),
                            CL_INVALID_COMMAND_QUEUE);

      POCL_GOTO_ERROR_COND ((queues[i]->context == NULL),
                            CL_INVALID_COMMAND_QUEUE);

      POCL_GOTO_ERROR_COND ((queues[i]->context != ref_ctx),
                            CL_INVALID_COMMAND_QUEUE);

      unsigned num_queues_on_dev = 0;
      for (unsigned j = 0; j < num_queues; ++j)
        {
          if (j != i && queues[i]->device == queues[j]->device)
            num_queues_on_dev += 1;
        }
      POCL_GOTO_ERROR_COND (
        (num_queues_on_dev > 1
         && !(queues[i]->device->cmdbuf_capabilities
              & CL_COMMAND_BUFFER_CAPABILITY_MULTIPLE_QUEUE_KHR)),
        CL_INCOMPATIBLE_COMMAND_QUEUE_KHR);
    }

  cl_uint num_properties = 0;
  cl_command_buffer_properties_khr *seen_keys = NULL;
  cl_bool property_mutable = 0;
  cl_bool property_simultaneous = 0;
  cl_bool property_device_side_sync = 0;
  cl_bool property_assert_no_more_wgs = 0;
  if (properties != NULL)
    {
      const cl_command_buffer_properties_khr *key = 0;
      /* Reject unknown keys before stepping over their values: the list may
       * end right after an invalid key without a value or terminator. */
      for (key = properties; *key != 0; key += 2)
        {
          POCL_GOTO_ERROR_ON (
            (*key != CL_COMMAND_BUFFER_FLAGS_KHR
             && *key != CL_COMMAND_BUFFER_MUTABLE_DISPATCH_ASSERTS_KHR),
            CL_INVALID_VALUE,
            "Unknown property in cl_command_buffer_properties_khr\n");
          num_properties += 1;
        }
      POCL_GOTO_ERROR_ON (
        num_properties == 0, CL_INVALID_VALUE,
        "Properties != NULL, but zero properties in array\n");

      unsigned i = 0;
      seen_keys = alloca (sizeof (cl_command_buffer_properties_khr)
                          * num_properties);

      for (i = 0; i < num_properties; ++i)
        seen_keys[i] = 0;

      i = 0;
      for (key = properties; *key != 0; key += 2, ++i)
        {
          /* Duplicate keys are not allowed */
          for (unsigned j = 0; j < i; ++j)
            {
              POCL_GOTO_ERROR_ON (
                (*key == seen_keys[j]), CL_INVALID_VALUE,
                "Repeated key in cl_command_buffer_properties_khr "
                "*properties\n");
            }

          cl_command_buffer_properties_khr val = key[1];
          /*
          #define CL_COMMAND_BUFFER_SIMULTANEOUS_USE_KHR              (1 << 0)
          #define CL_COMMAND_BUFFER_DEVICE_SIDE_SYNC_KHR              (1 << 2)
          #define CL_COMMAND_BUFFER_MUTABLE_KHR                       (1 << 1)
          */
          switch (*key)
            {
            case CL_COMMAND_BUFFER_FLAGS_KHR:
              property_simultaneous
                = (val & CL_COMMAND_BUFFER_SIMULTANEOUS_USE_KHR) > 0;
              val &= ~CL_COMMAND_BUFFER_SIMULTANEOUS_USE_KHR;
              /* some devices support mutable cmd buffers */
              property_mutable = (val & CL_COMMAND_BUFFER_MUTABLE_KHR) > 0;
              val &= ~CL_COMMAND_BUFFER_MUTABLE_KHR;
              property_device_side_sync
                = (val & CL_COMMAND_BUFFER_DEVICE_SIDE_SYNC_KHR) > 0;
              val &= ~CL_COMMAND_BUFFER_DEVICE_SIDE_SYNC_KHR;

              /* Any flag bits not handled above are invalid */
              POCL_GOTO_ERROR_ON (
                (val != 0), CL_INVALID_VALUE,
                "Unknown flags in CL_COMMAND_BUFFER_FLAGS_KHR property\n");
              seen_keys[i] = *key;
              break;

            case CL_COMMAND_BUFFER_MUTABLE_DISPATCH_ASSERTS_KHR:
              property_assert_no_more_wgs
                = (val
                   & CL_MUTABLE_DISPATCH_ASSERT_NO_ADDITIONAL_WORK_GROUPS_KHR)
                  > 0;
              break;

            default:
              POCL_GOTO_ERROR_ON (1, CL_INVALID_VALUE, "Unknown property "
                  "%zu in command-buffer properties", (size_t)key);
            }
        }
    }

  /* If any of the devices associated with 'queues' does not
   * support a requested capability, error out with
   * CL_INVALID_PROPERTY */
  if (property_mutable)
    {
      for (unsigned i = 0; i < num_queues; ++i)
        {
          POCL_GOTO_ERROR_ON (
            (queues[i]->device->cmdbuf_mutable_dispatch_capabilities == 0),
            CL_INVALID_PROPERTY,
            "CL_COMMAND_BUFFER_MUTABLE_KHR requested but queue %u / device %s"
            " does not support it\n",
            i, queues[i]->device->short_name);
        }
    }

  if (property_simultaneous)
    {
      for (unsigned i = 0; i < num_queues; ++i)
        {
          POCL_GOTO_ERROR_ON (
            !(queues[i]->device->cmdbuf_capabilities
              & CL_COMMAND_BUFFER_CAPABILITY_SIMULTANEOUS_USE_KHR),
            CL_INVALID_PROPERTY,
            "CL_COMMAND_BUFFER_SIMULTANEOUS_USE_KHR requested but queue %u / "
            "device %s does not support it\n",
            i, queues[i]->device->short_name);
        }
    }

  if (property_device_side_sync)
    {
      for (unsigned i = 0; i < num_queues; ++i)
        {
          cl_device_id dev = queues[i]->device;
          POCL_GOTO_ERROR_ON (
            (strstr (dev->extensions, "cl_khr_command_buffer_multi_device")
             == NULL),
            CL_INVALID_VALUE,
            "CL_COMMAND_BUFFER_DEVICE_SIDE_SYNC_KHR requires "
            "cl_khr_command_buffer_multi_device\n");
          POCL_GOTO_ERROR_ON (
            !can_sync_device_side (dev, num_queues, queues),
            CL_INCOMPATIBLE_COMMAND_QUEUE_KHR,
            "CL_COMMAND_BUFFER_DEVICE_SIDE_SYNC_KHR requested but device %s "
            "cannot synchronize device-side with all the queues' devices\n",
            dev->short_name);
        }
    }

  cmdbuf = calloc (1, sizeof (struct _cl_command_buffer_khr));
  if (cmdbuf == NULL)
    {
      errcode = CL_OUT_OF_HOST_MEMORY;
      goto ERROR;
    }

  POCL_INIT_OBJECT (cmdbuf, queues[0]);

  cmdbuf->state = CL_COMMAND_BUFFER_STATE_RECORDING_KHR;
  cmdbuf->num_queues = num_queues;
  cmdbuf->is_mutable = property_mutable;
  cmdbuf->assert_no_more_wgs = property_assert_no_more_wgs;
  cmdbuf->queues
      = (cl_command_queue *)calloc (num_queues, sizeof (cl_command_queue));
  cmdbuf->last_sync_points
    = (cl_sync_point_khr *)calloc (num_queues, sizeof (cl_sync_point_khr));
  if (cmdbuf->queues == NULL || cmdbuf->last_sync_points == NULL)
    {
      errcode = CL_OUT_OF_HOST_MEMORY;
      goto ERROR;
    }
  memcpy (cmdbuf->queues, queues, num_queues * sizeof (cl_command_queue));
  cmdbuf->num_properties = num_properties;
  cmdbuf->data = (void **)calloc (ref_ctx->num_devices, sizeof (void *));
  POCL_INIT_LOCK (cmdbuf->mutex);
  if (num_properties > 0)
    {
      cmdbuf->properties = (cl_command_buffer_properties_khr *)malloc (
          (num_properties * 2 + 1)
          * sizeof (cl_command_buffer_properties_khr));
      memcpy (cmdbuf->properties, properties,
              sizeof (cl_command_buffer_properties_khr)
                  * (num_properties * 2 + 1));
    }

  for (unsigned i = 0; i < num_queues; ++i)
    {
      PoCLRetainCommandQueue (queues[i]);
      if (queues[i]->device != queues[0]->device)
        cmdbuf->is_multi_device = 1;
    }

  if (errcode_ret != NULL)
    *errcode_ret = errcode;
  return cmdbuf;

ERROR:
  if (cmdbuf)
    {
      POCL_MEM_FREE (cmdbuf->queues);
      POCL_MEM_FREE (cmdbuf->last_sync_points);
      POCL_MEM_FREE (cmdbuf->properties);
    }
  POCL_MEM_FREE (cmdbuf);
  if (errcode_ret)
    *errcode_ret = errcode;
  return NULL;
}
POsym (clCreateCommandBufferKHR)
