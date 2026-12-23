/* OpenCL runtime library: clEnqueueCommandBufferKHR()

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

#include "pocl.h"
#include "pocl_cl.h"
#include "pocl_cmdbuf.h"
#include "pocl_mem_management.h"
#include "pocl_util.h"

#include <CL/cl_ext.h>

CL_API_ENTRY
cl_int CL_API_CALL
POname (clEnqueueCommandBufferKHR) (cl_uint num_queues,
                                    cl_command_queue *queues,
                                    cl_command_buffer_khr command_buffer,
                                    cl_uint num_events_in_wait_list,
                                    const cl_event *event_wait_list,
                                    cl_event *event_p)
  CL_API_SUFFIX__VERSION_1_2
{
  int errcode = CL_SUCCESS;

  POCL_RETURN_ERROR_COND ((!IS_CL_OBJECT_VALID (command_buffer)),
                          CL_INVALID_COMMAND_BUFFER_KHR);

  POCL_RETURN_ERROR_COND ((command_buffer->queues == NULL),
                          CL_INVALID_COMMAND_BUFFER_KHR);

  cl_uint num_used_queues = command_buffer->num_queues;
  const cl_command_queue *used_queues = command_buffer->queues;

  POCL_RETURN_ERROR_COND ((num_queues != 0 && queues == NULL),
                          CL_INVALID_VALUE);

  POCL_RETURN_ERROR_COND ((num_queues == 0 && queues != NULL),
                          CL_INVALID_VALUE);

  /* All queues must have the same OpenCL context as the command buffer was
   * created on */
  cl_context ref_ctx = command_buffer->queues[0]->context;

  if (queues != NULL && num_queues != 0)
    {
      POCL_RETURN_ERROR_COND ((num_queues != command_buffer->num_queues),
                              CL_INVALID_VALUE);

      /* All queues must be valid */
      for (unsigned i = 0; i < num_queues; ++i)
        {
          POCL_RETURN_ERROR_COND ((!IS_CL_OBJECT_VALID (queues[i])),
                                  CL_INVALID_COMMAND_QUEUE);

          POCL_RETURN_ERROR_COND ((queues[i]->device == NULL),
                                  CL_INVALID_COMMAND_QUEUE);

          POCL_RETURN_ERROR_COND ((queues[i]->context == NULL),
                                  CL_INVALID_COMMAND_QUEUE);

          POCL_RETURN_ERROR_COND ((queues[i]->context != ref_ctx),
                                  CL_INVALID_CONTEXT);

          /* A substitute queue must target the device of the queue it
           * replaces; its properties may differ. */
          POCL_RETURN_ERROR_COND (
            (queues[i]->device != command_buffer->queues[i]->device),
            CL_INVALID_DEVICE);
        }
      used_queues = queues;
      num_used_queues = num_queues;
    }

  for (unsigned i = 0; i < num_used_queues; ++i)
    {
      cl_device_id dev = used_queues[i]->device;
      cl_command_queue_properties props = used_queues[i]->properties;
      if (dev->cmdbuf_supported_properties)
        POCL_RETURN_ERROR_ON (
          ((props & ~dev->cmdbuf_supported_properties) != 0),
          CL_INCOMPATIBLE_COMMAND_QUEUE_KHR,
          "queue %u has properties not in "
          "CL_DEVICE_COMMAND_BUFFER_SUPPORTED_QUEUE_PROPERTIES_KHR\n",
          i);
      POCL_RETURN_ERROR_ON (
        ((dev->cmdbuf_required_properties & ~props) != 0),
        CL_INCOMPATIBLE_COMMAND_QUEUE_KHR,
        "queue %u lacks properties in "
        "CL_DEVICE_COMMAND_BUFFER_REQUIRED_QUEUE_PROPERTIES_KHR\n",
        i);
    }

  errcode = pocl_check_event_wait_list (
      used_queues[0], num_events_in_wait_list, event_wait_list);
  if (errcode != CL_SUCCESS)
    return errcode;

  POCL_RETURN_ERROR_COND ((!pocl_cmdbuf_is_ready (command_buffer)),
                          CL_INVALID_OPERATION);

  int runs_natively
    = (!command_buffer->is_multi_device)
      && used_queues[0]->device->native_command_buffers;
  /* Submit to queue(s) directly if device supports cmdbufs natively */
  if (runs_natively)
    {
      /* TODO: add base event id & increment global event id counter by number
       * of commands generated by the buffer */
      /* TODO: figure out a way to handle migrations effectively. We can't
       * change the cmd buffer once it's finished recording, as changing would
       * also require changing the hardware resource (e.g. L0 command list),
       * which would negate the point of using cmdbufs in the 1st place. */
      _cl_command_node *node = NULL;
      cl_event final_ev;
      errcode = pocl_create_command (
        &node, used_queues[0], CL_COMMAND_COMMAND_BUFFER_KHR, &final_ev,
        num_events_in_wait_list, event_wait_list,
        pocl_deep_copy_migration_info_list (command_buffer->migr_infos, 0));
      if (errcode != CL_SUCCESS)
        {
          pocl_mem_manager_free_command (node);
          return errcode;
        }

      final_ev->release_command_buffer = CL_TRUE;
      final_ev->command_buffer = command_buffer;
      node->command.replay.buffer = command_buffer;

      if (event_p != NULL)
        *event_p = final_ev;
      else
        POname (clReleaseEvent) (final_ev);

      POname (clRetainCommandBufferKHR) (command_buffer);
      pocl_command_enqueue (used_queues[0], node);
      return errcode;
    }

  /* Submit individual commands manually */
  else
    {
      _cl_command_node *cmd = NULL;
      cl_uint num_syncpoints = command_buffer->num_syncpoints;
      cl_event *syncpoints = alloca (num_syncpoints * sizeof (cl_event));
      memset (syncpoints, 0, num_syncpoints * sizeof (cl_event));
      cl_event *deps = (cl_event *)alloca (
        sizeof (cl_event) * (num_syncpoints + num_events_in_wait_list));
      memset (deps, 0,
              sizeof (cl_event) * (num_syncpoints + num_events_in_wait_list));

      unsigned sync_id = 0;
      /* Serializes the copies with clUpdateMutableCommandsKHR. */
      POCL_LOCK (command_buffer->mutex);
      LL_FOREACH (command_buffer->cmds, cmd)
      {
        unsigned j = 0, k = 0;

        /* Add events from syncpoints to waitlist */
        for (; j < cmd->sync.syncpoint.num_sync_points_in_wait_list; ++j)
          {
            // sync point ids start at 1
            deps[j]
                = syncpoints[cmd->sync.syncpoint.sync_point_wait_list[j] - 1];
          }
        /* Add events from command buffer dependencies to waitlist */
        for (; k < num_events_in_wait_list; ++k, ++j)
          {
            deps[j] = event_wait_list[k];
          }

        _cl_command_node *node = NULL;
        /* The migration infos in the recorded command should not be touched.
           When executing we clone them in order for the implicit migration
           code to be able to insert new implicit sub-buffers and to make the
           list freeable (and its buffers releasable) after the copied command
           instance finishes.  The recorded command's migration infos are
           released in clReleaseCommandBufferKHR's
           pocl_mem_manager_free_command call. */

        errcode = pocl_create_command (
          &node, used_queues[cmd->queue_idx], cmd->type, &syncpoints[sync_id],
          j, deps, pocl_deep_copy_migration_info_list (cmd->migr_infos, 0));
        ++sync_id;

        if (errcode != CL_SUCCESS)
          {
            POCL_MSG_ERR ("Failed to instantiate recorded command: %i\n",
                          errcode);
            POCL_UNLOCK (command_buffer->mutex);
            pocl_mem_manager_free_command (node);
            return errcode;
          }

        errcode = pocl_copy_command_node (node, cmd);

        if (errcode != CL_SUCCESS)
          {
            POCL_MSG_ERR ("Failed to allocate temporary command parameters\n");
            POCL_UNLOCK (command_buffer->mutex);
            pocl_mem_manager_free_command (node);
            return errcode;
          }

        pocl_command_enqueue (used_queues[cmd->queue_idx], node);
      }
      POCL_UNLOCK (command_buffer->mutex);

      /* We need an event for the completion of the command buffer as a whole.
       */
      /* TODO: grab start timestamp before submitting any of the constituent
       * commands */
      /* TODO: which queue should be managing the buffer completion event? */
      _cl_command_node *node = NULL;
      cl_event final_ev;
      errcode = pocl_create_command (
        &node, used_queues[0], CL_COMMAND_MARKER, &final_ev,
        command_buffer->num_syncpoints, syncpoints, NULL);
      if (errcode != CL_SUCCESS)
        {
          pocl_mem_manager_free_command (node);
          return errcode;
        }

      /* Overwrite profiling data availability flag if any queue the buffer
       * runs on does not provide it */
      for (unsigned i = 0; i < num_used_queues; ++i)
        {
          node->sync.event.event->profiling_available
            &= (used_queues[i]->properties & CL_QUEUE_PROFILING_ENABLE) ? 1
                                                                        : 0;
        }

      /* The completion marker stands for the whole command buffer. */
      final_ev->command_type = CL_COMMAND_COMMAND_BUFFER_KHR;
      final_ev->release_command_buffer = CL_TRUE;
      final_ev->command_buffer = command_buffer;

      if (event_p != NULL)
        *event_p = final_ev;
      else
        POname (clReleaseEvent) (final_ev);

      for (unsigned i = 0; i < command_buffer->num_syncpoints; ++i)
        {
          POname (clReleaseEvent) (syncpoints[i]);
        }
      POname (clRetainCommandBufferKHR) (command_buffer);
      pocl_command_enqueue (used_queues[0], node);
    }

  return CL_SUCCESS;
}
POsym (clEnqueueCommandBufferKHR)
