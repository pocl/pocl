/* OpenCL runtime library: clUpdateMutableCommandsKHR()

   Copyright (c) 2024,2025 Michal Babej, Henry Linjamäki / Intel Finland Oy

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
#include "pocl_cmdbuf.h"
#include "pocl_shared.h"
#include "pocl_util.h"

typedef struct
{
  size_t global_offset[3];
  size_t local_size[3];
  size_t num_groups[3];
  int local_size_specified;
} pocl_ndrange_update;

static cl_int
pocl_check_dispatch_config (cl_command_buffer_khr command_buffer,
                            cl_command_buffer_update_type_khr config_type,
                            const void *config,
                            pocl_ndrange_update *update)
{
  POCL_RETURN_ERROR_COND (
    (config_type != CL_STRUCTURE_TYPE_MUTABLE_DISPATCH_CONFIG_KHR),
    CL_INVALID_VALUE);
  POCL_RETURN_ERROR_COND ((config == NULL), CL_INVALID_VALUE);

  const cl_mutable_dispatch_config_khr *cfg = config;
  _cl_command_node *cmd = cfg->command;
  POCL_RETURN_ERROR_COND ((cmd == NULL || cmd->cmd_buffer != command_buffer
                           || cmd->type != CL_COMMAND_NDRANGE_KERNEL),
                          CL_INVALID_MUTABLE_COMMAND_KHR);

  _cl_command_run *run = &cmd->command.run;
  cl_mutable_dispatch_fields_khr fields = run->updatable_fields;

  POCL_RETURN_ERROR_COND (
    (cfg->work_dim != 0 && cfg->work_dim != run->pc.work_dim),
    CL_INVALID_OPERATION);
  POCL_RETURN_ERROR_COND (((cfg->num_args > 0 || cfg->num_svm_args > 0)
                           && !(fields & CL_MUTABLE_DISPATCH_ARGUMENTS_KHR)),
                          CL_INVALID_OPERATION);
  POCL_RETURN_ERROR_COND (
    (cfg->num_exec_infos > 0 && !(fields & CL_MUTABLE_DISPATCH_EXEC_INFO_KHR)),
    CL_INVALID_OPERATION);
  POCL_RETURN_ERROR_COND (
    (cfg->global_work_offset != NULL
     && !(fields & CL_MUTABLE_DISPATCH_GLOBAL_OFFSET_KHR)),
    CL_INVALID_OPERATION);
  POCL_RETURN_ERROR_COND ((cfg->global_work_size != NULL
                           && !(fields & CL_MUTABLE_DISPATCH_GLOBAL_SIZE_KHR)),
                          CL_INVALID_OPERATION);
  POCL_RETURN_ERROR_COND ((cfg->local_work_size != NULL
                           && !(fields & CL_MUTABLE_DISPATCH_LOCAL_SIZE_KHR)),
                          CL_INVALID_OPERATION);
  POCL_RETURN_ERROR_COND (((cfg->arg_list == NULL) != (cfg->num_args == 0)),
                          CL_INVALID_VALUE);
  POCL_RETURN_ERROR_COND (
    ((cfg->arg_svm_list == NULL) != (cfg->num_svm_args == 0)),
    CL_INVALID_VALUE);
  POCL_RETURN_ERROR_COND (
    ((cfg->exec_info_list == NULL) != (cfg->num_exec_infos == 0)),
    CL_INVALID_VALUE);

  cl_device_id dev = cmd->device
                       ? cmd->device
                       : command_buffer->queues[cmd->queue_idx]->device;

  size_t global_size[3];
  for (unsigned i = 0; i < 3; ++i)
    global_size[i] = run->pc.num_groups[i] * run->pc.local_size[i];

  const size_t *local_size = cfg->local_work_size;
  if (local_size == NULL && run->local_size_specified)
    local_size = run->pc.local_size;
  update->local_size_specified = (local_size != NULL);

  return pocl_kernel_calc_wg_size (
    pocl_real_dev (dev), run->kernel, cmd->program_device_i, run->pc.work_dim,
    cfg->global_work_offset ? cfg->global_work_offset : run->pc.global_offset,
    cfg->global_work_size ? cfg->global_work_size : global_size, local_size,
    update->global_offset, update->local_size, update->num_groups);
}

CL_API_ENTRY cl_int
POname (clUpdateMutableCommandsKHR) (
  cl_command_buffer_khr command_buffer,
  cl_uint num_configs,
  const cl_command_buffer_update_type_khr *config_types,
  const void **configs)
{
  cl_int errcode = CL_SUCCESS;

  POCL_RETURN_ERROR_COND ((!IS_CL_OBJECT_VALID (command_buffer)),
                          CL_INVALID_COMMAND_BUFFER_KHR);

  int is_ready = pocl_cmdbuf_is_ready (command_buffer);
  POCL_RETURN_ERROR_COND (!is_ready, CL_INVALID_OPERATION);

  POCL_RETURN_ERROR_COND ((command_buffer->is_mutable == CL_FALSE),
                          CL_INVALID_OPERATION);

  POCL_RETURN_ERROR_COND (((config_types == NULL) != (num_configs == 0)),
                          CL_INVALID_VALUE);
  POCL_RETURN_ERROR_COND (((configs == NULL) != (num_configs == 0)),
                          CL_INVALID_VALUE);
  if (num_configs == 0)
    return CL_SUCCESS;

  /* Check all the configs before applying any of them: on error, none of
   * the updates are preserved. */
  pocl_ndrange_update *updates
    = calloc (num_configs, sizeof (pocl_ndrange_update));
  POCL_RETURN_ERROR_COND ((updates == NULL), CL_OUT_OF_HOST_MEMORY);

  /* Enqueues copy the commands under the same lock. */
  POCL_LOCK (command_buffer->mutex);
  for (cl_uint i = 0; i < num_configs; ++i)
    {
      errcode = pocl_check_dispatch_config (command_buffer, config_types[i],
                                            configs[i], &updates[i]);
      if (errcode != CL_SUCCESS)
        goto ERROR;
    }

  for (cl_uint i = 0; i < num_configs; ++i)
    {
      const cl_mutable_dispatch_config_khr *cfg = configs[i];
      _cl_command_run *run = &cfg->command->command.run;
      memcpy (run->pc.global_offset, updates[i].global_offset,
              sizeof (updates[i].global_offset));
      memcpy (run->pc.local_size, updates[i].local_size,
              sizeof (updates[i].local_size));
      memcpy (run->pc.num_groups, updates[i].num_groups,
              sizeof (updates[i].num_groups));
      run->local_size_specified = updates[i].local_size_specified;
    }

ERROR:
  POCL_UNLOCK (command_buffer->mutex);
  free (updates);
  return errcode;
}
POsym (clUpdateMutableCommandsKHR)
