/* OpenCL built-in library: get_fence()

   Copyright (c) 2026 pocl developers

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

/* On CPU devices all the address spaces are in the same memory,
   so the fence covering both global and local memory is always valid. */

#if defined(__opencl_c_generic_address_space)

cl_mem_fence_flags _CL_OVERLOADABLE
get_fence (const void *ptr)
{
  return CLK_GLOBAL_MEM_FENCE | CLK_LOCAL_MEM_FENCE;
}

cl_mem_fence_flags _CL_OVERLOADABLE
get_fence (void *ptr)
{
  return CLK_GLOBAL_MEM_FENCE | CLK_LOCAL_MEM_FENCE;
}

#endif
