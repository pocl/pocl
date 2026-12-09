/* OpenCL built-in library: barrier()

   Copyright (c) 2026 pocl developers

   Permission is hereby granted, free of charge, to any person obtaining a copy
   of this software and associated documentation files (the "Software"), to deal
   in the Software without restriction, including without limitation the rights
   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
   copies of the Software, and to permit persons to whom the Software is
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

/* "pocl.barrier" is an illegal C function name on purpose: it's a magic
   handle based on which the kernel compiler recognizes the work-group
   barrier. __identifier() (a Microsoft extension, this file must be compiled
   with -fms-extensions) gives the function that exact name on every target;
   an asm label would get a "\01" prefix on targets with a user label prefix
   (e.g. Darwin, 32-bit Windows). */
void __identifier ("pocl.barrier") (void)
    __attribute__ ((convergent, noduplicate));

/* always_inline: avoid the "noinline optnone" which -O0 would add;
   the kernel compiler inlines the barrier anyway (FlattenGlobals). */
/* The parameter is "unsigned int" instead of cl_mem_fence_flags (uint):
   in the C library sources uint is uint32_t, which can be unsigned long
   (e.g. with newlib on TCE) and would then be mangled differently than
   the OpenCL C uint. */
void _CL_OVERLOADABLE _CL_ALWAYSINLINE __attribute__ ((convergent, noduplicate))
POCL_BUILTIN_PREFIX (barrier) (unsigned int flags)
{
  __identifier ("pocl.barrier") ();
}
