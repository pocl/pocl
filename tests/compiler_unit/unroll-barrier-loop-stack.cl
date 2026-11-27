// A short loop carrying a wide value across its barriers is fully unrolled
// without an unroll request only while the context arrays of the copies fit
// the stack budget: with a local size of 256, but not 4096.
kernel void wide(global uint16 *out, global const uint16 *in) {
  local uint s[4096];
  size_t l = get_local_id(0), i = get_global_id(0);
  uint16 acc = in[i];
  for (int it = 0; it < 16; it++) {
    s[l] = acc.s0;
    barrier(CLK_LOCAL_MEM_FENCE);
    acc = acc * 3 + s[(l + 1) & (get_local_size(0) - 1)];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  out[i] = acc;
}

// A wide value that the loop phi carries from after the barrier to before the
// next copy's barrier doesn't cross a barrier in the copies, so the loop is
// fully unrolled at 4096 too.
kernel void handoff(global uint16 *out, global const uint16 *in) {
  local uint s[4096];
  size_t l = get_local_id(0), i = get_global_id(0);
  uint16 acc = in[i];
  for (int it = 0; it < 16; it++) {
    s[l] = acc.s0 + acc.sf;
    barrier(CLK_LOCAL_MEM_FENCE);
    acc = in[s[(l + 1) & (get_local_size(0) - 1)]];
  }
  out[i] = acc;
}
