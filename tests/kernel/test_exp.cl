#ifdef cl_khr_fp64
#pragma OPENCL EXTENSION cl_khr_fp64 : enable

static void
check_exp (double x, double result, double expected, int width)
{
  if (isinf (expected))
    {
      if (result != expected)
        printf ("FAIL: double%d exp(%a) = %a, expected %a\n", width, x,
                result, expected);
      return;
    }

  double tolerance = 3.0 * (expected - nextafter (expected, 0.0));
  if (!isfinite (result) || fabs (result - expected) > tolerance)
    printf ("FAIL: double%d exp(%a) = %a, expected %a\n", width, x, result,
            expected);
}
#endif

kernel void
test_exp ()
{
#ifdef cl_khr_fp64
  /* Keep the inputs out of constant folding. */
  volatile double2 inputs[] = {
    (double2) (0.0, 709.0),
    /* The old SLEEF cutoff and its successor. */
    (double2) (0x1.62e42fe102c83p+9, 0x1.62e42fe102c84p+9),
    (double2) (0x1.62e42fe82517ep+9, 0x1.62e42fefa39efp+9),
    /* The first overflowing input and a larger input. */
    (double2) (0x1.62e42fefa39f0p+9, 710.0)
  };
  /* Nearest doubles, computed with 180 decimal digits of precision. */
  const double2 expected[] = {
    (double2) (1.0, 0x1.d422d2be5dc9bp+1022),
    (double2) (0x1.ffffc57ca84a9p+1023, 0x1.ffffc57ca88a9p+1023),
    (double2) (0x1.ffffe205e4935p+1023, 0x1.fffffffffff2ap+1023),
    (double2) (INFINITY, INFINITY)
  };

  for (int i = 0; i < 4; ++i)
    {
      double2 x = inputs[i];
      double2 result = exp (x);
      for (int lane = 0; lane < 2; ++lane)
        {
          check_exp (x[lane], exp (x[lane]), expected[i][lane], 1);
          check_exp (x[lane], result[lane], expected[i][lane], 2);
        }
    }
#else
  printf ("SKIP: cl_khr_fp64 not supported\n");
#endif
}
