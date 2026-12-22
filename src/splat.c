/* Forward and backward pass of normalised Gaussian splatting.  gcc -O3 -march=native -ffast-math
 * -fopenmp */
#include <math.h>
#include <string.h>
#include <stdlib.h>
static inline float ex(float x) {
  return x < -9 ? 0 : expf(x);
}
#define BOX                                                                                        \
  int R = (int)ceilf(2.5f * s[k]);                                                                 \
  int u0 = (int)floorf(u[k] + .5f), v0 = (int)floorf(v[k] + .5f);                                  \
  int a0 = u0 - R < 0 ? 0 : u0 - R, a1 = u0 + R > px - 1 ? px - 1 : u0 + R,                        \
      b0 = v0 - R < 0 ? 0 : v0 - R, b1 = v0 + R > px - 1 ? px - 1 : v0 + R;                        \
  if (!ok[k] || a0 > a1 || b0 > b1)                                                                \
    continue;                                                                                      \
  float q = -.5f / (s[k] * s[k]);
void forward(int n, int px, const unsigned char *ok, const float *u, const float *v, const float *s,
             const float *c, const float *o, const float *z, float *num, float *den, float *dep) {
  memset(num, 0, 4 * px * px);
  memset(den, 0, 4 * px * px);
  memset(dep, 0, 4 * px * px);
  for (int i = 0; i < px * px; i++)
    den[i] = 1e-4f;
  for (int k = 0; k < n; k++) {
    BOX for (int b = b0; b <= b1; b++) {
      float dy = (b - v[k]) * (b - v[k]);
      for (int a = a0; a <= a1; a++) {
        float w = o[k] * ex(q * ((a - u[k]) * (a - u[k]) + dy));
        int i = b * px + a;
        num[i] += w * c[k];
        den[i] += w;
        dep[i] += w * z[k];
      }
    }
  }
}
/* g = dL/dI */
void backward(int n, int px, const unsigned char *ok, const float *u, const float *v,
              const float *s, const float *c, const float *o, const float *im, const float *den,
              const float *g, float *gu, float *gv, float *gs, float *gc, float *go) {
#pragma omp parallel for schedule(dynamic, 256)
  for (int k = 0; k < n; k++) {
    gu[k] = gv[k] = gs[k] = gc[k] = go[k] = 0;
    BOX float U = 0, V = 0, S = 0, Cc = 0, O = 0;
    for (int b = b0; b <= b1; b++) {
      float y = b - v[k];
      for (int a = a0; a <= a1; a++) {
        float x = a - u[k], r = x * x + y * y, e = ex(q * r);
        int i = b * px + a;
        float h = g[i] / den[i];
        float t = h * (c[k] - im[i]) * e;
        O += t;
        Cc += h * e;
        U += t * x;
        V += t * y;
        S += t * r;
      }
    }
    float o_ = o[k], i2 = 1 / (s[k] * s[k]);
    go[k] = O;
    gc[k] = Cc * o_;
    gu[k] = U * o_ * i2;
    gv[k] = V * o_ * i2;
    gs[k] = S * o_ * i2 / s[k];
  }
}
