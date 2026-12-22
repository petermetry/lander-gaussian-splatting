/* Height-field ray caster and cast-shadow map.  gcc -O3 -march=native -ffast-math -shared -fPIC */
#include <math.h>
#include <stdlib.h>
static inline float bil(const float *d, int n, float u, float v) {
  if (u < 0)
    u = 0;
  if (v < 0)
    v = 0;
  if (u > n - 1.001f)
    u = n - 1.001f;
  if (v > n - 1.001f)
    v = n - 1.001f;
  int i = (int)v, j = (int)u;
  float a = v - i, b = u - j;
  const float *p = d + (size_t)i * n + j;
  return (1 - a) * ((1 - b) * p[0] + b * p[1]) + a * ((1 - b) * p[n] + b * p[n + 1]);
}
/* dem[row=y][col=x], cell size res, origin (x0,y0).  R: camera-to-world, row major, camera z
   forward. t[] = range along the unit ray, negative when nothing is hit. */
void raycast(const float *dem, int n, float res, float x0, float y0, float zmax, const float *c,
             const float *R, float f, float cx, float cy, int w, int h, float tmax, float step0,
             float *t) {
  for (int r = 0; r < h; r++)
    for (int q = 0; q < w; q++) {
      float a = (q - cx) / f, b = (r - cy) / f, L = 1.f / sqrtf(a * a + b * b + 1);
      float dx = (R[0] * a + R[1] * b + R[2]) * L, dy = (R[3] * a + R[4] * b + R[5]) * L,
            dz = (R[6] * a + R[7] * b + R[8]) * L;
      float s = 0, out = -1, prev = 0;
      int hit = 0;
      if (c[2] > zmax) {
        if (dz >= -1e-6f) {
          t[r * w + q] = -1;
          continue;
        }
        s = (zmax - c[2]) / dz;
        prev = s;
      }
      while (s < tmax) {
        float x = c[0] + s * dx, y = c[1] + s * dy, z = c[2] + s * dz;
        float u = (x - x0) / res, v = (y - y0) / res;
        if (z > zmax && dz >= 0)
          break;
        if (u < 0 || v < 0 || u > n - 1 || v > n - 1) {
          if (s > 0 && prev > 0 && hit)
            break;
          prev = s;
          s += step0 + 0.004f * s;
          continue;
        }
        hit = 1;
        float g = z - bil(dem, n, u, v);
        if (g <= 0) {
          float lo = prev, hi = s;
          for (int k = 0; k < 14; k++) {
            float m = .5f * (lo + hi);
            float zz =
                c[2] + m * dz - bil(dem, n, (c[0] + m * dx - x0) / res, (c[1] + m * dy - y0) / res);
            if (zz > 0)
              lo = m;
            else
              hi = m;
          }
          out = .5f * (lo + hi);
          break;
        }
        prev = s;
        float st = 0.35f * g;
        float mn = step0 + 0.0008f * s;
        s += st > mn ? st : mn;
      }
      t[r * w + q] = out;
    }
}
/* lit[]=1 when the sun is visible, soft edge over the solar disc (half-angle pen, rad) */
void shadow(const float *dem, int n, float res, float zmax, float sx, float sy, float sz, float pen,
            float *lit) {
  float hn = sqrtf(sx * sx + sy * sy);
  float te = sz / hn, ux = sx / hn, uy = sy / hn;
  for (int i = 0; i < n; i++)
    for (int j = 0; j < n; j++) {
      float z0 = dem[(size_t)i * n + j], worst = 1e9f;
      for (float k = 1;; k += (k < 40 ? 1.f : 1.f + 0.02f * k)) {
        float u = j + k * ux, v = i + k * uy;
        if (u < 0 || v < 0 || u > n - 1 || v > n - 1)
          break;
        float ray = k * res * te;
        if (z0 + ray > zmax)
          break;
        float m = te - (bil(dem, n, u, v) - z0) / (k * res);
        if (m < worst) {
          worst = m;
          if (worst < -pen)
            break;
        }
      }
      float e = (worst + pen) / (2 * pen);
      lit[(size_t)i * n + j] = e < 0 ? 0 : (e > 1 ? 1 : e);
    }
}
