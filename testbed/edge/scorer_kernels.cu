// GPU kernels of the scorer (edge/lean_render.py kernels()): each repeats, operation by operation, the PyTorch code it
// replaces, in the same order and float rounding (built with --fmad=false; an FMA only where cuBLAS uses one), so its
// results are the same bits, in one pass over memory instead of one kernel per operation.
#include <cuda_runtime.h>
#include <stdint.h>

struct View {
  float wv[16], fp[16];  // world_view_transform, full_proj_transform (row-major, row-vector convention)
  float W, H, fx, fy, lx, ly, lx_neg, ly_neg;
};

// p @ M for p = (x, y, z, 1), column j: the cuBLAS sgemm sum over k in order, one FMA per term
__device__ __forceinline__ float rowmul(float x, float y, float z, const float* M, int j) {
  float acc = __fmul_rn(x, M[j]);
  acc = __fmaf_rn(y, M[4 + j], acc);
  acc = __fmaf_rn(z, M[8 + j], acc);
  return __fmaf_rn(1.0f, M[12 + j], acc);
}

// lean_render's former world_cov per Gaussian, the world covariance R S S^T R^T from the raw rotation and log scales:
// q / max(|q|, 1e-12) (|q|^2 summed in pairs, as torch's norm), R from q, M = R diag(exp(s)), M M^T (sums in order)
__device__ __forceinline__ void world_cov(const float* q4, const float* ls, float* cv) {
  float r = q4[0], x = q4[1], y = q4[2], z = q4[3];
  float nr = fmaxf(__fsqrt_rn(__fadd_rn(__fadd_rn(__fmul_rn(r, r), __fmul_rn(x, x)), __fadd_rn(__fmul_rn(y, y), __fmul_rn(z, z)))), 1e-12f);
  r = __fdiv_rn(r, nr); x = __fdiv_rn(x, nr); y = __fdiv_rn(y, nr); z = __fdiv_rn(z, nr);
#define M __fmul_rn
#define A __fadd_rn
#define S __fsub_rn
  float R[9] = {S(1.0f, M(2.0f, A(M(y, y), M(z, z)))), M(2.0f, S(M(x, y), M(r, z))), M(2.0f, A(M(x, z), M(r, y))),
                M(2.0f, A(M(x, y), M(r, z))), S(1.0f, M(2.0f, A(M(x, x), M(z, z)))), M(2.0f, S(M(y, z), M(r, x))),
                M(2.0f, S(M(x, z), M(r, y))), M(2.0f, A(M(y, z), M(r, x))), S(1.0f, M(2.0f, A(M(x, x), M(y, y))))};
  float Mm[9];
  for (int a = 0; a < 3; a++)
    for (int k = 0; k < 3; k++) Mm[3 * a + k] = M(R[3 * a + k], expf(ls[k]));
  const int ij[6][2] = {{0, 0}, {0, 1}, {0, 2}, {1, 1}, {1, 2}, {2, 2}};  // xx, xy, xz, yy, yz, zz
  for (int e = 0; e < 6; e++) {
    const float* u = Mm + 3 * ij[e][0];
    const float* v = Mm + 3 * ij[e][1];
    cv[e] = A(A(M(u[0], v[0]), M(u[1], v[1])), M(u[2], v[2]));
  }
#undef M
#undef A
#undef S
}

// lean_render.touches_view, per Gaussian
__global__ void touches_view_k(int64_t n, const float* __restrict__ xyz, const bool* __restrict__ drawn,
                               const float* __restrict__ rot, const float* __restrict__ lsc, bool* __restrict__ out, View c) {
  int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
  if (i >= n) return;
  if (!drawn[i]) { out[i] = false; return; }
  float x = xyz[3 * i], y = xyz[3 * i + 1], zw = xyz[3 * i + 2];
  float v0 = rowmul(x, y, zw, c.wv, 0), v1 = rowmul(x, y, zw, c.wv, 1), z = rowmul(x, y, zw, c.wv, 2);
  if (!(z > 0.2f)) { out[i] = false; return; }
  float h0 = rowmul(x, y, zw, c.fp, 0), h1 = rowmul(x, y, zw, c.fp, 1), h3 = rowmul(x, y, zw, c.fp, 3);
  float w = __fadd_rn(h3, 1e-7f);
  float px = __fmul_rn(__fsub_rn(__fmul_rn(__fadd_rn(__fdiv_rn(h0, w), 1.0f), c.W), 1.0f), 0.5f);
  float py = __fmul_rn(__fsub_rn(__fmul_rn(__fadd_rn(__fdiv_rn(h1, w), 1.0f), c.H), 1.0f), 0.5f);
  float zc = fmaxf(z, 0.2f);
  float txc = __fmul_rn(fminf(fmaxf(__fdiv_rn(v0, zc), c.lx_neg), c.lx), zc);
  float tyc = __fmul_rn(fminf(fmaxf(__fdiv_rn(v1, zc), c.ly_neg), c.ly), zc);
  // Wv = wv[:3, :3].T: Wv[r][k] = wv[k][r]
  float r0 = __fmul_rn(__fdiv_rn(1.0f, zc), c.fx), r1 = __fmul_rn(__fdiv_rn(1.0f, zc), c.fy);
  float zz2 = __fmul_rn(zc, zc);
  float s0 = __fdiv_rn(__fmul_rn(txc, c.fx), zz2), s1 = __fdiv_rn(__fmul_rn(tyc, c.fy), zz2);
  float t0[3], t1[3];
  for (int k = 0; k < 3; k++) {
    t0[k] = __fsub_rn(__fmul_rn(r0, c.wv[4 * k + 0]), __fmul_rn(s0, c.wv[4 * k + 2]));
    t1[k] = __fsub_rn(__fmul_rn(r1, c.wv[4 * k + 1]), __fmul_rn(s1, c.wv[4 * k + 2]));
  }
  float C[6];
  world_cov(rot + 4 * i, lsc + 3 * i, C);
  float xx = C[0], xy = C[1], xz = C[2], yy = C[3], yz = C[4], zz = C[5];
#define QUAD(u, v) __fadd_rn(__fadd_rn( \
    __fmul_rn(u[0], __fadd_rn(__fadd_rn(__fmul_rn(xx, v[0]), __fmul_rn(xy, v[1])), __fmul_rn(xz, v[2]))), \
    __fmul_rn(u[1], __fadd_rn(__fadd_rn(__fmul_rn(xy, v[0]), __fmul_rn(yy, v[1])), __fmul_rn(yz, v[2])))), \
    __fmul_rn(u[2], __fadd_rn(__fadd_rn(__fmul_rn(xz, v[0]), __fmul_rn(yz, v[1])), __fmul_rn(zz, v[2]))))
  float a = __fadd_rn(QUAD(t0, t0), 0.3f), b = QUAD(t0, t1), cc = __fadd_rn(QUAD(t1, t1), 0.3f);
#undef QUAD
  float mid = __fmul_rn(0.5f, __fadd_rn(a, cc));
  float disc = fmaxf(__fsub_rn(__fmul_rn(mid, mid), __fsub_rn(__fmul_rn(a, cc), __fmul_rn(b, b))), 0.1f);
  float lam = __fadd_rn(mid, __fsqrt_rn(disc));
  float rad = __fadd_rn(ceilf(__fmul_rn(__fsqrt_rn(lam), 3.0f)), 16.0f);
  out[i] = __fadd_rn(px, rad) >= 0.0f && __fsub_rn(px, rad) < c.W && __fadd_rn(py, rad) >= 0.0f && __fsub_rn(py, rad) < c.H;
}

extern "C" int touches_view(int64_t n, const float* xyz, const bool* drawn, const float* rot, const float* lsc, bool* out,
                            const float* prm) {
  View c;
  for (int k = 0; k < 16; k++) { c.wv[k] = prm[k]; c.fp[k] = prm[16 + k]; }
  c.W = prm[32]; c.H = prm[33]; c.fx = prm[34]; c.fy = prm[35]; c.lx = prm[36]; c.ly = prm[37]; c.lx_neg = prm[38]; c.ly_neg = prm[39];
  touches_view_k<<<(unsigned)((n + 255) / 256), 256>>>(n, xyz, drawn, rot, lsc, out, c);
  return (int)cudaGetLastError();
}

struct Sh {
  float c0, c1, c2[5], c3[7];  // utils.sh_utils C0..C3 as float (what torch makes of a Python float times a float tensor)
};

// lean_render.ViewSubset.fill_colors after the gather: utils.sh_utils.eval_sh(3, rows.transpose(1, 2), dirs) + 0.5,
// clamped at 0, written to colors[pos]. rows: (m, 16, 3) floats, or (m, 48) codes into lut (48, 256) when codes is given.
// One thread per (Gaussian, channel); terms added in the order Python evaluates eval_sh.
__global__ void sh_colors_k(int64_t m, const int64_t* __restrict__ pos, const float* __restrict__ rows,
                            const uint8_t* __restrict__ codes, const float* __restrict__ lut,
                            const float* __restrict__ dirs, float* __restrict__ colors, Sh k) {
  int64_t t = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
  if (t >= 3 * m) return;
  int64_t i = t / 3;
  int c = (int)(t % 3);
  float sh[16];
  for (int j = 0; j < 16; j++) {
    int64_t e = i * 48 + j * 3 + c;
    sh[j] = codes ? lut[(j * 3 + c) * 256 + codes[e]] : rows[e];
  }
  float x = dirs[3 * i], y = dirs[3 * i + 1], z = dirs[3 * i + 2];
#define M __fmul_rn
#define A __fadd_rn
#define S __fsub_rn
  float r = M(sh[0], k.c0);
  r = S(A(S(r, M(M(y, k.c1), sh[1])), M(M(z, k.c1), sh[2])), M(M(x, k.c1), sh[3]));
  float xx = M(x, x), yy = M(y, y), zz = M(z, z), xy = M(x, y), yz = M(y, z), xz = M(x, z);
  r = A(r, M(M(xy, k.c2[0]), sh[4]));
  r = A(r, M(M(yz, k.c2[1]), sh[5]));
  r = A(r, M(M(S(S(M(zz, 2.0f), xx), yy), k.c2[2]), sh[6]));
  r = A(r, M(M(xz, k.c2[3]), sh[7]));
  r = A(r, M(M(S(xx, yy), k.c2[4]), sh[8]));
  r = A(r, M(M(M(y, k.c3[0]), S(M(xx, 3.0f), yy)), sh[9]));
  r = A(r, M(M(M(xy, k.c3[1]), z), sh[10]));
  r = A(r, M(M(M(y, k.c3[2]), S(S(M(zz, 4.0f), xx), yy)), sh[11]));
  r = A(r, M(M(M(z, k.c3[3]), S(S(M(zz, 2.0f), M(xx, 3.0f)), M(yy, 3.0f))), sh[12]));
  r = A(r, M(M(M(x, k.c3[4]), S(S(M(zz, 4.0f), xx), yy)), sh[13]));
  r = A(r, M(M(M(z, k.c3[5]), S(xx, yy)), sh[14]));
  r = A(r, M(M(M(x, k.c3[6]), S(xx, M(yy, 3.0f))), sh[15]));
  r = A(r, 0.5f);
#undef M
#undef A
#undef S
  colors[3 * pos[i] + c] = r < 0.0f ? 0.0f : r;  // clamp_min(0): NaN stays NaN
}

extern "C" int sh_colors(int64_t m, const int64_t* pos, const float* rows, const uint8_t* codes, const float* lut,
                         const float* dirs, float* colors, const float* prm) {
  Sh k;
  k.c0 = prm[0]; k.c1 = prm[1];
  for (int j = 0; j < 5; j++) k.c2[j] = prm[2 + j];
  for (int j = 0; j < 7; j++) k.c3[j] = prm[7 + j];
  if (m > 0) sh_colors_k<<<(unsigned)((3 * m + 255) / 256), 256>>>(m, pos, rows, codes, lut, dirs, colors, k);
  return (int)cudaGetLastError();
}
