// C shim over spz::saveSpz / spz::loadSpz. A Gaussian is one row of 59 floats, as in the PLY files we stream:
//   0:3 position, 3:6 colour DC, 6:51 SH degrees 1-3 (15 red, 15 green, 15 blue), 51 opacity (logit),
//   52:55 scale (log), 55:59 rotation (w, x, y, z). No coordinate conversion (as in the codec pilot).
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "load-spz.h"

extern "C" {

// Returns 0 on success; *out is malloc'ed (free with spz_shim_free).
int spz_shim_encode(const float* rows, size_t n, int sh1_bits, int sh_rest_bits, uint8_t** out, size_t* out_len) {
  spz::GaussianCloud g;
  g.numPoints = (int32_t)n;
  g.shDegree = 3;
  g.positions.resize(n * 3);
  g.scales.resize(n * 3);
  g.rotations.resize(n * 4);
  g.alphas.resize(n);
  g.colors.resize(n * 3);
  g.sh.resize(n * 45);
  for (size_t i = 0; i < n; i++) {
    const float* r = rows + 59 * i;
    for (int k = 0; k < 3; k++) {
      g.positions[3 * i + k] = r[k];
      g.colors[3 * i + k] = r[3 + k];
      g.scales[3 * i + k] = r[52 + k];
    }
    g.alphas[i] = r[51];
    g.rotations[4 * i + 0] = r[56];  // PLY w x y z -> SPZ x y z w
    g.rotations[4 * i + 1] = r[57];
    g.rotations[4 * i + 2] = r[58];
    g.rotations[4 * i + 3] = r[55];
    for (int c = 0; c < 15; c++)
      for (int ch = 0; ch < 3; ch++) g.sh[45 * i + 3 * c + ch] = r[6 + 15 * ch + c];
  }
  spz::PackOptions o;
  o.sh1Bits = (uint8_t)sh1_bits;
  o.shRestBits = (uint8_t)sh_rest_bits;
  std::vector<uint8_t> buf;
  if (!spz::saveSpz(g, o, &buf)) return 1;
  *out = (uint8_t*)malloc(buf.size());
  if (!*out) return 2;
  memcpy(*out, buf.data(), buf.size());
  *out_len = buf.size();
  return 0;
}

// rows must hold n_max rows; returns 0 on success and sets *n.
int spz_shim_decode(const uint8_t* data, size_t len, float* rows, size_t n_max, size_t* n) {
  spz::UnpackOptions u;
  spz::GaussianCloud g = spz::loadSpz(data, len, u);
  if (g.numPoints <= 0 || (size_t)g.numPoints > n_max || g.shDegree != 3) return 1;
  *n = (size_t)g.numPoints;
  for (size_t i = 0; i < *n; i++) {
    float* r = rows + 59 * i;
    for (int k = 0; k < 3; k++) {
      r[k] = g.positions[3 * i + k];
      r[3 + k] = g.colors[3 * i + k];
      r[52 + k] = g.scales[3 * i + k];
    }
    r[51] = g.alphas[i];
    r[55] = g.rotations[4 * i + 3];
    r[56] = g.rotations[4 * i + 0];
    r[57] = g.rotations[4 * i + 1];
    r[58] = g.rotations[4 * i + 2];
    for (int c = 0; c < 15; c++)
      for (int ch = 0; ch < 3; ch++) r[6 + 15 * ch + c] = g.sh[45 * i + 3 * c + ch];
  }
  return 0;
}

void spz_shim_free(uint8_t* p) { free(p); }

}  // extern "C"
