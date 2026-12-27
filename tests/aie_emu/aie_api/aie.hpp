// A small host stand-in for the parts of aie_api that the kernels in kernels/ use, so that its arithmetic and data order
// can be tested on the CPU. Written from the documented behaviour; f32 operations are plain IEEE single precision and
// bf16 rounding is to nearest even (the kernel sets conv_even). It says nothing about speed or hangs.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <utility>

#define __attribute__(x)
#define always_inline
typedef int8_t int8;
typedef int16_t int16;
typedef int32_t int32;
struct int4 { int8_t v; };
struct accfloat {};
struct acc32 {};

struct bfloat16 {
  uint16_t bits;
  bfloat16() = default;
  bfloat16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffff) > 0x7f800000) { bits = 0x7fc0; return; }
    u += 0x7fff + ((u >> 16) & 1); // nearest, ties to even
    bits = (uint16_t)(u >> 16);
  }
  operator float() const {
    uint32_t u = (uint32_t)bits << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
  }
};

namespace aie {
enum class rounding_mode { conv_even };
inline void set_rounding(rounding_mode) {}

template <typename T, unsigned N> struct vector {
  T e[N];
  static constexpr unsigned bytes = std::is_same_v<T, int4> ? N / 2 : N * sizeof(T);
  vector() = default;
  template <typename A, typename = decltype(std::declval<A>().acc_marker())> explicit vector(const A &a) {
    for (unsigned i = 0; i < N; i++) e[i] = a.e[i];
  }
  T operator[](unsigned i) const { return e[i]; }
  void raw(uint8_t *b) const {
    if constexpr (std::is_same_v<T, int4>)
      for (unsigned i = 0; i < N / 2; i++) b[i] = (e[2 * i].v & 15) | (e[2 * i + 1].v & 15) << 4;
    else
      std::memcpy(b, e, bytes);
  }
  static vector from(const uint8_t *b) {
    vector r;
    if constexpr (std::is_same_v<T, int4>)
      for (unsigned i = 0; i < N; i++) r.e[i].v = (int8_t)((b[i / 2] >> (4 * (i & 1)) & 15) ^ 8) - 8;
    else
      std::memcpy(r.e, b, bytes);
    return r;
  }
  template <typename U> auto cast_to() const {
    constexpr unsigned M = std::is_same_v<U, int4> ? bytes * 2 : bytes / sizeof(U);
    uint8_t b[bytes];
    raw(b);
    return vector<U, M>::from(b);
  }
  template <unsigned M> vector<T, M> extract(unsigned i) const {
    vector<T, M> r;
    for (unsigned j = 0; j < M; j++) r.e[j] = e[i * M + j];
    return r;
  }
};

template <typename Tag, unsigned N> struct accum;
template <unsigned N> struct accum<accfloat, N> {
  float e[N];
  void acc_marker() const {}
  accum() { for (auto &x : e) x = 0; }
  accum(const vector<float, N> &v) { from_vector(v); }
  void from_vector(const vector<float, N> &v) { for (unsigned i = 0; i < N; i++) e[i] = v.e[i]; }
  template <typename T> vector<T, N> to_vector() const {
    vector<T, N> r;
    for (unsigned i = 0; i < N; i++) r.e[i] = T(e[i]);
    return r;
  }
};
template <unsigned N> struct accum<acc32, N> {
  int64_t e[N];
  template <typename T> vector<T, N> to_vector(int = 0) const {
    vector<T, N> r;
    for (unsigned i = 0; i < N; i++) r.e[i] = (T)e[i];
    return r;
  }
};
template <unsigned N> struct mask {
  bool m[N];
  static mask from_uint32(uint32_t w) {
    mask r;
    for (unsigned i = 0; i < N; i++) r.m[i] = w >> i & 1;
    return r;
  }
  uint32_t to_uint32() const {
    uint32_t w = 0;
    for (unsigned i = 0; i < N; i++) w |= (uint32_t)m[i] << i;
    return w;
  }
  mask operator&(const mask &o) const {
    mask r;
    for (unsigned i = 0; i < N; i++) r.m[i] = m[i] && o.m[i];
    return r;
  }
};

template <typename T, unsigned N> auto zeros() {
  if constexpr (std::is_same_v<T, acc32> || std::is_same_v<T, accfloat>) return accum<T, N>{};
  else { vector<T, N> r; std::memset(r.e, 0, sizeof r.e); return r; }
}
template <typename T, unsigned N> vector<T, N> broadcast(T x) {
  vector<T, N> r;
  for (auto &y : r.e) y = x;
  return r;
}
inline void aligned(const void *p, size_t n) { // the core drops the low address bits instead of failing
  if ((uintptr_t)p % (n < 32 ? n : 32)) std::abort();
}
template <unsigned N, typename T> vector<T, N> load_v(const T *p) {
  vector<T, N> r;
  aligned(p, sizeof r.e);
  std::memcpy(r.e, p, sizeof r.e);
  return r;
}
template <typename T, unsigned N> void store_v(T *p, const vector<T, N> &v) {
  aligned(p, sizeof v.e);
  std::memcpy(p, v.e, sizeof v.e);
}

#define EMU_BIN(name, op)                                                                                              \
  template <typename T, unsigned N> vector<T, N> name(const vector<T, N> &a, const vector<T, N> &b) {                  \
    vector<T, N> r;                                                                                                    \
    for (unsigned i = 0; i < N; i++)                                                                                   \
      if constexpr (std::is_same_v<T, float>) r.e[i] = a.e[i] op b.e[i];                                               \
      else r.e[i] = (T)((int64_t)a.e[i] op (int64_t)b.e[i]);                                                           \
    return r;                                                                                                          \
  }                                                                                                                    \
  template <unsigned N> accum<accfloat, N> name(const accum<accfloat, N> &a, const accum<accfloat, N> &b) {            \
    accum<accfloat, N> r;                                                                                              \
    for (unsigned i = 0; i < N; i++) r.e[i] = a.e[i] op b.e[i];                                                        \
    return r;                                                                                                          \
  }
EMU_BIN(add, +)
EMU_BIN(sub, -)
#undef EMU_BIN

template <unsigned N> accum<accfloat, N> mac(const accum<accfloat, N> &c, const vector<bfloat16, N> &a, const vector<bfloat16, N> &b) {
  accum<accfloat, N> r;
  for (unsigned i = 0; i < N; i++) r.e[i] = (float)(c.e[i] + (double)(float)a.e[i] * (float)b.e[i]);
  return r;
}
template <unsigned N> accum<accfloat, N> msc(const accum<accfloat, N> &c, const vector<bfloat16, N> &a, const vector<bfloat16, N> &b) {
  accum<accfloat, N> r;
  for (unsigned i = 0; i < N; i++) r.e[i] = (float)(c.e[i] - (double)(float)a.e[i] * (float)b.e[i]);
  return r;
}
template <unsigned N> accum<accfloat, N> mul(const vector<bfloat16, N> &a, const vector<bfloat16, N> &b) {
  return mac(accum<accfloat, N>(), a, b);
}
template <unsigned N> accum<acc32, N> mul(const vector<int32_t, N> &a, int32_t b) {
  accum<acc32, N> r;
  for (unsigned i = 0; i < N; i++) r.e[i] = (int64_t)a.e[i] * b;
  return r;
}
template <typename T, unsigned N> mask<N> gt(const vector<T, N> &a, const vector<T, N> &b) {
  mask<N> r;
  for (unsigned i = 0; i < N; i++) r.m[i] = a.e[i] > b.e[i];
  return r;
}
template <typename T, unsigned N> vector<T, N> select(const vector<T, N> &a, const vector<T, N> &b, const mask<N> &m) {
  vector<T, N> r;
  for (unsigned i = 0; i < N; i++) r.e[i] = m.m[i] ? b.e[i] : a.e[i];
  return r;
}
template <unsigned N> vector<int32_t, N> bit_and(int32_t s, const vector<int32_t, N> &a) {
  vector<int32_t, N> r;
  for (unsigned i = 0; i < N; i++) r.e[i] = a.e[i] & s;
  return r;
}
template <typename T, unsigned N> T reduce_max(const vector<T, N> &a) {
  T m = a.e[0];
  for (T x : a.e) m = x > m ? x : m;
  return m;
}
template <unsigned N> float reduce_add(vector<float, N> a) {
  for (unsigned n = N / 2; n; n /= 2)
    for (unsigned i = 0; i < n; i++) a.e[i] += a.e[i + n];
  return a.e[0];
}
template <typename T, unsigned N> vector<T, N> bit_and(const vector<T, N> &a, const vector<T, N> &b) {
  vector<T, N> r;
  for (unsigned i = 0; i < N; i++) r.e[i] = a.e[i] & b.e[i];
  return r;
}
template <typename T, unsigned N> vector<T, 2 * N> concat(const vector<T, N> &a, const vector<T, N> &b) {
  vector<T, 2 * N> r;
  for (unsigned i = 0; i < N; i++) r.e[i] = a.e[i], r.e[N + i] = b.e[i];
  return r;
}
template <typename T, unsigned N> std::pair<vector<T, N>, vector<T, N>> split(const vector<T, 2 * N> &z) {
  return {z.template extract<N>(0), z.template extract<N>(1)};
}
template <typename T, unsigned N> auto interleave_zip(const vector<T, N> &a, const vector<T, N> &b, unsigned c) {
  vector<T, 2 * N> z;
  for (unsigned i = 0; i < N; i++) z.e[i / c * 2 * c + i % c] = a.e[i], z.e[i / c * 2 * c + c + i % c] = b.e[i];
  return split<T, N>(z);
}
template <typename T, unsigned N> auto interleave_unzip(const vector<T, N> &a, const vector<T, N> &b, unsigned c) {
  const auto s = concat(a, b);
  vector<T, 2 * N> z;
  for (unsigned i = 0; i < 2 * N; i++) z.e[(i / c % 2) * N + i / (2 * c) * c + i % c] = s.e[i];
  return split<T, N>(z);
}

template <unsigned M, unsigned K, unsigned N, typename A, typename B> struct mmul {
  accum<acc32, M * N> d;
  mmul(const accum<acc32, M * N> &a) : d(a) {}
  void mac(const vector<A, M * K> &a, const vector<B, K * N> &b) {
    for (unsigned m = 0; m < M; m++)
      for (unsigned k = 0; k < K; k++)
        for (unsigned n = 0; n < N; n++) d.e[m * N + n] += a.e[m * K + k] * b.e[k * N + n].v;
  }
  template <typename T> vector<T, M * N> to_vector(int = 0) const { return d.template to_vector<T>(); }
};
} // namespace aie

typedef aie::vector<bfloat16, 16> v16bfloat16;
typedef aie::vector<bfloat16, 32> v32bfloat16;
typedef aie::vector<float, 16> v16float;
typedef aie::accum<accfloat, 16> v16accfloat;

inline v16bfloat16 to_v16bfloat16(const v16accfloat &a) { return a.to_vector<bfloat16>(); }
inline v16accfloat ups_to_v16accfloat(const v16bfloat16 &a) {
  v16accfloat r;
  for (int i = 0; i < 16; i++) r.e[i] = a.e[i];
  return r;
}
inline v16accfloat broadcast_to_v16accfloat(float f) { return v16accfloat(aie::broadcast<float, 16>(f)); }
inline v32bfloat16 broadcast_to_v32bfloat16(bfloat16 b) { return aie::broadcast<bfloat16, 32>(b); }
inline v32bfloat16 broadcast_one_to_v32bfloat16() { return aie::broadcast<bfloat16, 32>(1.0f); }
inline v16bfloat16 extract_v16bfloat16(const v32bfloat16 &v, int i) { return v.extract<16>(i); }
inline v16accfloat emu_mac2(const v32bfloat16 &a, const v32bfloat16 &b, const v16accfloat &c, double s) {
  v16accfloat r;
  for (int i = 0; i < 16; i++)
    r.e[i] = (float)(c.e[i] + s * ((double)(float)a.e[i] * (float)b.e[i] + (double)(float)a.e[i + 16] * (float)b.e[i + 16]));
  return r;
}
inline v16accfloat mac_elem_16_2(const v32bfloat16 &a, const v32bfloat16 &b, const v16accfloat &c) { return emu_mac2(a, b, c, 1); }
inline v16accfloat msc_elem_16_2(const v32bfloat16 &a, const v32bfloat16 &b, const v16accfloat &c) { return emu_mac2(a, b, c, -1); }
inline v16accfloat mul_elem_16_2(const v32bfloat16 &a, const v32bfloat16 &b) { return emu_mac2(a, b, v16accfloat(), 1); }
