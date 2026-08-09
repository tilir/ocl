//------------------------------------------------------------------------------
// Queue-free reference implementations used by benchmarks and unit tests.
//------------------------------------------------------------------------------

#pragma once

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <numeric>
#include <type_traits>
#include <vector>

namespace host_reference {

template <typename T>
void vector_add(const T *a, const T *b, T *result, std::size_t size) {
  assert(a != nullptr && b != nullptr && result != nullptr);
  std::transform(a, a + size, b, result,
                 [](const T &lhs, const T &rhs) { return lhs + rhs; });
}

template <typename T>
void matrix_multiply(const T *a, const T *b, T *result, std::size_t rows_a,
                     std::size_t columns_a, std::size_t columns_b) {
  assert(a != nullptr && b != nullptr && result != nullptr);
  for (std::size_t row = 0; row < rows_a; ++row) {
    for (std::size_t column = 0; column < columns_b; ++column) {
      T sum{};
      for (std::size_t k = 0; k < columns_a; ++k)
        sum += a[row * columns_a + k] * b[k * columns_b + column];
      result[row * columns_b + column] = sum;
    }
  }
}

template <typename T>
void matrix_multiply_transposed(const T *a, const T *b, T *result,
                                std::size_t rows_a, std::size_t columns_a,
                                std::size_t columns_b) {
  assert(a != nullptr && b != nullptr && result != nullptr);
  std::vector<T> transposed_b(columns_b * columns_a);
  for (std::size_t row = 0; row < columns_a; ++row)
    for (std::size_t column = 0; column < columns_b; ++column)
      transposed_b[column * columns_a + row] = b[row * columns_b + column];

  for (std::size_t row = 0; row < rows_a; ++row) {
    for (std::size_t column = 0; column < columns_b; ++column) {
      T sum{};
      for (std::size_t k = 0; k < columns_a; ++k)
        sum += a[row * columns_a + k] *
               transposed_b[column * columns_a + k];
      result[row * columns_b + column] = sum;
    }
  }
}

template <typename T>
void histogram(const T *data, T *bins, std::size_t data_size,
               std::size_t bin_count) {
  assert(data != nullptr && bins != nullptr);
  for (std::size_t i = 0; i < data_size; ++i) {
    if constexpr (std::is_signed_v<T>)
      assert(data[i] >= 0);
    assert(static_cast<std::size_t>(data[i]) < bin_count);
    ++bins[data[i]];
  }
}

template <typename T> T reduce(const T *data, std::size_t size) {
  assert(data != nullptr || size == 0);
  if (size == 0)
    return T{};
  return std::accumulate(data, data + size, T{});
}

template <typename T> void sort(T *data, std::size_t size) {
  assert(data != nullptr || size == 0);
  if (size == 0)
    return;
  std::sort(data, data + size);
}

} // namespace host_reference
