#include "host_reference.hpp"

#include <gtest/gtest.h>

#include <array>
#include <vector>

TEST(VectorAdd, AddsElementWise) {
  const std::array<int, 4> a{1, -2, 3, 10};
  const std::array<int, 4> b{4, 5, -6, 2};
  std::array<int, 4> result{};

  host_reference::vector_add(a.data(), b.data(), result.data(), result.size());

  EXPECT_EQ(result, (std::array<int, 4>{5, 3, -3, 12}));
}

TEST(MatrixMultiply, HandlesRectangularMatrices) {
  // 2x3 multiplied by 3x2.
  const std::array<int, 6> a{1, 2, 3, 4, 5, 6};
  const std::array<int, 6> b{7, 8, 9, 10, 11, 12};
  const std::array<int, 4> expected{58, 64, 139, 154};
  std::array<int, 4> result{};

  host_reference::matrix_multiply(a.data(), b.data(), result.data(), 2, 3, 2);

  EXPECT_EQ(result, expected);
}

TEST(MatrixMultiply, TransposedReferenceMatchesDirectReference) {
  const std::array<float, 6> a{1, 2, 3, 4, 5, 6};
  const std::array<float, 6> b{7, 8, 9, 10, 11, 12};
  std::array<float, 4> direct{};
  std::array<float, 4> transposed{};

  host_reference::matrix_multiply(a.data(), b.data(), direct.data(), 2, 3, 2);
  host_reference::matrix_multiply_transposed(a.data(), b.data(),
                                             transposed.data(), 2, 3, 2);

  EXPECT_EQ(transposed, direct);
}

TEST(Histogram, AccumulatesIntoExistingBins) {
  const std::array<int, 7> data{0, 3, 1, 3, 3, 0, 2};
  std::array<int, 4> bins{1, 0, 0, 0};

  host_reference::histogram(data.data(), bins.data(), data.size(), bins.size());

  EXPECT_EQ(bins, (std::array<int, 4>{3, 1, 1, 3}));
}

TEST(Reduction, HandlesValuesAndEmptyInput) {
  const std::array<int, 5> data{4, -2, 7, 1, -3};

  EXPECT_EQ(host_reference::reduce(data.data(), data.size()), 7);
  EXPECT_EQ(host_reference::reduce<int>(nullptr, 0), 0);
}

TEST(Sort, OrdersValuesAndHandlesEmptyInput) {
  std::vector<int> data{5, -1, 5, 3, 0};

  host_reference::sort(data.data(), data.size());
  host_reference::sort<int>(nullptr, 0);

  EXPECT_EQ(data, (std::vector<int>{-1, 0, 3, 5, 5}));
}
