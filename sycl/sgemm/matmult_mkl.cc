//------------------------------------------------------------------------------
//
// Matrix multiplication with MKL library (SYCL vs serial CPU)
//
// Macros to control things:
// -DMKLTRANS -- use transposed matrix
//
//------------------------------------------------------------------------------
//
// This file is licensed after LGPL v3
// Look at: https://www.gnu.org/licenses/lgpl-3.0.en.html for details
//
//------------------------------------------------------------------------------

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <new>
#include <vector>

#include <sycl/sycl.hpp>
#include <oneapi/mkl/blas.hpp>

#include "sgemm_testers.hpp"

using ConfigTy = sycltesters::sgemm::Config;

template <typename T>
class MatrixMultMKLShared : public sycltesters::MatrixMult<T> {
  using sycltesters::MatrixMult<T>::Queue;

public:
  MatrixMultMKLShared(sycl::queue &DeviceQueue, ConfigTy)
      : sycltesters::MatrixMult<T>(DeviceQueue) {}

  sycltesters::EvtRet_t operator()(const T *Aptr, const T *Bptr, T *Cptr,
                                   size_t AX, size_t AY, size_t BY) override {
    assert(Aptr != nullptr && Bptr != nullptr && Cptr != nullptr);
    sycltesters::EvtVec_t ProfInfo;
    auto &DeviceQueue = Queue();

    // C = alpha * op(A) * op(B)  + beta * C
    constexpr T Alpha = 1.0;
    constexpr T Beta = 0.0;

    oneapi::mkl::transpose TransA = oneapi::mkl::transpose::nontrans;
    oneapi::mkl::transpose TransB = oneapi::mkl::transpose::nontrans;

    auto *A = sycl::malloc_shared<T>(AX * AY, DeviceQueue);
    auto *B = sycl::malloc_shared<T>(AY * BY, DeviceQueue);
    auto *C = sycl::malloc_shared<T>(AX * BY, DeviceQueue);
    if (A == nullptr || B == nullptr || C == nullptr) {
      sycl::free(A, DeviceQueue);
      sycl::free(B, DeviceQueue);
      sycl::free(C, DeviceQueue);
      throw std::bad_alloc{};
    }

    std::copy(Aptr, Aptr + AX * AY, A);
#if !MKLTRANS
    std::copy(Bptr, Bptr + AY * BY, B);
#else
    TransB = oneapi::mkl::transpose::trans;
    for (int i = 0; i < AY; ++i)
      for (int j = 0; j < BY; ++j)
        B[j * AY + i] = Bptr[i * BY + j];
#endif
    std::fill(C, C + AX * BY, T{});

    const std::int64_t M = static_cast<std::int64_t>(AX);
    const std::int64_t N = static_cast<std::int64_t>(BY);
    const std::int64_t K = static_cast<std::int64_t>(AY);
    const std::int64_t Ldb = TransB == oneapi::mkl::transpose::nontrans ? N : K;
    auto Evt = oneapi::mkl::blas::row_major::gemm(
        DeviceQueue, TransA, TransB, M, N, K, Alpha, A, K, B, Ldb, Beta, C,
        N, {});

    ProfInfo.push_back(Evt);
    Evt.wait_and_throw();

    // copy back
    std::copy(C, C + AX * BY, Cptr);
    sycl::free(A, DeviceQueue);
    sycl::free(B, DeviceQueue);
    sycl::free(C, DeviceQueue);
    return ProfInfo;
  }
};

int main(int argc, char **argv) {
  sycltesters::test_sequence<MatrixMultMKLShared<float>>(argc, argv);
}
