//------------------------------------------------------------------------------
//
// Useful short aliases for SYCL stuff
//
//------------------------------------------------------------------------------
//
// This file is licensed after LGPL v3
// Look at: https://www.gnu.org/licenses/lgpl-3.0.en.html for details
//
//------------------------------------------------------------------------------

#pragma once

#include <optional>
#include <utility>

#include <sycl/sycl.hpp>

// access modes
constexpr auto sycl_read = sycl::access::mode::read;
constexpr auto sycl_write = sycl::access::mode::write;
constexpr auto sycl_read_write = sycl::access::mode::read_write;
constexpr auto sycl_atomic = sycl::access::mode::atomic;

// targets for accessors
constexpr auto sycl_global = sycl::access::target::device;
constexpr auto sycl_constant = sycl::access::target::device;
constexpr auto sycl_image = sycl::access::target::image;

// fences
constexpr auto sycl_local_fence = sycl::access::fence_space::local_space;
constexpr auto sycl_global_fence = sycl::access::fence_space::global_space;

// kernel bundle type aliases
using IBundleTy = sycl::kernel_bundle<sycl::bundle_state::input>;
using OBundleTy = sycl::kernel_bundle<sycl::bundle_state::object>;
using EBundleTy = sycl::kernel_bundle<sycl::bundle_state::executable>;

// AOT implementations are not required to expose a kernel in input state.
// Prefer an explicitly built bundle when it is available, otherwise let the
// command-group handler apply specialization constants to its executable image.
template <typename KernelName, typename ConfigureBundleT>
std::optional<EBundleTy>
try_build_specialized_bundle(sycl::queue &Queue,
                             ConfigureBundleT &&ConfigureBundle) {
  const auto &Context = Queue.get_context();
  const auto Device = Queue.get_device();
  const auto KernelId = sycl::get_kernel_id<KernelName>();

  if (!Device.has(sycl::aspect::online_compiler) ||
      !sycl::has_kernel_bundle<sycl::bundle_state::input>(
          Context, {Device}, {KernelId}))
    return std::nullopt;

  auto Input = sycl::get_kernel_bundle<sycl::bundle_state::input>(
      Context, {Device}, {KernelId});
  if (!Input.has_kernel(KernelId))
    return std::nullopt;

  std::forward<ConfigureBundleT>(ConfigureBundle)(Input);
  auto Executable = sycl::build(Input);
  if (!Executable.has_kernel(KernelId))
    return std::nullopt;
  return Executable;
}

// buffer property aliases
constexpr auto host_ptr = sycl::property::buffer::use_host_ptr{};

// event and profiling aliases
using EvtStart = sycl::info::event_profiling::command_start;
using EvtEnd = sycl::info::event_profiling::command_end;
using EvtStatus = sycl::info::event::command_execution_status;
constexpr auto EvtComplete = sycl::info::event_command_status::complete;

#ifdef _WIN32
// For some reasons, no sycl::atomic_ref in OneAPI Windows release
// Yet it exists in SYCL 2020
// So welcome another hack.
namespace sycl {
template <typename T, memory_order DefaultOrder, memory_scope DefaultScope,
          access::address_space AddressSpace>
using atomic_ref =
    ext::oneapi::atomic_ref<T, DefaultOrder, DefaultScope, AddressSpace>;
}
#endif

// global and local atomic references
template <typename T>
using global_atomic_ref =
    sycl::atomic_ref<T, sycl::memory_order::relaxed, sycl::memory_scope::system,
                     sycl::access::address_space::global_space>;

template <typename T>
using local_atomic_ref =
    sycl::atomic_ref<T, sycl::memory_order::relaxed,
                     sycl::memory_scope::work_group,
                     sycl::access::address_space::local_space>;

// convenient namspaces
namespace esimd = sycl::ext::intel::esimd;
namespace info = sycl::info;
