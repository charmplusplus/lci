// Copyright (c) 2025 The LCI Project Authors
// SPDX-License-Identifier: NCSA

#ifndef LCI_GPU_UTIL_GPU_HPP
#define LCI_GPU_UTIL_GPU_HPP

namespace lci
{
namespace accelerator
{
enum class buffer_type_t {
  HOST,
  DEVICE,
};

struct buffer_attr_t {
  int device;
  buffer_type_t type;
};

void initialize();
void finalize();
buffer_attr_t get_buffer_attr(const void* ptr);

int get_dmabuf_fd(const void* ptr, size_t size, uint64_t* offset);

// Copies between device and host memory, for the host-staging path taken when
// the network provider cannot register device memory: the payload has to be
// moved into (or out of) a host buffer the provider will accept.
//
// The synchronous forms are used where the caller has no way to defer, most
// notably when staging the source of a one-sided read (see register_memory in
// the OFI backend).
void memcpy_d2h(void* dst, const void* src, size_t size);
void memcpy_h2d(void* dst, const void* src, size_t size);

// Asynchronous staging. A copy is started on a stream private to LCI and
// returns a handle; the caller polls the handle and only completes the
// operation once it reports done. This keeps PCIe transfers off the progress
// engine's critical path, which is the whole point of not blocking in it.
//
// Handles come from a fixed pool. stage_start_* returns nullptr when the pool
// is exhausted, and the caller is expected to fall back to the synchronous
// copy rather than fail: running slowly beats not running.
using stage_handle_t = void*;

void staging_initialize();
void staging_finalize();
stage_handle_t stage_start_d2h(void* dst, const void* src, size_t size);
stage_handle_t stage_start_h2d(void* dst, const void* src, size_t size);
// True once the copy behind the handle has completed. Does not block.
bool stage_query(stage_handle_t handle);
// Returns the handle to the pool. Only call after stage_query has said true.
void stage_release(stage_handle_t handle);

}  // namespace accelerator
}  // namespace lci

#endif  // LCI_GPU_UTIL_GPU_HPP