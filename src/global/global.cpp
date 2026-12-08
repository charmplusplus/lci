// Copyright (c) 2025-2026 The LCI Project Authors
// SPDX-License-Identifier: NCSA

#include "lci_internal.hpp"
#include <unistd.h>
#include <signal.h>

namespace lci
{
const char* DEFAULT_NAME = "unnamed";
bool g_is_active = false;
int g_rank_me = -1, g_rank_n = -1;
allocator_default_t g_allocator_default;
// TODO: make the default runtime a thread_local stack
// and let users to switch runtime via function calls
// instead of optional arguments
runtime_t g_default_runtime;

namespace internal_config
{
bool enable_bootstrap_lci = true;
}  // namespace internal_config

void init_global_attr();
namespace
{
std::atomic<int> global_ini_counter(0);

bool is_backend_available(const std::string& backend)
{
  bool ret = false;
  if (backend == "ofi" || backend == "OFI") {
#ifdef LCI_BACKEND_ENABLE_OFI
    ret = ofi_net_context_impl_t::check_availability();
#else
    ret = false;
#endif
  } else if (backend == "ibv" || backend == "IBV") {
#ifdef LCI_BACKEND_ENABLE_IBV
    ret = ibv_net_context_impl_t::check_availability();
#else
    ret = false;
#endif
  }
  LCI_Log(LOG_INFO, "global", "backend %s availability: %d\n", backend.c_str(),
          ret);
  return ret;
}

void global_config_initialize()
{
  init_global_attr();
  // backend
  std::string default_backend;
  const char* env = getenv("LCI_ATTR_BACKEND");
  if (env) {
    default_backend = env;
    if (!is_backend_available(default_backend)) {
      LCI_Assert(false,
                 "The specified network backend %s is not available! Please "
                 "check your LCI_ATTR_BACKEND setting and your system "
                 "configuration.\n",
                 default_backend.c_str());
    }
  } else {
    // parse LCI_NETWORK_BACKENDS_ENABLED and use the first available entry as
    // the default
    std::vector<std::string> backends;
    // parse LCI_NETWORK_BACKENDS_ENABLED
    std::string s(LCI_NETWORK_BACKENDS_ENABLED);
    size_t start = 0;
    std::string::size_type pos = s.find(';');
    while (pos != std::string::npos) {
      backends.push_back(s.substr(start, pos - start));
      start = pos + 1;
      pos = s.find(';', start);
    }
    backends.push_back(s.substr(start));
    // Check availability
    for (const auto& backend : backends) {
      if (is_backend_available(backend)) {
        default_backend = backend;
        break;
      }
    }
    if (default_backend.empty()) {
      LCI_Assert(false,
                 "No available network backend found! Please check your "
                 "LCI_NETWORK_BACKENDS setting and your system "
                 "configuration.\n");
    }
  }
  if (default_backend == "ofi" || default_backend == "OFI") {
    g_default_attr.backend = attr_backend_t::ofi;
  } else if (default_backend == "ibv" || default_backend == "IBV") {
    g_default_attr.backend = attr_backend_t::ibv;
  } else if (default_backend == "ucx" || default_backend == "UCX") {
    g_default_attr.backend = attr_backend_t::ucx;
  } else {
    LCI_Assert(false, "Unknown backend: %s\n", default_backend.c_str());
  }
  {
    // default value
    g_default_attr.ofi_lock_mode = 0;
    // if users explicitly set the value
    char* p = getenv("LCI_NET_LOCK_MODE");
    if (p) {
      LCT_dict_str_int_t dict[] = {
          {"none", 0},
          {"send", LCI_NET_TRYLOCK_SEND},
          {"recv", LCI_NET_TRYLOCK_RECV},
          {"poll", LCI_NET_TRYLOCK_POLL},
          {"mr", LCI_NET_LOCK_MR},
          {"all", LCI_NET_LOCK_ALL},
      };
      g_default_attr.ofi_lock_mode =
          LCT_parse_arg(dict, sizeof(dict) / sizeof(dict[0]), p, ",");
    }
    LCI_Assert(g_default_attr.ofi_lock_mode < LCI_NET_TRYLOCK_MAX,
               "Unexpected LCI_NET_LOCK_MODE %d", g_default_attr.ofi_lock_mode);
    LCI_Log(LOG_INFO, "env", "set LCI_NET_LOCK_MODE to be %d\n",
            g_default_attr.ofi_lock_mode);
  }
  internal_config::enable_bootstrap_lci = get_env_or(
      "LCI_ENABLE_BOOTSTRAP_LCI", internal_config::enable_bootstrap_lci);
}
}  // namespace

void global_initialize()
{
  if (global_ini_counter++ > 0) return;

  char* p = getenv("LCI_INIT_ATTACH_DEBUGGER");
  if (p && *p != '\0' && *p != '0') {
    volatile int i = 1;
    fprintf(stderr, "PID %d is waiting to be attached\n", getpid());
    if (std::string(p) == "sigstop") {
      fprintf(stderr, "kill -CONT to resume\n");
      raise(SIGSTOP);
    } else {
      fprintf(stderr, "set var i to 0 to resume\n");
      while (i) continue;
    }
  }
  LCT_init();
  log_initialize();
  // Initialize PMI.
  bootstrap::initialize();
  g_rank_me = bootstrap::get_rank_me();
  g_rank_n = bootstrap::get_rank_n();
  LCI_Assert(g_rank_n > 0, "PMI ran into an error (num_proc=%d)\n", g_rank_n);
  LCT_set_rank(g_rank_me);
  // Initialize global configuration.
  global_config_initialize();
  pcounter_init();
#if defined(LCI_USE_CUDA) || defined(LCI_USE_HIP)
  accelerator::initialize();
#endif  // LCI_USE_CUDA || LCI_USE_HIP
  g_is_active = true;
}

void global_finalize()
{
  if (--global_ini_counter > 0) return;

  g_is_active = false;
#if defined(LCI_USE_CUDA) || defined(LCI_USE_HIP)
  accelerator::finalize();
#endif  // LCI_USE_CUDA || LCI_USE_HIP
  pcounter_fina();
  bootstrap::finalize();
  log_finalize();
  LCT_fina();
  g_rank_me = -1;
  g_rank_n = -1;
}

int get_rank_me() { return g_rank_me; }

int get_rank_n() { return g_rank_n; }

namespace
{
device_t resolve_device(device_t device)
{
  if (!device.is_empty()) return device;
  LCI_Assert(!g_default_runtime.is_empty(),
             "no device given and no runtime to take a default from\n");
  device_t ret = g_default_runtime.p_impl->default_device;
  LCI_Assert(!ret.is_empty(),
             "no device given and the runtime has no default device\n");
  return ret;
}
}  // namespace

bool supports_reconfigure_peers(device_t device)
{
  return resolve_device(device).p_impl->supports_reconfigure_peers();
}

std::vector<char> get_endpoint_address(device_t device)
{
  device_impl_t* p_device = resolve_device(device).p_impl;
  if (!p_device->supports_reconfigure_peers()) return {};
  return p_device->get_endpoint_address_impl();
}

void set_rank_info(int new_rank_me, int new_rank_n)
{
  LCI_Assert(new_rank_n > 0, "membership change to an empty job\n");
  LCI_Assert(new_rank_me >= 0 && new_rank_me < new_rank_n,
             "new rank %d is not within the new membership of %d\n",
             new_rank_me, new_rank_n);
  g_rank_me = new_rank_me;
  g_rank_n = new_rank_n;
  LCT_set_rank(g_rank_me);
}

bool reconfigure_peers(const std::vector<std::vector<char>>& peer_addrs,
                       int new_rank_me, device_t device)
{
  // Refuse before touching anything, so a caller that did not ask first can
  // still fall back (for example, to a restart) with the job as it was.
  device = resolve_device(device);
  device_impl_t* p_device = device.p_impl;
  if (!p_device->supports_reconfigure_peers()) {
    LCI_Log(LOG_INFO, "network",
            "Device %d does not support membership change; refused\n",
            device.get_attr_uid());
    return false;
  }
  for (size_t i = 0; i < peer_addrs.size(); ++i) {
    LCI_Assert(!peer_addrs[i].empty(), "peer %lu has an empty address\n", i);
  }

  // The rank the rest of LCI reads changes before the backend rebuilds its
  // table, so everything the rebuild touches sees the new identity. With
  // several devices the caller sets it once through set_rank_info and then
  // reconfigures each device; doing it here as well is harmless and keeps the
  // single-device case a one-liner.
  set_rank_info(new_rank_me, static_cast<int>(peer_addrs.size()));

  // Collectives are matched by a sequence number that every rank advances
  // independently, so they only line up while all ranks have run the same
  // number of them. A rank that has just joined has run none and the ones
  // already running have run many, so the next collective would never match.
  // The membership change is the one moment when nothing is in flight, which
  // makes it the place to put them back in step.
  g_sequence_number.store(0, std::memory_order_relaxed);

  p_device->reconfigure_peers(peer_addrs, new_rank_me);
  return true;
}

global_attr_t get_g_default_attr() { return g_default_attr; }

void set_g_default_attr(const global_attr_t& attr) { g_default_attr = attr; }

}  // namespace lci
