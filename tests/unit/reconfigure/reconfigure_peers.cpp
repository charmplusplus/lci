// Copyright (c) 2026 The LCI Project Authors
// SPDX-License-Identifier: NCSA

// Membership change on a live device (lci::reconfigure_peers), with 3
// processes:
//   phase 0: the launch membership {0, 1, 2};
//   phase 1: process 1 dropped, so launch rank 2 becomes rank 1 (an interior
//            renumbering) and process 1 sits out;
//   phase 2: process 1 reinserted at the end, as rank 2.
// In each phase every member sends active messages and tagged sends of an
// inject-sized, an eager and a rendezvous-sized message to every member
// (itself included), and checks the source rank of everything it receives,
// both as LCI reports it and as the sender wrote it into the payload. Phase 2
// also runs a collective after the survivors ran one in phase 1 without
// process 1, which only completes if reconfigure_peers put the collective
// sequence numbers back in step.
//
// Processes synchronize out of band through the PMI barrier, which spans the
// launch membership whatever LCI's current one is.

#include <gtest/gtest.h>
#include <algorithm>
#include <chrono>
#include <cstring>
#include <string>
#include <vector>
#include "lci.hpp"
#include "lct.h"

namespace
{
constexpr auto kPhaseTimeout = std::chrono::seconds(30);
constexpr int kNsizes = 3;

struct header_t {
  int32_t sender_rank;         // the sender's rank in the current membership
  int32_t sender_launch_rank;  // the sender's rank at launch
  uint32_t phase;
  uint32_t size;
};

std::vector<size_t> message_sizes()
{
  // inject (<= 64 bytes by default), eager buffer copy, rendezvous
  return {sizeof(header_t), 1024, 2 * lci::get_max_bcopy_size()};
}

char pattern_byte(int phase, int sender_rank)
{
  return static_cast<char>('a' + phase * 8 + sender_rank);
}

void fill_message(std::vector<char>& buf, int phase, int rank, int launch_rank)
{
  header_t header{rank, launch_rank, static_cast<uint32_t>(phase),
                  static_cast<uint32_t>(buf.size())};
  memset(buf.data(), pattern_byte(phase, rank), buf.size());
  memcpy(buf.data(), &header, sizeof(header));
}

// Check one received message against the rank LCI reported for it and, for a
// tagged receive, the rank it was posted for.
void check_message(const void* data, size_t size, size_t expected_size,
                   int reported_rank, int expected_rank, int phase,
                   const std::vector<int>& launch_of)
{
  ASSERT_EQ(size, expected_size);
  ASSERT_GE(reported_rank, 0);
  ASSERT_LT(reported_rank, static_cast<int>(launch_of.size()));
  ASSERT_EQ(reported_rank, expected_rank)
      << "LCI reported the wrong source rank in phase " << phase;
  header_t header;
  memcpy(&header, data, sizeof(header));
  ASSERT_EQ(header.phase, static_cast<uint32_t>(phase));
  ASSERT_EQ(header.size, static_cast<uint32_t>(size));
  ASSERT_EQ(header.sender_rank, reported_rank)
      << "the sender's own rank disagrees with the reported source rank";
  ASSERT_EQ(header.sender_launch_rank, launch_of[reported_rank])
      << "rank " << reported_rank << " is the wrong process in phase " << phase;
  const char* bytes = static_cast<const char*>(data);
  const char expected = pattern_byte(phase, reported_rank);
  for (size_t i = sizeof(header); i < size; ++i) {
    ASSERT_EQ(bytes[i], expected) << "payload byte " << i;
  }
}

// Every member sends every message size to every member, as an active message
// and as a tagged send, and receives them all. launch_of[r] is the launch rank
// of the process that is rank r in the current membership.
void exchange(int phase, const std::vector<int>& launch_of, int my_launch_rank,
              lci::rcomp_t rcomp, lci::comp_t am_cq)
{
  const int rank = lci::get_rank_me();
  const int nranks = lci::get_rank_n();
  ASSERT_EQ(nranks, static_cast<int>(launch_of.size()));
  ASSERT_EQ(launch_of[rank], my_launch_rank);
  const std::vector<size_t> sizes = message_sizes();

  lci::comp_t send_cq = lci::alloc_cq();
  lci::comp_t recv_cq = lci::alloc_cq();
  // [peer][size index]
  std::vector<std::vector<std::vector<char>>> am_bufs(nranks),
      send_bufs(nranks), recv_bufs(nranks);
  std::vector<std::vector<int>> am_got(nranks, std::vector<int>(kNsizes, 0));
  std::vector<std::vector<int>> recv_got(nranks, std::vector<int>(kNsizes, 0));
  int pending_local = 0;  // posted sends and AMs not yet completed locally
  int nrecv_left = nranks * kNsizes;
  int nam_left = nranks * kNsizes;

  auto handle_recv = [&](const lci::status_t& status) {
    // Find which posted buffer completed: it fixes the expected source.
    for (int src = 0; src < nranks; ++src) {
      for (int k = 0; k < kNsizes; ++k) {
        if (status.buffer != recv_bufs[src][k].data()) continue;
        check_message(status.buffer, status.size, sizes[k], status.rank, src,
                      phase, launch_of);
        ++recv_got[src][k];
        --nrecv_left;
        return;
      }
    }
    FAIL() << "a tagged receive completed into an unknown buffer";
  };

  // Post the tagged receives first, one per (source, size).
  for (int src = 0; src < nranks; ++src) {
    recv_bufs[src].resize(kNsizes);
    for (int k = 0; k < kNsizes; ++k) {
      recv_bufs[src][k].assign(sizes[k], 0);
      lci::tag_t tag = phase * 16 + k;
      lci::status_t status;
      do {
        status = lci::post_recv(src, recv_bufs[src][k].data(), sizes[k], tag,
                                recv_cq);
        lci::progress();
      } while (status.is_retry());
      if (status.is_done()) {
        ASSERT_NO_FATAL_FAILURE(handle_recv(status));
      }
    }
  }
  // Every rank's receives are posted before anyone sends: the tagged sends
  // would be unexpected messages otherwise, which is also legal but not what
  // this test is after.
  LCT_pmi_barrier();

  for (int dst = 0; dst < nranks; ++dst) {
    am_bufs[dst].resize(kNsizes);
    send_bufs[dst].resize(kNsizes);
    for (int k = 0; k < kNsizes; ++k) {
      am_bufs[dst][k].resize(sizes[k]);
      fill_message(am_bufs[dst][k], phase, rank, my_launch_rank);
      send_bufs[dst][k] = am_bufs[dst][k];
      lci::status_t status;
      do {
        status =
            lci::post_am(dst, am_bufs[dst][k].data(), sizes[k], send_cq, rcomp);
        lci::progress();
      } while (status.is_retry());
      if (status.is_posted()) ++pending_local;
      lci::tag_t tag = phase * 16 + k;
      do {
        status = lci::post_send(dst, send_bufs[dst][k].data(), sizes[k], tag,
                                send_cq);
        lci::progress();
      } while (status.is_retry());
      if (status.is_posted()) ++pending_local;
    }
  }

  const auto deadline = std::chrono::steady_clock::now() + kPhaseTimeout;
  while (pending_local > 0 || nrecv_left > 0 || nam_left > 0) {
    lci::progress();
    lci::status_t status = lci::cq_pop(send_cq);
    if (status.is_done()) --pending_local;
    status = lci::cq_pop(recv_cq);
    if (status.is_done()) {
      ASSERT_NO_FATAL_FAILURE(handle_recv(status));
    }
    status = lci::cq_pop(am_cq);
    if (status.is_done()) {
      int k = 0;
      while (k < kNsizes && sizes[k] != status.size) ++k;
      ASSERT_LT(k, kNsizes)
          << "active message of unexpected size " << status.size;
      ASSERT_GE(status.rank, 0);
      ASSERT_LT(status.rank, nranks);
      // An active message carries no expected source, so the payload's own
      // record of the sender is what the reported rank is checked against.
      header_t header;
      memcpy(&header, status.buffer, sizeof(header));
      ASSERT_NO_FATAL_FAILURE(
          check_message(status.buffer, status.size, sizes[k], status.rank,
                        header.sender_rank, phase, launch_of));
      free(status.buffer);
      ++am_got[status.rank][k];
      --nam_left;
    }
    if (std::chrono::steady_clock::now() > deadline) {
      std::string missing;
      for (int r = 0; r < nranks; ++r)
        for (int k = 0; k < kNsizes; ++k) {
          if (am_got[r][k] == 0)
            missing += " am(rank " + std::to_string(r) + ", " +
                       std::to_string(sizes[k]) + " B)";
          if (recv_got[r][k] == 0)
            missing += " send(rank " + std::to_string(r) + ", " +
                       std::to_string(sizes[k]) + " B)";
        }
      FAIL() << "phase " << phase << " timed out on launch rank "
             << my_launch_rank << " (rank " << rank << "); " << pending_local
             << " local completions outstanding; missing:" << missing;
    }
  }
  for (int r = 0; r < nranks; ++r)
    for (int k = 0; k < kNsizes; ++k) {
      ASSERT_EQ(am_got[r][k], 1) << "rank " << r << " size " << sizes[k];
      ASSERT_EQ(recv_got[r][k], 1) << "rank " << r << " size " << sizes[k];
    }
  lci::free_comp(&send_cq);
  lci::free_comp(&recv_cq);
}

// Exchange variable-length blobs through LCI's allgather.
std::vector<std::vector<char>> allgather_blobs(const std::vector<char>& mine)
{
  const int nranks = lci::get_rank_n();
  uint64_t my_size = mine.size();
  std::vector<uint64_t> all_sizes(nranks);
  lci::allgather(&my_size, all_sizes.data(), sizeof(my_size));
  uint64_t max_size = 0;
  for (auto s : all_sizes) max_size = std::max(max_size, s);
  std::vector<char> padded(max_size, 0);
  memcpy(padded.data(), mine.data(), mine.size());
  std::vector<char> all(max_size * nranks);
  lci::allgather(padded.data(), all.data(), max_size);
  std::vector<std::vector<char>> ret(nranks);
  for (int i = 0; i < nranks; ++i) {
    ret[i].assign(all.begin() + i * max_size,
                  all.begin() + i * max_size + all_sizes[i]);
  }
  return ret;
}
}  // namespace

TEST(RECONFIGURE, drop_interior_then_reinsert)
{
  lci::g_runtime_init();
  const int launch_rank = lci::get_rank_me();
  if (lci::get_rank_n() != 3) {
    lci::g_runtime_fina();
    GTEST_SKIP() << "needs exactly 3 processes";
  }

  if (!lci::supports_reconfigure_peers()) {
    // The refusal must leave everything as it was.
    EXPECT_TRUE(lci::get_endpoint_address().empty());
    std::vector<std::vector<char>> addrs(2, std::vector<char>(1, 0));
    EXPECT_FALSE(lci::reconfigure_peers(addrs, 0));
    EXPECT_EQ(lci::get_rank_me(), launch_rank);
    EXPECT_EQ(lci::get_rank_n(), 3);
    lci::barrier();
    lci::g_runtime_fina();
    GTEST_SKIP() << "the default device does not support membership change";
  }

  lci::comp_t am_cq = lci::alloc_cq();
  lci::rcomp_t rcomp = lci::register_rcomp(am_cq);

  std::vector<char> my_addr = lci::get_endpoint_address();
  ASSERT_FALSE(my_addr.empty());
  // addr[l] is the address of the process with launch rank l.
  std::vector<std::vector<char>> addr = allgather_blobs(my_addr);
  LCT_pmi_barrier();

  // Phase 0: the launch membership.
  ASSERT_NO_FATAL_FAILURE(exchange(0, {0, 1, 2}, launch_rank, rcomp, am_cq));
  LCT_pmi_barrier();

  // Phase 1: drop process 1. Launch rank 2 becomes rank 1.
  if (launch_rank != 1) {
    ASSERT_TRUE(
        lci::reconfigure_peers({addr[0], addr[2]}, launch_rank == 0 ? 0 : 1));
    ASSERT_EQ(lci::get_rank_n(), 2);
  }
  LCT_pmi_barrier();
  if (launch_rank != 1) {
    ASSERT_NO_FATAL_FAILURE(exchange(1, {0, 2}, launch_rank, rcomp, am_cq));
    // Advance the survivors' collective sequence number past process 1's.
    lci::barrier();
  } else {
    // exchange() has a PMI barrier between posting receives and sending;
    // process 1 still takes part in it, since the PMI spans the launch set.
    LCT_pmi_barrier();
  }
  LCT_pmi_barrier();
  if (launch_rank == 1) {
    // Nothing may have been addressed to the process that left.
    for (int i = 0; i < 1000; ++i) lci::progress();
    lci::status_t status = lci::cq_pop(am_cq);
    ASSERT_TRUE(status.is_retry())
        << "the dropped process received a message from rank " << status.rank;
  }
  LCT_pmi_barrier();

  // Phase 2: process 1 comes back as rank 2. Launch rank 2 stays rank 1.
  const int phase2_rank = launch_rank == 0 ? 0 : (launch_rank == 2 ? 1 : 2);
  ASSERT_TRUE(lci::reconfigure_peers({addr[0], addr[2], addr[1]}, phase2_rank));
  ASSERT_EQ(lci::get_rank_me(), phase2_rank);
  ASSERT_EQ(lci::get_rank_n(), 3);
  LCT_pmi_barrier();
  ASSERT_NO_FATAL_FAILURE(exchange(2, {0, 2, 1}, launch_rank, rcomp, am_cq));
  // A collective right after the change: the survivors ran one more than
  // process 1 before it, so this completes only if the sequence numbers were
  // reset.
  int32_t mine = launch_rank;
  std::vector<int32_t> launch_ranks(3, -1);
  lci::allgather(&mine, launch_ranks.data(), sizeof(mine));
  ASSERT_EQ(launch_ranks, (std::vector<int32_t>{0, 2, 1}));
  LCT_pmi_barrier();

  lci::free_comp(&am_cq);
  lci::g_runtime_fina();
}

int main(int argc, char** argv)
{
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
