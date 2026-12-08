# Copyright (c) 2026 The LCI Project Authors
# SPDX-License-Identifier: NCSA

add_lci_tests(
  TESTS
  reconfigure_peers.cpp
  LABELS
  reconfigure
  COMMANDS
  "${LCI_USE_CTEST_LAUNCHER} -n 3 ${LCI_USE_CTEST_ARGS} [TARGET]"
  INCLUDES
  ${PROJECT_SOURCE_DIR}/tests/unit/include
  DEPENDENCIES
  gtest)
