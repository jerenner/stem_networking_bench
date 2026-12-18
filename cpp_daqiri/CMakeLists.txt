# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved. SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.20)

# Set the portable default before enabling CUDA. project(... CUDA) otherwise
# initializes this variable to the compiler default (sm_75 in the NGC image),
# making the later fallback ineffective.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES "80;86;87;89;90;100;120;121")
endif()

project(stem_daqiri LANGUAGES C CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

# ---------------------------------------------------------------------------
# Capability opt-in flags. These keep the hello/link-check, TX, and RX build
# surfaces independently testable:
#
#   Hello/link check: both OFF (default)
#   TX-only:          STEM_DAQIRI_BUILD_TX=ON
#   TX+RX:            STEM_DAQIRI_BUILD_TX=ON and STEM_DAQIRI_BUILD_RX=ON
#
# The common CUDA kernels + pacing helpers are only built when at least one
# of TX/RX is enabled. The default only builds the hello/link-check binary.
# ---------------------------------------------------------------------------
option(STEM_DAQIRI_BUILD_TX "Build the STEM daqiri TX binary" OFF)
option(STEM_DAQIRI_BUILD_RX "Build the STEM daqiri RX binary" OFF)
option(STEM_DAQIRI_ENABLE_HDF5 "Enable the RX debug HDF5 writer when HDF5 is available" ON)
option(STEM_DAQIRI_REQUIRE_HDF5 "Require HDF5 support for parity-capable RX/replay builds" OFF)
option(STEM_DAQIRI_ENABLE_ZMQ "Enable the RX thinned ZeroMQ output stream" ON)
option(STEM_DAQIRI_REQUIRE_ZMQ "Require ZeroMQ support for RX builds" OFF)
# Optional triggered look-back recorder (../lookback/cpp: recorder.cu, kernels.cu, recorder.h,
# kernels.cuh, lookback.h, engine_core.h; see ../lookback/README.md). OFF by default: the receiver
# is then built without it, and a config with `lookback.enabled: true` is an error. With it ON the
# recorder still does nothing unless the receiver YAML has `lookback.enabled: true`.
option(STEM_DAQIRI_ENABLE_LOOKBACK "Build the triggered look-back recorder into the RX binary" OFF)
set(STEM_LOOKBACK_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../lookback/cpp" CACHE PATH
    "Look-back recorder sources (used when STEM_DAQIRI_ENABLE_LOOKBACK is ON)")

if(STEM_DAQIRI_REQUIRE_HDF5)
  set(STEM_DAQIRI_ENABLE_HDF5 ON CACHE BOOL "Enable HDF5 support" FORCE)
endif()

if(STEM_DAQIRI_REQUIRE_ZMQ)
  set(STEM_DAQIRI_ENABLE_ZMQ ON CACHE BOOL "Enable ZeroMQ support" FORCE)
endif()
if(STEM_DAQIRI_ENABLE_ZMQ)
  find_path(STEM_DAQIRI_ZMQ_INCLUDE_DIR zmq.h)
  find_library(STEM_DAQIRI_ZMQ_LIBRARY NAMES zmq)
  if(STEM_DAQIRI_ZMQ_INCLUDE_DIR AND STEM_DAQIRI_ZMQ_LIBRARY)
    set(STEM_DAQIRI_ZMQ_FOUND TRUE)
    message(STATUS "ZeroMQ found; stem_daqiri_rx will include thinned PUB output")
  elseif(STEM_DAQIRI_REQUIRE_ZMQ)
    message(FATAL_ERROR "ZeroMQ was required but zmq.h/libzmq were not found")
  else()
    message(WARNING "ZeroMQ not found; thinned_stream.enabled=true will be unavailable")
  endif()
endif()
if(STEM_DAQIRI_ENABLE_HDF5)
  if(STEM_DAQIRI_REQUIRE_HDF5)
    find_package(HDF5 COMPONENTS CXX REQUIRED)
  else()
    find_package(HDF5 COMPONENTS CXX QUIET)
  endif()
  if(HDF5_FOUND)
    message(STATUS "HDF5 found; stem_daqiri_rx will include the debug HDF5 writer")
  else()
    message(WARNING "HDF5 not found; stem_daqiri_rx will build with writer.noop support only")
  endif()
endif()

# ---------------------------------------------------------------------------
# Bring daqiri in as a subproject. We disable daqiri's own examples to avoid
# pulling in raw_bench_common (which we don't need) and force shared libs so
# the daqiri runtime can be loaded from /opt/daqiri/lib in the runtime image.
# ---------------------------------------------------------------------------
set(DAQIRI_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(DAQIRI_BUILD_PYTHON OFF CACHE BOOL "" FORCE)
set(BUILD_SHARED_LIBS ON CACHE BOOL "" FORCE)
if(DEFINED DAQIRI_MGR AND NOT DEFINED DAQIRI_ENGINE)
  # Older daqiri used DAQIRI_MGR; current daqiri uses DAQIRI_ENGINE.
  set(DAQIRI_ENGINE "${DAQIRI_MGR}" CACHE STRING "daqiri engine backends" FORCE)
endif()
if(NOT DEFINED DAQIRI_ENGINE)
  set(DAQIRI_ENGINE "dpdk" CACHE STRING "daqiri engine backends" FORCE)
endif()

add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../third_party/daqiri
                 ${CMAKE_CURRENT_BINARY_DIR}/_daqiri_build)

# yaml-cpp is brought in transitively by daqiri's add_subdirectory call.
if(TARGET yaml-cpp::yaml-cpp)
  set(STEM_DAQIRI_YAML_TARGET yaml-cpp::yaml-cpp)
elseif(TARGET yaml-cpp)
  set(STEM_DAQIRI_YAML_TARGET yaml-cpp)
else()
  find_package(yaml-cpp REQUIRED)
  if(TARGET yaml-cpp::yaml-cpp)
    set(STEM_DAQIRI_YAML_TARGET yaml-cpp::yaml-cpp)
  else()
    set(STEM_DAQIRI_YAML_TARGET yaml-cpp)
  endif()
endif()

# ---------------------------------------------------------------------------
# Hello/link-check binary: links against daqiri, calls daqiri_init with the
# provided config (or skips it in --self-test mode), then shutdown. Used for
# build/link/run validation. Always built.
# ---------------------------------------------------------------------------
add_executable(stem_daqiri_hello common/stem_daqiri_hello.cpp)
target_include_directories(stem_daqiri_hello PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/common
)
target_link_libraries(stem_daqiri_hello PRIVATE
  daqiri::daqiri
  ${STEM_DAQIRI_YAML_TARGET}
)

# ---------------------------------------------------------------------------
# Shared CUDA kernels + pacing helpers, only compiled when TX or RX is on.
# ---------------------------------------------------------------------------
set(STEM_DAQIRI_HAVE_COMMON_LIB FALSE)
if(STEM_DAQIRI_BUILD_TX OR STEM_DAQIRI_BUILD_RX)
  add_library(stem_daqiri_common STATIC
    common/stem_kernels.cu
    common/stem_counting.cu
    common/stem_pacing.cpp
  )
  target_include_directories(stem_daqiri_common PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/common
  )
  target_link_libraries(stem_daqiri_common PUBLIC
    CUDA::cudart
  )
  set_target_properties(stem_daqiri_common PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    CUDA_SEPARABLE_COMPILATION ON
  )
  set(STEM_DAQIRI_HAVE_COMMON_LIB TRUE)
endif()

# ---------------------------------------------------------------------------
# TX binary
# ---------------------------------------------------------------------------
if(STEM_DAQIRI_BUILD_TX)
  add_executable(stem_daqiri_tx tx/stem_tx_main.cpp)
  target_link_libraries(stem_daqiri_tx PRIVATE
    stem_daqiri_common
    daqiri::daqiri
    CUDA::cudart
    ${STEM_DAQIRI_YAML_TARGET}
  )
endif()

# ---------------------------------------------------------------------------
# RX binary
# ---------------------------------------------------------------------------
if(STEM_DAQIRI_BUILD_RX)
  add_executable(stem_daqiri_rx
    rx/stem_rx_main.cpp
    rx/stem_synthetic_source.cu
    rx/stem_synthetic_spectrum.cu
    rx/stem_aux_output.cpp
    rx/stem_counted_output.cpp
    rx/stem_control_server.cpp
    rx/stem_lookback_tap.cpp
  )
  if(STEM_DAQIRI_ENABLE_LOOKBACK)
    if(NOT EXISTS "${STEM_LOOKBACK_DIR}/recorder.cu")
      message(FATAL_ERROR "STEM_DAQIRI_ENABLE_LOOKBACK is ON but ${STEM_LOOKBACK_DIR}/recorder.cu "
                          "does not exist; set STEM_LOOKBACK_DIR to the lookback/cpp directory")
    endif()
    add_library(stem_lookback STATIC
      ${STEM_LOOKBACK_DIR}/recorder.cu
      ${STEM_LOOKBACK_DIR}/kernels.cu
    )
    target_include_directories(stem_lookback PUBLIC ${STEM_LOOKBACK_DIR})
    # No fused multiply-adds, on the GPU or in the host-side trigger engine: the recorder's
    # spectra and triggers then match its NumPy reference exactly.
    target_compile_options(stem_lookback PRIVATE
      $<$<COMPILE_LANGUAGE:CUDA>:-fmad=false -Xcompiler=-ffp-contract=off>
    )
    target_link_libraries(stem_lookback PUBLIC CUDA::cudart Threads::Threads)
    set_target_properties(stem_lookback PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_link_libraries(stem_daqiri_rx PRIVATE stem_lookback)
    target_compile_definitions(stem_daqiri_rx PRIVATE STEM_DAQIRI_HAVE_LOOKBACK=1)
    message(STATUS "Look-back recorder from ${STEM_LOOKBACK_DIR} linked into stem_daqiri_rx")
  endif()
  target_link_libraries(stem_daqiri_rx PRIVATE
    stem_daqiri_common
    daqiri::daqiri
    CUDA::cudart
    ${STEM_DAQIRI_YAML_TARGET}
  )
  if(STEM_DAQIRI_ENABLE_HDF5 AND HDF5_FOUND)
    target_compile_definitions(stem_daqiri_rx PRIVATE STEM_DAQIRI_HAVE_HDF5=1)
    target_include_directories(stem_daqiri_rx PRIVATE ${HDF5_INCLUDE_DIRS})
    target_link_libraries(stem_daqiri_rx PRIVATE ${HDF5_CXX_LIBRARIES})
  endif()
  if(STEM_DAQIRI_ENABLE_ZMQ AND STEM_DAQIRI_ZMQ_FOUND)
    target_compile_definitions(stem_daqiri_rx PRIVATE STEM_DAQIRI_HAVE_ZMQ=1)
    target_include_directories(stem_daqiri_rx PRIVATE
      ${STEM_DAQIRI_ZMQ_INCLUDE_DIR}
    )
    target_link_libraries(stem_daqiri_rx PRIVATE ${STEM_DAQIRI_ZMQ_LIBRARY})

    add_executable(stem_daqiri_supervisor
      supervisor/stem_supervisor_main.cpp
      rx/stem_control_server.cpp
    )
    target_compile_definitions(stem_daqiri_supervisor PRIVATE
      STEM_DAQIRI_HAVE_ZMQ=1
    )
    target_include_directories(stem_daqiri_supervisor PRIVATE
      ${STEM_DAQIRI_ZMQ_INCLUDE_DIR}
      ${CMAKE_CURRENT_SOURCE_DIR}/rx
    )
    target_link_libraries(stem_daqiri_supervisor PRIVATE
      ${STEM_DAQIRI_YAML_TARGET}
      ${STEM_DAQIRI_ZMQ_LIBRARY}
      Threads::Threads
    )

    add_executable(stem_daqiri_instrument_mock
      instrument/stem_instrument_mock_main.cpp
      rx/stem_control_server.cpp
    )
    target_compile_definitions(stem_daqiri_instrument_mock PRIVATE
      STEM_DAQIRI_HAVE_ZMQ=1
    )
    target_include_directories(stem_daqiri_instrument_mock PRIVATE
      ${STEM_DAQIRI_ZMQ_INCLUDE_DIR}
      ${CMAKE_CURRENT_SOURCE_DIR}/rx
    )
    target_link_libraries(stem_daqiri_instrument_mock PRIVATE
      ${STEM_DAQIRI_YAML_TARGET}
      ${STEM_DAQIRI_ZMQ_LIBRARY}
      Threads::Threads
    )
  endif()
endif()

# ---------------------------------------------------------------------------
# Copy YAML configs next to the binaries.
# ---------------------------------------------------------------------------
set(STEM_DAQIRI_CONFIGS
  configs/hello_self_test.yaml
)
if(STEM_DAQIRI_BUILD_TX)
  list(APPEND STEM_DAQIRI_CONFIGS
    configs/stem_tx_spark.yaml
    configs/stem_tx_igx_loopback.yaml
  )
endif()
if(STEM_DAQIRI_BUILD_RX)
  list(APPEND STEM_DAQIRI_CONFIGS
    configs/stem_rx_spark.yaml
    configs/stem_rx_spark_hds.yaml
    configs/stem_rx_igx_production.yaml
    configs/stem_rx_igx_fpga_dual.yaml
    configs/stem_rx_igx_fpga_tiles.yaml
    configs/stem_rx_igx_loopback.yaml
    configs/stem_rx_igx_loopback_hds.yaml
    configs/stem_replay_hdf5.yaml
    configs/stem_rx_synthetic.yaml
    configs/stem_instrument_readonly.yaml
    configs/stem_instrument_emulated.yaml
  )
endif()

foreach(cfg IN LISTS STEM_DAQIRI_CONFIGS)
  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${cfg})
    configure_file(
      ${CMAKE_CURRENT_SOURCE_DIR}/${cfg}
      ${CMAKE_CURRENT_BINARY_DIR}/${cfg}
      COPYONLY
    )
  endif()
endforeach()

# Install binaries + configs.
set(STEM_DAQIRI_INSTALL_TARGETS stem_daqiri_hello)
if(STEM_DAQIRI_BUILD_TX)
  list(APPEND STEM_DAQIRI_INSTALL_TARGETS stem_daqiri_tx)
endif()
if(STEM_DAQIRI_BUILD_RX)
  list(APPEND STEM_DAQIRI_INSTALL_TARGETS stem_daqiri_rx)
  if(TARGET stem_daqiri_supervisor)
    list(APPEND STEM_DAQIRI_INSTALL_TARGETS stem_daqiri_supervisor)
  endif()
  if(TARGET stem_daqiri_instrument_mock)
    list(APPEND STEM_DAQIRI_INSTALL_TARGETS stem_daqiri_instrument_mock)
  endif()
endif()

install(TARGETS ${STEM_DAQIRI_INSTALL_TARGETS}
  RUNTIME DESTINATION bin
)
if(TARGET stem_daqiri_instrument_mock)
  install(PROGRAMS scripts/validate_mock_instrument.py DESTINATION bin)
endif()
if(TARGET stem_daqiri_supervisor)
  install(PROGRAMS instrument/stem_instrument_readonly.py
    DESTINATION bin RENAME stem_daqiri_instrument_readonly)
  install(PROGRAMS instrument/stem_camera_ssh.py DESTINATION bin)
  install(FILES instrument/stem_instrument_emulator.py DESTINATION bin)
  install(FILES instrument/stem_tlbbtc.py instrument/stem_tlbbtc_emulator.py DESTINATION bin)
  install(PROGRAMS scripts/validate_emulated_instrument.py DESTINATION bin)
  install(PROGRAMS scripts/validate_tlbbtc_emulator.py DESTINATION bin)
  install(FILES instrument/requirements.txt
    DESTINATION share/stem_daqiri RENAME instrument-requirements.txt)
endif()
if(STEM_DAQIRI_BUILD_RX)
  install(PROGRAMS scripts/validate_synthetic_rx.py DESTINATION bin)
endif()
foreach(cfg IN LISTS STEM_DAQIRI_CONFIGS)
  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${cfg})
    install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/${cfg} DESTINATION bin/configs)
  endif()
endforeach()
