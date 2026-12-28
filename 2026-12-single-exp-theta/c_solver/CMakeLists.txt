cmake_minimum_required(VERSION 3.16)
project(thetasolver VERSION 1.0.0 LANGUAGES C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(THETA_BUILD_TESTS "Build certified test suite" ON)
option(THETA_BUILD_BENCH "Build FLINT head-to-head benchmark" ON)
option(THETA_BUILD_EXAMPLES "Build standalone examples" ON)
option(THETA_NATIVE_ARCH "Enable -march=native optimizations" ON)

set(FLINT_PREFIX "" CACHE PATH "Prefix of FLINT 3.3+ installation (optional)")

find_path(FLINT_INCLUDE_DIR flint/flint.h HINTS "${FLINT_PREFIX}/include" /usr/local/include /usr/include)
find_library(FLINT_LIBRARY NAMES flint HINTS "${FLINT_PREFIX}/lib" /usr/local/lib /usr/lib)
find_library(MPFR_LIBRARY NAMES mpfr HINTS "${FLINT_PREFIX}/lib" /usr/local/lib /usr/lib)
find_library(GMP_LIBRARY NAMES gmp HINTS "${FLINT_PREFIX}/lib" /usr/local/lib /usr/lib)
find_package(OpenMP)
find_package(Threads REQUIRED)

if(NOT FLINT_INCLUDE_DIR OR NOT FLINT_LIBRARY)
    message(FATAL_ERROR "FLINT 3.3+ not found. Pass -DFLINT_PREFIX=/path/to/flint")
endif()

set(THETA_CORE_SRCS
    src/flint_adapter.c
    src/stage0_lattice.c
    src/mv13_voronoi.c
    src/perturb.c
    src/doubling.c
    src/params.c
    src/stage1_circle.c
    src/stage1_fast_ball.c
    src/stage1_stream_pc.c
    src/stage2_interp.c
    src/aux_shift.c
    src/all_chars.c
    src/solver.c
    src/cert.c
    src/c_api.c
)

add_library(thetasolver_obj OBJECT ${THETA_CORE_SRCS})
target_include_directories(thetasolver_obj PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
    ${FLINT_INCLUDE_DIR}
)
target_compile_options(thetasolver_obj PRIVATE
    -O3 -Wall -Wextra -Wno-unused-parameter
    -fstack-protector-strong -D_FORTIFY_SOURCE=2 -Wformat -Wformat-security
)
if(UNIX AND NOT APPLE)
    add_link_options(-Wl,-z,relro,-z,now -Wl,-z,noexecstack)
endif()
if(THETA_NATIVE_ARCH)
    target_compile_options(thetasolver_obj PRIVATE -march=native)
endif()
if(OpenMP_C_FOUND)
    target_link_libraries(thetasolver_obj PUBLIC OpenMP::OpenMP_C)
endif()

add_library(thetasolver_static STATIC $<TARGET_OBJECTS:thetasolver_obj>)
set_target_properties(thetasolver_static PROPERTIES OUTPUT_NAME thetasolver)
target_include_directories(thetasolver_static PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
    ${FLINT_INCLUDE_DIR}
)
target_link_libraries(thetasolver_static PUBLIC ${FLINT_LIBRARY} ${MPFR_LIBRARY} ${GMP_LIBRARY} m Threads::Threads)
if(OpenMP_C_FOUND)
    target_link_libraries(thetasolver_static PUBLIC OpenMP::OpenMP_C)
endif()

add_library(thetasolver SHARED $<TARGET_OBJECTS:thetasolver_obj>)
set_target_properties(thetasolver PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION ${PROJECT_VERSION_MAJOR}
)
target_include_directories(thetasolver PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
    ${FLINT_INCLUDE_DIR}
)
target_link_libraries(thetasolver PUBLIC ${FLINT_LIBRARY} ${MPFR_LIBRARY} ${GMP_LIBRARY} m Threads::Threads)
if(OpenMP_C_FOUND)
    target_link_libraries(thetasolver PUBLIC OpenMP::OpenMP_C)
endif()

add_executable(theta_cli src/main.c)
target_link_libraries(theta_cli PRIVATE thetasolver_static)

if(THETA_BUILD_EXAMPLES)
    add_executable(example_basic examples/example_basic.c)
    target_link_libraries(example_basic PRIVATE thetasolver)
endif()

if(THETA_BUILD_BENCH)
    add_executable(bench_vs_flint bench/bench_vs_flint.c)
    target_link_libraries(bench_vs_flint PRIVATE thetasolver_static)
    add_executable(bench_matched_b0 bench/bench_matched_b0.c)
    target_link_libraries(bench_matched_b0 PRIVATE thetasolver_static)
endif()

if(THETA_BUILD_TESTS)
    enable_testing()
    foreach(t test_flint_adapter test_stage0 test_mv13 test_doubling test_sub2s_doubling
              test_stream_pc test_all_chars test_table2 test_differential
              test_cert_adversarial test_checkpoint test_aux_shift)
        add_executable(${t} tests/${t}.c)
        target_link_libraries(${t} PRIVATE thetasolver_static)
        add_test(NAME ${t} COMMAND ${t})
    endforeach()
endif()

include(GNUInstallDirs)
install(TARGETS thetasolver thetasolver_static theta_cli
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
)
install(FILES include/theta_solver.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
