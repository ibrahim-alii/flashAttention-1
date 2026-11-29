cmake_minimum_required(VERSION 3.24)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 86 CACHE STRING "CUDA archs to compile for")
endif()

project(flashattn LANGUAGES CUDA)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

add_executable(flashattn
  src/main.cu
  src/naive_attention.cu
  src/flash_attention_v1.cu
  src/flash_attention_v2.cu
)

target_compile_options(flashattn PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo --ptxas-options=-v>
)

target_include_directories(flashattn PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)

find_package(CUDAToolkit REQUIRED)
target_link_libraries(flashattn PRIVATE CUDA::cudart)

find_package(Python3 COMPONENTS Interpreter QUIET)

add_custom_target(check
  COMMAND flashattn --check-only
  USES_TERMINAL VERBATIM
)

add_custom_target(run
  COMMAND flashattn
  USES_TERMINAL VERBATIM
)

add_custom_target(bench
  COMMAND flashattn --suite
  USES_TERMINAL VERBATIM
)

if(NOT DEFINED LABEL)
  set(LABEL "unlabeled" CACHE STRING "Label for benchmark rows in results/bench.csv")
endif()

add_custom_target(bench-locked
  COMMAND powershell -ExecutionPolicy Bypass -File
              ${CMAKE_CURRENT_SOURCE_DIR}/scripts/bench.ps1 ${LABEL}
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
  USES_TERMINAL VERBATIM
)

add_custom_target(profile-fa1
  COMMAND ncu --set full -f -k flash_attention_v1_kernel
              -o flash_v1_report
              $<TARGET_FILE:flashattn> --no-check --variant flash_v1 --N 1024 --iters 1
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
  USES_TERMINAL VERBATIM
)

add_custom_target(profile-fa2
  COMMAND ncu --set full -f -k flash_attention_v2_kernel
              -o flash_v2_report
              $<TARGET_FILE:flashattn> --no-check --variant flash_v2 --N 1024 --iters 1
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
  USES_TERMINAL VERBATIM
)

add_custom_target(trace-fa1
  COMMAND nsys profile -o flash_v1_trace --force-overwrite true
              $<TARGET_FILE:flashattn> --no-check --variant flash_v1 --N 1024 --iters 5
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
  USES_TERMINAL VERBATIM
)

add_custom_target(trace-fa2
  COMMAND nsys profile -o flash_v2_trace --force-overwrite true
              $<TARGET_FILE:flashattn> --no-check --variant flash_v2 --N 1024 --iters 5
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
  USES_TERMINAL VERBATIM
)

add_dependencies(check   flashattn)
add_dependencies(run     flashattn)
add_dependencies(bench   flashattn)
add_dependencies(bench-locked flashattn)
add_dependencies(profile-fa1 flashattn)
add_dependencies(profile-fa2 flashattn)
add_dependencies(trace-fa1   flashattn)
add_dependencies(trace-fa2   flashattn)

enable_testing()
add_test(NAME correctness COMMAND flashattn --check-only)
if(Python3_Interpreter_FOUND)
  add_test(NAME pytorch_correctness
           COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/scripts/verify_pytorch.py
                   --binary $<TARGET_FILE:flashattn>)
endif()

find_program(COMPUTE_SANITIZER_EXECUTABLE compute-sanitizer
             HINTS "${CUDAToolkit_BIN_DIR}/../compute-sanitizer")
if(COMPUTE_SANITIZER_EXECUTABLE)
  add_test(NAME naive_softmax_racecheck
           COMMAND ${COMPUTE_SANITIZER_EXECUTABLE} --tool racecheck --error-exitcode 99
                   --target-processes application-only $<TARGET_FILE:flashattn>
                   --check-only --variant naive --B 1 --H 1 --N 1024 --d 128)
endif()
