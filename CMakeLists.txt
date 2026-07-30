cmake_minimum_required(VERSION 3.24)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 86 CACHE STRING "CUDA archs to compile for")
endif()

if(NOT DEFINED CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type")
endif()

project(flashattn LANGUAGES CUDA)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

add_executable(flashattn
  src/main.cu
  src/naive_attention.cu
  src/flash_attention_v1.cu
)

target_compile_options(flashattn PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo --ptxas-options=-v>
)

target_include_directories(flashattn PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)

find_package(CUDAToolkit REQUIRED)
target_link_libraries(flashattn PRIVATE CUDA::cudart)

add_custom_target(check
  COMMAND flashattn --check-only
  USES_TERMINAL VERBATIM
)

add_custom_target(run
  COMMAND flashattn
  USES_TERMINAL VERBATIM
)

add_custom_target(bench
  COMMAND flashattn --N 512  --iters 50
  COMMAND flashattn --N 1024 --iters 50
  COMMAND flashattn --N 2048 --iters 20 --no-naive
  COMMAND flashattn --N 4096 --iters 10 --no-naive
  COMMAND flashattn --N 2048 --iters 20 --no-naive --causal
  USES_TERMINAL VERBATIM
)

add_custom_target(profile
  COMMAND ncu --set full -f -k flash_attention_v1_kernel
              -o flash_v1_report
              $<TARGET_FILE:flashattn> --N 1024 --iters 1 --no-naive
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
  USES_TERMINAL VERBATIM
)

add_custom_target(trace
  COMMAND nsys profile -o flash_v1_trace --force-overwrite true
              $<TARGET_FILE:flashattn> --N 1024 --iters 5 --no-naive
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
  USES_TERMINAL VERBATIM
)

add_dependencies(check   flashattn)
add_dependencies(run     flashattn)
add_dependencies(bench   flashattn)
add_dependencies(profile flashattn)
add_dependencies(trace   flashattn)

enable_testing()
add_test(NAME correctness COMMAND flashattn --check-only)
