#pragma once

#include "common.h"

void launch_naive_attention(const float* dQ, const float* dK, const float* dV,
                            float* dO, float* S_scratch, const AttnShape& shape);

void launch_flash_attention_v1(const float* dQ, const float* dK, const float* dV,
                               float* dO, float* dl, float* dm, const AttnShape& shape);

bool flash_v1_shared_mem_ok(int d, size_t* bytes_out, size_t* limit_out);

void launch_flash_attention_v2(const float* dQ, const float* dK, const float* dV,
                               float* dO, const AttnShape& shape);

bool flash_v2_supported(int d);
