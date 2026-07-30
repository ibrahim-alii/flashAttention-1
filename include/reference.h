#pragma once

#include <vector>
#include <cmath>
#include <limits>
#include "common.h"

inline void attention_reference(const float* Q, const float* K, const float* V,
                                float* O, const AttnShape& s) {
    const double scale = 1.0 / std::sqrt((double)s.d);
    std::vector<double> row(s.N);   // one row of the score matrix

    for (int b = 0; b < s.B; ++b) {
        for (int h = 0; h < s.H; ++h) {
            const long long off = ((long long)b * s.H + h) * s.N * s.d;
            const float* Qp = Q + off;
            const float* Kp = K + off;
            const float* Vp = V + off;
            float*       Op = O + off;

            for (int i = 0; i < s.N; ++i) {
                int jmax = s.causal ? i : s.N - 1;
                for (int j = 0; j < s.N; ++j) {
                    if (j > jmax) {
                        row[j] = -std::numeric_limits<double>::infinity();
                        continue;
                    }
                    double acc = 0.0;
                    for (int x = 0; x < s.d; ++x)
                        acc += (double)Qp[i * s.d + x] * (double)Kp[j * s.d + x];
                    row[j] = acc * scale;
                }

                double m = -std::numeric_limits<double>::infinity();
                for (int j = 0; j < s.N; ++j) m = std::max(m, row[j]);

                double l = 0.0;
                for (int j = 0; j < s.N; ++j) {
                    row[j] = std::isinf(m) ? 0.0 : std::exp(row[j] - m);
                    l += row[j];
                }
                const double inv_l = (l > 0.0) ? 1.0 / l : 0.0;

                for (int x = 0; x < s.d; ++x) {
                    double acc = 0.0;
                    for (int j = 0; j < s.N; ++j)
                        acc += row[j] * (double)Vp[j * s.d + x];
                    Op[i * s.d + x] = (float)(acc * inv_l);
                }
            }
        }
    }
}
