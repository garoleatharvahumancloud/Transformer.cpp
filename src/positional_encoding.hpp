#pragma once
#include "tensor.hpp"
#include <cmath>

class PositionalEncoding {
public:
    int d_model;

    PositionalEncoding(int d_model_) : d_model(d_model_) {}

    Tensor forward(int seq_len) {
        Tensor pe(seq_len, d_model);

        for (int pos = 0; pos < seq_len; ++pos) {
            for (int i = 0; i < d_model; i += 2) {
                float div = std::pow(10000.0f, float(i) / d_model);
                pe(pos, i)     = std::sin(pos / div);
                pe(pos, i + 1) = std::cos(pos / div);
            }
        }
        return pe;
    }
};
