#pragma once
#include "tensor.hpp"
#include "encoder_block.hpp"
#include <vector>

class Encoder {
public:
    std::vector<EncoderBlock> layers;

    Encoder(int num_layers, int d_model, int num_heads, int d_ff) {
        layers.reserve(num_layers);
        for (int i = 0; i < num_layers; ++i) {
            layers.emplace_back(d_model, num_heads, d_ff);
        }
    }

    Tensor forward(const Tensor& X) {
        Tensor out = X;
        for (auto& layer : layers) {
            out = layer.forward(out);
        }
        return out;
    }
};
