#pragma once
#include "decoder_block.hpp"
#include <vector>

class Decoder {
public:
    std::vector<DecoderBlock> layers;

    Decoder(int N, int d_model, int num_heads, int d_ff) {
        for (int i = 0; i < N; ++i)
            layers.emplace_back(d_model, num_heads, d_ff);
    }

    Tensor forward(const Tensor& X,
                   const Tensor& enc_out,
                   const Tensor& mask) {

        Tensor out = X;
        for (auto& layer : layers)
            out = layer.forward(out, enc_out, mask);
        return out;
    }
};
