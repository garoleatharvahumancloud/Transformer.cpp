#pragma once

#include "tensor.hpp"
#include "multi_head_attention.hpp"
#include "feed_forward.hpp"
#include "layer_norm.hpp"

class EncoderBlock {
public:
    MultiHeadAttention mha;
    FeedForward ffn;
    LayerNorm ln1;
    LayerNorm ln2;

    EncoderBlock(int d_model, int num_heads, int d_ff)
        : mha(d_model, num_heads),
          ffn(d_model, d_ff),
          ln1(d_model),
          ln2(d_model) {}

    Tensor forward(const Tensor& x) {

        Tensor attn_output = mha.forward(x);
        Tensor x1 = ln1.forward(x + attn_output);

        Tensor ff_output = ffn.forward(x1);
        Tensor out = ln2.forward(x1 + ff_output);

        return out;
    }
};