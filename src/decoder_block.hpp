#pragma once
#include "tensor.hpp"
#include "multi_head_attention.hpp"
#include "feed_forward.hpp"
#include "layer_norm.hpp"

class DecoderBlock {
public:
    MultiHeadAttention self_attn;
    MultiHeadAttention cross_attn;
    FeedForward ffn;
    LayerNorm ln1, ln2, ln3;

    DecoderBlock(int d_model, int num_heads, int d_ff)
        : self_attn(d_model, num_heads),
          cross_attn(d_model, num_heads),
          ffn(d_model, d_ff),
          ln1(d_model), ln2(d_model), ln3(d_model) {}

    Tensor forward(const Tensor& X,
                   const Tensor& enc_out,
                   const Tensor& lookahead_mask) {

        Tensor x1 = ln1.forward(
            X + self_attn.forward(X, lookahead_mask)
        );

        Tensor x2 = ln2.forward(
            x1 + cross_attn.forward(x1, enc_out, enc_out)
        );

        Tensor out = ln3.forward(
            x2 + ffn.forward(x2)
        );

        return out;
    }
};
