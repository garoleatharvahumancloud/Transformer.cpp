#pragma once

#include "tensor.hpp"
#include "linear.hpp"
#include <vector>
#include <cmath>

class MultiHeadAttention {
public: 
    int d_model;
    int num_heads;
    int d_k;

    Linear W_q;
    Linear W_k;
    Linear W_v;
    Linear W_o;

    MultiHeadAttention(int d_model_, int num_heads_) //initializer list
        : d_model(d_model_),
            num_heads(num_heads_),
            d_k(d_model_ / num_heads_),
            W_q(d_model_, d_model_),
            W_k(d_model_, d_model_),
            W_v(d_model_, d_model_),
            W_o(d_model_, d_model_) {}
    
    Tensor compute_attention(const Tensor& Q, const Tensor& K, const Tensor& V, const Tensor* mask = nullptr) {
        int T = Q.rows(); // sequence length
        std::vector<Tensor> heads;

        for(int h = 0; h < num_heads; ++h){
            int start = h * d_k;

            Tensor Qh = Q.middleCols(start, d_k); // (T, d_k)
            Tensor Kh = K.middleCols(start, d_k); // (T, d_k)
            Tensor Vh = V.middleCols(start, d_k); // (T, d_k)

            Tensor scores = (Qh * Kh.transpose()) / std::sqrt((float)d_k);

            // Apply mask if provided (set masked positions to large negative value)
            if (mask != nullptr) {
                for (int i = 0; i < T; ++i) {
                    for (int j = 0; j < T; ++j) {
                        if ((*mask)(i, j) < 0.5f) {
                            scores(i, j) = -1e9f;
                        }
                    }
                }
            }

            Tensor attn = softmax(scores); // (T, T)
            Tensor head = attn * Vh; // (T, d_k)
            heads.push_back(head);
        }

        Tensor concat_heads(T, d_model);
        for(int h = 0; h < num_heads; ++h){
            concat_heads.middleCols(h * d_k, d_k) = heads[h];
        }

        return concat_heads;
    }

        Tensor forward(const Tensor& x) {
            int T = x.rows(); // sequence length

            //Project
        Tensor Q = W_q.forward(x); // (T, d_model)
        Tensor K = W_k.forward(x); // (T, d_model)
        Tensor V = W_v.forward(x); // (T, d_model)

        Tensor attn_output = compute_attention(Q, K, V, nullptr);
        return W_o.forward(attn_output); // (T, d_model)
    }

    Tensor forward(const Tensor& x, const Tensor& mask) {
        // self-attention with mask
        int T = x.rows();
        Tensor Q = W_q.forward(x); // (T, d_model)
        Tensor K = W_k.forward(x); // (T, d_model)
        Tensor V = W_v.forward(x); // (T, d_model)

        Tensor attn_output = compute_attention(Q, K, V, &mask);
        return W_o.forward(attn_output); // (T, d_model)
    }

    Tensor forward(const Tensor& q, const Tensor& k, const Tensor& v) {
        // cross-attention (no mask)
        int T = q.rows();
        Tensor Q = W_q.forward(q); // (T, d_model)
        Tensor K = W_k.forward(k); // (T, d_model)
        Tensor V = W_v.forward(v); // (T, d_model)

        Tensor attn_output = compute_attention(Q, K, V, nullptr);
        return W_o.forward(attn_output); // (T, d_model)
    }


};

