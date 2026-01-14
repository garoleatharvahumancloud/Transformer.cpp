#pragma once
#include "tensor.hpp"
#include <limits>

inline Tensor causal_mask(int T) {
    Tensor mask = Tensor::Zero(T, T);
    float neg_inf = -1e9;  //assign - infitiy to mask future token

    for (int i = 0; i < T; ++i) {
        for (int j = i + 1; j < T; ++j) {
            mask(i, j) = neg_inf;
        }
    }
    return mask;
}

// inline Tensor causal_mask(int T) {
    
//     Tensor mask = Tensor::Constant(T, T, -1e9f); 

//     mask.template selfadjointView<Eigen::Lower>().fill(0.0f);

//     return mask;
// }


//This is a casual mask
// other types are
// prefix mask  used in BERT and T5
// sliding window mask used in mistral
