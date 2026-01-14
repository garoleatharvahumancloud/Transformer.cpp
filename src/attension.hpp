#pragma once

#include "tensor.hpp"
#include "cmath"

struct ScaledDotProductAttention {

    Tensor forward(const Tensor& Q,
                   const Tensor& K,
                   const Tensor& V) const{

        /*
          Q: (T, d_k)
          K: (T, d_k)
          V: (T, d_v)
        */
         
        int d_k = Q.cols();

        Tensor score = (Q * K.transpose())/ std::sqrt((float)d_k);
        Tensor attn = softmax(score);

        
        return attn* V;

        }

}