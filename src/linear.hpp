#pragma once

#include "tensor.hpp"

struct Linear {
    Tensor W;
    Eigen::RowVectorXf b;

    Linear(int in_dim, int out_dim){ 
        W = Tensor::Random(in_dim, out_dim) * 0.02f; // variance scaling initialization LC
        b = Eigen::RowVectorXf::Zero(out_dim);
    }

    Tensor forward(const Tensor& x) const{
        return (x * W).rowwise() + b;
    }
};
