#pragma once
#include "tensor.hpp"
#include <cmath>

class LayerNorm {
private:
    int d_model;
    Tensor gamma;
    Tensor beta;
    float eps;

public:
    LayerNorm(int d_model_, float eps_ = 1e-5)
        : d_model(d_model_),
          gamma(Eigen::MatrixXf::Ones(1, d_model_)),
          beta(Eigen::MatrixXf::Zero(1, d_model_)),
          eps(eps_) {}

    Tensor forward(const Tensor& x) {
        // x: (seq_len, d_model)
        Tensor out(x.rows(), x.cols());

        for (int i = 0; i < x.rows(); ++i) {
            // Row vector
            auto row = x.row(i);

            float mean = row.mean();
            float var = (row.array() - mean).square().mean();

            auto norm = (row.array() - mean) / std::sqrt(var + eps);

            out.row(i) =
                norm * gamma.row(0).array()
                + beta.row(0).array();
        }

        return out;
    }
};
