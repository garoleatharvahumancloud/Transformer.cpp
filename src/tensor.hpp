#pragma once

#include "Eigen/Dense" // library for linear algebra and provides solutions for eigenvalues/vectors


//2D float matrix (2x2)
//row = sequence length (tokens)
//col = feature dimension (semantic features)

// using MatrixXf = Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic>; internall alias of MatrixXf in Eigen

using Tensor = Eigen::MatrixXf;
// Tensor x(5,10); // 5 tokens, 10 features
//(sequence lenght, d_model)    


//softmax
inline Tensor softmax(const Tensor& x){
    Tensor result(x.rows(), x.cols());

    for (int i = 0; i < x.rows(); ++i) {
        float max_val = x.row(i).maxCoeff();
        Eigen::RowVectorXf exps = (x.row(i).array()-max_val).exp();

        result.row(i) = exps/exps.sum();
    }
    
    return result;
}

inline Tensor relu(const Tensor& x) {
    return x.cwiseMax(0.0f);
}

static Tensor causal_mask(int seq_len) {
    Tensor mask = Tensor::Zero(seq_len, seq_len);
    for (int i = 0; i < seq_len; ++i) {
        for (int j = i + 1; j < seq_len; ++j) {
            mask(i, j) = -1e9f;
        }
    }
    return mask;
}

