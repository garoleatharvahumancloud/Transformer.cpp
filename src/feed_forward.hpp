#pragma once
#include "tensor.hpp"
#include "linear.hpp"
#include "Eigen/Dense" 

class FeedForward {

public:
    Linear fc1;
    Linear fc2;

    FeedForward(int d_model, int d_ff)
        :  fc1(d_model, d_ff),
           fc2(d_ff, d_model) {}

    Tensor forward(const Tensor& x) {

        Tensor out = fc1.forward(x);
        out = relu(out);
        out = fc2.forward(out);
        return out;

    }

};