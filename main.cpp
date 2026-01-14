#include <iostream>
#include "src/encoder.hpp"
#include "src/decoder.hpp"
#include "src/tensor.hpp"

int main() {
    int seq_len = 4;
    int d_model = 8;
    int num_heads = 2;
    int d_ff = 16;

    Tensor src(seq_len, d_model);
    Tensor tgt(seq_len, d_model);

    src.setRandom();
    tgt.setRandom();

    Encoder encoder(2, d_model, num_heads, d_ff);
    Decoder decoder(2, d_model, num_heads, d_ff);

    Tensor enc_out = encoder.forward(src);

    Tensor lookahead_mask = causal_mask(seq_len);

    Tensor out = decoder.forward(tgt, enc_out, lookahead_mask);

    std::cout << "Output shape: "
              << out.rows() << " x " << out.cols() << std::endl;

    return 0;
}
