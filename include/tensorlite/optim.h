// tensorlite: in-place optimizer updates (Milestone 5).
//
// These write straight into a parameter's storage and build NO autograd graph: an update
// is not part of the function being differentiated, it changes which function we have.
// The trailing underscore marks in-place, as in PyTorch.
#pragma once

#include <cstdint>

#include "tensorlite/tensor.h"

namespace tensorlite {

// param -= lr * grad.
// Throws std::invalid_argument if shapes differ or param isn't contiguous.
void sgd_step_(Tensor& param, const Tensor& grad, double lr);

// One Adam step (Kingma & Ba), updating param, m and v in place. `step` counts from 1.
//   m = b1*m + (1-b1)*g          v = b2*v + (1-b2)*g^2
//   m_hat = m / (1 - b1^step)    v_hat = v / (1 - b2^step)
//   param -= lr * m_hat / (sqrt(v_hat) + eps)
// Throws std::invalid_argument if shapes differ, param/m/v aren't contiguous, or step < 1.
// Hyperparameters are double, like PyTorch's Python floats: 0.999f is 0.99900001287, so
// (1 - beta2) in float32 would be off by ~1.3e-5 relative on every step.
void adam_step_(Tensor& param, const Tensor& grad, Tensor& m, Tensor& v, double lr, double beta1,
                double beta2, double eps, std::int64_t step);

}  // namespace tensorlite
