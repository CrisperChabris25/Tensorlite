#include "tensorlite/optim.h"

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

using namespace std;

namespace tensorlite {

namespace {

// Checks t can be written as a flat, row-major run of floats with the same shape as `like`.
void check_writable(const Tensor& t, const Tensor& like, const char* what, const char* op) {
  if (t.shape != like.shape) {
    throw invalid_argument(string(op) + ": " + what + " has a different shape from the param");
  }
  if (!t.is_contiguous()) {
    throw invalid_argument(string(op) + ": " + what + " must be contiguous to update in place");
  }
}

// Flat pointer to t's first element. Writes through it bypass autograd entirely.
float* flat(Tensor& t) { return t.storage->data() + t.storage_offset; }

}  // namespace

void sgd_step_(Tensor& param, const Tensor& grad, double lr) {
  check_writable(param, grad, "param", "sgd_step_");
  const vector<float> g = grad.to_vector();  // walks strides: any grad layout works
  float* p = flat(param);
  for (size_t i = 0; i < g.size(); ++i) p[i] = static_cast<float>(p[i] - lr * g[i]);
}

void adam_step_(Tensor& param, const Tensor& grad, Tensor& m, Tensor& v, double lr, double beta1,
                double beta2, double eps, int64_t step) {
  check_writable(param, grad, "param", "adam_step_");
  check_writable(m, grad, "m", "adam_step_");
  check_writable(v, grad, "v", "adam_step_");
  if (step < 1) throw invalid_argument("adam_step_: step counts from 1");

  // Bias corrections: m and v start at 0, so early averages are biased toward 0 by a
  // factor (1 - beta^step). Double throughout: 1 - 0.999 loses digits in float32.
  const double bc1 = 1.0 - pow(beta1, static_cast<double>(step));
  const double bc2 = 1.0 - pow(beta2, static_cast<double>(step));

  const vector<float> g = grad.to_vector();
  float* p = flat(param);
  float* pm = flat(m);
  float* pv = flat(v);
  for (size_t i = 0; i < g.size(); ++i) {
    const double gi = g[i];
    pm[i] = static_cast<float>(beta1 * pm[i] + (1.0 - beta1) * gi);  // state stored as float32
    pv[i] = static_cast<float>(beta2 * pv[i] + (1.0 - beta2) * gi * gi);
    const double m_hat = pm[i] / bc1;
    const double v_hat = pv[i] / bc2;
    p[i] = static_cast<float>(p[i] - lr * m_hat / (sqrt(v_hat) + eps));
  }
}

}  // namespace tensorlite
