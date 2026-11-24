#include "tensorlite/tensor.h"

#include <numeric>
#include <sstream>
#include <stdexcept>

namespace tensorlite {

namespace {
std::int64_t product(const Shape& shape) {
  std::int64_t n = 1;
  for (auto d : shape) {
    if (d < 0) throw std::invalid_argument("negative dimension in shape");
    n *= d;
  }
  return n;
}
}  // namespace

Shape contiguous_strides(const Shape& shape) {
  Shape strides(shape.size(), 1);
  for (std::int64_t i = static_cast<std::int64_t>(shape.size()) - 2; i >= 0; --i) {
    strides[i] = strides[i + 1] * shape[i + 1];
  }
  return strides;
}

Tensor::Tensor(Shape shape, float fill)
    : storage_(std::make_shared<std::vector<float>>(product(shape), fill)),
      shape_(std::move(shape)),
      strides_(contiguous_strides(shape_)) {}

Tensor::Tensor(std::vector<float> data, Shape shape)
    : shape_(std::move(shape)), strides_(contiguous_strides(shape_)) {
  if (static_cast<std::int64_t>(data.size()) != product(shape_)) {
    throw std::invalid_argument("data size does not match shape");
  }
  storage_ = std::make_shared<std::vector<float>>(std::move(data));
}

std::int64_t Tensor::numel() const { return product(shape_); }

std::int64_t Tensor::offset_of(const Shape& index) const {
  if (index.size() != shape_.size()) throw std::out_of_range("wrong number of indices");
  std::int64_t pos = offset_;
  for (std::size_t i = 0; i < index.size(); ++i) {
    if (index[i] < 0 || index[i] >= shape_[i]) throw std::out_of_range("index out of range");
    pos += index[i] * strides_[i];
  }
  return pos;
}

float Tensor::at(const Shape& index) const { return (*storage_)[offset_of(index)]; }

void Tensor::set(const Shape& index, float value) { (*storage_)[offset_of(index)] = value; }

std::vector<float> Tensor::to_vector() const {
  // Contiguous for now; when views arrive (Milestone 1) this must walk strides instead.
  return std::vector<float>(storage_->begin() + offset_, storage_->begin() + offset_ + numel());
}

std::string Tensor::repr() const {
  std::ostringstream os;
  os << "Tensor(shape=[";
  for (std::size_t i = 0; i < shape_.size(); ++i) os << (i ? ", " : "") << shape_[i];
  os << "])";
  return os.str();
}

Tensor zeros(const Shape& shape) { return Tensor(shape, 0.0f); }
Tensor ones(const Shape& shape) { return Tensor(shape, 1.0f); }

}  // namespace tensorlite
