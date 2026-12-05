#include "tensorlite/tensor.h"

#include "strided.h"

#include <algorithm>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

using namespace std;

namespace tensorlite {

namespace {

// Product of the dimensions; rejects negative sizes.
int64_t product(const vector<int64_t>& dims) {
  int64_t n = 1;
  for (int64_t d : dims) {
    if (d < 0) throw invalid_argument("negative dimension in shape");
    n *= d;
  }
  return n;
}

// Row-major strides, built right to left: the last stride is 1 and each earlier one is
// the next stride times the next dim. {2,3,4} -> {12,4,1}.
//
// k counts down from n to 1 and we touch index k-1, so k never has to reach -1: an
// unsigned `k >= 0` test would always be true and the loop would never end.
//
// A 0 dim is multiplied in as 1 (PyTorch's convention: {3,0,2} -> {2,2,1}). An empty
// tensor has no valid index, so any strides are "correct", but this keeps every stride
// nonzero: stride 0 will mean "broadcast this dim" from Milestone 2.
vector<size_t> row_major_strides(const vector<int64_t>& dims) {
  vector<size_t> strides(dims.size());
  size_t running = 1;  // product of all dims to the right of the current one
  for (size_t k = dims.size(); k > 0; --k) {
    strides[k - 1] = running;
    running *= static_cast<size_t>(max<int64_t>(dims[k - 1], 1));
  }
  return strides;
}

}  // namespace

Tensor::Tensor(vector<int64_t> dims)
    : shape(std::move(dims)),  // std:: on purpose: clang warns on bare move() (see notes)
      strides(row_major_strides(shape)),
      storage(make_shared<vector<float>>(static_cast<size_t>(product(shape)), 0.0f)) {}

int64_t Tensor::size() const { return product(shape); }

size_t Tensor::offset(const vector<size_t>& idx) const {
  if (idx.size() != shape.size()) {
    throw out_of_range("expected " + to_string(shape.size()) + " indices, got " +
                       to_string(idx.size()));
  }
  size_t pos = storage_offset;  // a view may start partway into the shared buffer
  for (size_t k = 0; k < idx.size(); ++k) {
    if (idx[k] >= static_cast<size_t>(shape[k])) {
      throw out_of_range("index " + to_string(idx[k]) + " out of range for dim " +
                         to_string(k) + " of size " + to_string(shape[k]));
    }
    pos += idx[k] * strides[k];
  }
  return pos;
}

float& Tensor::at(const vector<size_t>& idx) { return (*storage)[offset(idx)]; }

const float& Tensor::at(const vector<size_t>& idx) const { return (*storage)[offset(idx)]; }

Tensor Tensor::expand(const vector<size_t>& target) const {
  auto shape_str = [](const auto& s) {
    string r = "[";
    for (size_t i = 0; i < s.size(); ++i) r += (i ? ", " : "") + to_string(s[i]);
    return r + "]";
  };
  if (requires_grad()) {
    throw invalid_argument(string("expand: views of tensors that require grad aren't tracked yet ") +
                           "(Milestone 4 part 2); use detach() for a plain view");
  }
  if (target.size() < shape.size()) {
    throw invalid_argument("expand: cannot expand " + shape_str(shape) + " to fewer dims " +
                           shape_str(target));
  }
  // Copying *this copies shape, strides, storage_offset and the shared_ptr. Copying a
  // shared_ptr bumps the reference count; the float buffer itself is NOT copied.
  Tensor view = *this;
  view.autograd.reset();  // a view is a separate (untracked) tensor, not the same node
  view.shape.assign(target.begin(), target.end());
  view.strides.assign(target.size(), 0);  // missing (left-padded) dims: stride 0

  const size_t pad = target.size() - shape.size();
  for (size_t j = 0; j < shape.size(); ++j) {
    const size_t k = j + pad;  // this tensor's dim j lines up with target dim k
    const size_t d = static_cast<size_t>(shape[j]);
    if (d == target[k]) {
      view.strides[k] = strides[j];  // same size: walk it as before
    } else if (d == 1) {
      view.strides[k] = 0;           // stretched: every step re-reads the same element
    } else {
      throw invalid_argument("expand: cannot expand " + shape_str(shape) + " to " +
                             shape_str(target) + " (dim " + to_string(j) + " is " +
                             to_string(d) + ", not 1 or " + to_string(target[k]) + ")");
    }
  }
  return view;
}

Tensor Tensor::transpose(size_t dim0, size_t dim1) const {
  if (dim0 >= shape.size() || dim1 >= shape.size()) {
    throw out_of_range("transpose: dims " + to_string(dim0) + ", " + to_string(dim1) +
                       " out of range for a " + to_string(shape.size()) + "-dim tensor");
  }
  if (requires_grad()) {
    throw invalid_argument(string("transpose: views of tensors that require grad aren't tracked yet ") +
                           "(Milestone 4 part 2); use detach() for a plain view");
  }
  Tensor view = *this;  // shares storage (shared_ptr copy), no floats copied
  view.autograd.reset();
  swap(view.shape[dim0], view.shape[dim1]);
  swap(view.strides[dim0], view.strides[dim1]);
  return view;
}

bool Tensor::is_contiguous() const { return strides == row_major_strides(shape); }

Tensor Tensor::contiguous() const {
  if (is_contiguous()) return *this;  // already row-major: the same tensor (and node)
  if (requires_grad()) {
    throw invalid_argument(string("contiguous: views of tensors that require grad aren't tracked yet ") +
                           "(Milestone 4 part 2); use detach() for a plain view");
  }
  Tensor out(shape);                  // fresh storage, row-major strides
  out.data() = to_vector();           // to_vector walks our strides in row-major order
  return out;
}

vector<float> Tensor::to_vector() const {
  vector<float> out(static_cast<size_t>(size()));
  vector<size_t> idx(shape.size(), 0);
  const float* base = storage->data() + storage_offset;
  for (size_t i = 0; i < out.size(); ++i) {
    out[i] = base[detail::unchecked_offset(idx, strides)];
    detail::next_index(idx, shape);
  }
  return out;
}

}  // namespace tensorlite

