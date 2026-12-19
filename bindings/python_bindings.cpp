// Python bindings: exposes the C++ core as the `tensorlite._core` module.
//
// pybind11 turns C++ exceptions into Python ones automatically:
//   std::invalid_argument -> ValueError, std::out_of_range -> IndexError,
//   std::runtime_error / other std::exception -> RuntimeError.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "tensorlite/autograd.h"
#include "tensorlite/loss.h"
#include "tensorlite/optim.h"
#include "tensorlite/ops.h"
#include "tensorlite/reduce.h"
#include "tensorlite/tensor.h"

namespace py = pybind11;
using namespace std;
using tensorlite::Tensor;

namespace {

// Any array-like (nested list, NumPy array of any dtype, Python scalar) -> new Tensor.
//   forcecast: convert the dtype to float32 (int64, float64, bool, ... all accepted)
//   c_style:   make it C-contiguous (row-major), copying if the input is a view/transposed
// Constructing the array_t from the object runs NumPy's own conversion; if that fails
// (e.g. a ragged list) NumPy's ValueError propagates to the caller unchanged.
// The floats are then COPIED into the Tensor's own storage: the Tensor must not depend on
// a NumPy buffer that Python may free or mutate behind its back.
Tensor from_array_like(const py::object& data, bool requires_grad) {
  using F32 = py::array_t<float, py::array::c_style | py::array::forcecast>;
  const F32 arr(data);
  vector<int64_t> shape(static_cast<size_t>(arr.ndim()));
  for (size_t k = 0; k < shape.size(); ++k) shape[k] = static_cast<int64_t>(arr.shape(k));
  Tensor t(shape);  // 0-d array -> shape {} (one element)
  copy(arr.data(), arr.data() + arr.size(), t.data().begin());
  if (requires_grad) t.set_requires_grad(true);
  return t;
}

// A copy of t's elements as an ndarray of t's shape. to_vector() walks the strides, so
// views (transposes, expands) come out in their logical order.
py::array_t<float> to_numpy(const Tensor& t) {
  py::array_t<float> arr(vector<py::ssize_t>(t.shape.begin(), t.shape.end()));
  const vector<float> v = t.to_vector();
  copy(v.begin(), v.end(), arr.mutable_data());
  return arr;
}

// axis=None -> full reduction (0-dim result); otherwise NumPy-style axis, negatives
// counted from the end (-1 = last). Out-of-range axes raise IndexError via out_of_range.
Tensor reduce_py(const Tensor& t, const py::object& axis,
                 Tensor (*full)(const Tensor&), Tensor (*one)(const Tensor&, size_t)) {
  if (axis.is_none()) return full(t);
  int64_t ax = axis.cast<int64_t>();
  const int64_t nd = static_cast<int64_t>(t.shape.size());
  if (ax < 0) ax += nd;
  if (ax < 0) throw out_of_range("axis " + to_string(ax - nd) + " out of range for a " +
                                 to_string(nd) + "-dim tensor");
  return one(t, static_cast<size_t>(ax));
}
Tensor sum_py(const Tensor& t, const py::object& axis) {
  return reduce_py(t, axis, tensorlite::sum, tensorlite::sum);
}
Tensor mean_py(const Tensor& t, const py::object& axis) {
  return reduce_py(t, axis, tensorlite::mean, tensorlite::mean);
}

Tensor filled(vector<int64_t> shape, float value) {
  Tensor t(std::move(shape));
  fill(t.data().begin(), t.data().end(), value);
  return t;
}

}  // namespace

PYBIND11_MODULE(_core, m) {
  m.doc() = "tensorlite C++ core";

  // py::class_<Tensor> makes a Python type whose instances each hold one C++ Tensor BY
  // VALUE. Copying a Tensor copies its shared_ptrs, so a Python object returned from an
  // op shares storage and autograd node with the C++ tensor it came from.
  py::class_<Tensor>(m, "Tensor")
      // Tensor(data, *, requires_grad=False): data is any array-like (see from_array_like).
      // requires_grad is keyword-only so Tensor(x, True) can't be mistaken for the
      // (data, shape) overload below or silently mean something else.
      .def(py::init(&from_array_like), py::arg("data"), py::kw_only(),
           py::arg("requires_grad") = false)
      // Tensor(flat_values, shape): the older way in (row-major values plus a shape).
      .def(py::init([](vector<float> flat, vector<int64_t> shape) {
             Tensor t(std::move(shape));
             if (flat.size() != t.data().size()) {
               throw invalid_argument("Tensor: " + to_string(flat.size()) +
                                      " values for a tensor of size " + to_string(t.data().size()));
             }
             t.data() = std::move(flat);
             return t;
           }),
           py::arg("data"), py::arg("shape"))

      // ---- shape and layout (read-only: assigning shape would break size()) ----
      // A tuple, like NumPy's .shape and PyTorch's torch.Size (immutable, hashable).
      .def_property_readonly("shape",
                             [](const Tensor& t) {
                               py::tuple out(t.shape.size());
                               for (size_t k = 0; k < t.shape.size(); ++k) out[k] = t.shape[k];
                               return out;
                             })
      .def_property_readonly("ndim", [](const Tensor& t) { return t.shape.size(); })
      .def_readonly("strides", &Tensor::strides)
      .def_readonly("storage_offset", &Tensor::storage_offset)
      // The logical elements in row-major order (walks strides) as a new Python list.
      .def_property_readonly("data", &Tensor::to_vector)
      .def("size", &Tensor::size)
      .def("numpy", &to_numpy,
           "Return a COPY of the elements as a float32 ndarray of this shape (read through\n"
           "the strides, so views come out in logical order). Writing to the result does not\n"
           "change the tensor.")
      .def_static("from_numpy", [](const py::object& a) { return from_array_like(a, false); },
                  py::arg("array"), "Copy an array (any dtype, made float32) into a new Tensor.")

      // ---- element access ----
      .def("offset", &Tensor::offset, py::arg("index"))
      // Getter: Python floats are immutable, so a C++ reference can't be handed out;
      // return the value via the const overload of at().
      .def("at", [](const Tensor& t, const vector<size_t>& idx) { return t.at(idx); },
           py::arg("index"))
      // Setter: writes through the non-const at() reference.
      .def("set", [](Tensor& t, const vector<size_t>& idx, float value) { t.at(idx) = value; },
           py::arg("index"), py::arg("value"))

      // ---- views (share storage; not differentiable yet) ----
      .def("expand", &Tensor::expand, py::arg("shape"))
      .def("transpose", &Tensor::transpose, py::arg("dim0") = 0, py::arg("dim1") = 1)
      .def("is_contiguous", &Tensor::is_contiguous)
      .def("contiguous", &Tensor::contiguous)
      .def("detach", &Tensor::detach)

      // ---- math ----
      .def("__add__", [](const Tensor& a, const Tensor& b) { return a + b; }, py::is_operator())
      .def("__mul__", [](const Tensor& a, const Tensor& b) { return a * b; }, py::is_operator())
      .def("__matmul__", &tensorlite::matmul, py::is_operator())
      .def("relu", &tensorlite::relu)
      .def("sum", &sum_py, py::arg("axis") = py::none())
      .def("mean", &mean_py, py::arg("axis") = py::none())

      // ---- autograd ----
      .def_property("requires_grad", &Tensor::requires_grad, &Tensor::set_requires_grad)
      .def_property_readonly("is_leaf", &Tensor::is_leaf)
      .def_property_readonly("has_grad", &Tensor::has_grad)
      .def("zero_grad", &Tensor::zero_grad, "Drop the stored grad (back to none).")
      // Raises RuntimeError (from C++ grad()) until backward() has reached this tensor.
      // Note: PyTorch returns None here instead; this API raises so a missing grad is loud.
      .def_property_readonly("grad", &Tensor::grad)
      // backward() seeds with ones; backward(seed) takes a Tensor or any array-like.
      .def(
          "backward",
          [](Tensor& t, const py::object& seed) {
            if (seed.is_none()) {
              t.backward();
            } else if (py::isinstance<Tensor>(seed)) {
              t.backward(seed.cast<Tensor>());
            } else {
              t.backward(from_array_like(seed, false));
            }
          },
          py::arg("seed") = py::none())

      // tensor([[1., 2.],
      //         [3., 4.]], requires_grad=True)  -- NumPy's formatting, PyTorch's wrapper.
      .def("__repr__", [](const Tensor& t) {
        const py::module_ np = py::module_::import("numpy");
        const string body = py::str(np.attr("array2string")(
            to_numpy(t), py::arg("separator") = ", ", py::arg("prefix") = "tensor("));
        return "tensor(" + body + (t.requires_grad() ? ", requires_grad=True" : "") + ")";
      });

  m.def("zeros", [](vector<int64_t> shape) { return filled(std::move(shape), 0.0f); },
        py::arg("shape"));
  m.def("ones", [](vector<int64_t> shape) { return filled(std::move(shape), 1.0f); },
        py::arg("shape"));
  m.def("add", &tensorlite::add, py::arg("a"), py::arg("b"));
  m.def("mul", &tensorlite::mul, py::arg("a"), py::arg("b"));
  m.def("relu", &tensorlite::relu, py::arg("x"));
  // In-place optimizer kernels (used by tensorlite.optim; build no graph).
  m.def("_sgd_step_", &tensorlite::sgd_step_, py::arg("param"), py::arg("grad"), py::arg("lr"));
  m.def("_adam_step_", &tensorlite::adam_step_, py::arg("param"), py::arg("grad"), py::arg("m"),
        py::arg("v"), py::arg("lr"), py::arg("beta1"), py::arg("beta2"), py::arg("eps"),
        py::arg("step"));
  m.def("cross_entropy", &tensorlite::cross_entropy, py::arg("logits"), py::arg("targets"));
  m.def("matmul", &tensorlite::matmul, py::arg("a"), py::arg("b"));
  m.def("sum", &sum_py, py::arg("t"), py::arg("axis") = py::none());
  m.def("mean", &mean_py, py::arg("t"), py::arg("axis") = py::none());
  m.def("broadcast_shapes", &tensorlite::broadcast_shapes, py::arg("a"), py::arg("b"));
}
