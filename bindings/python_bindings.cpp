// Python bindings: exposes the C++ core as the `tensorlite._core` module.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "tensorlite/ops.h"
#include "tensorlite/tensor.h"

namespace py = pybind11;
using namespace std;
using tensorlite::Tensor;

PYBIND11_MODULE(_core, m) {
  m.doc() = "tensorlite C++ core";

  py::class_<Tensor>(m, "Tensor")
      .def(py::init<vector<int64_t>>(), py::arg("shape"))
      // Read-only from Python: assigning t.shape = [...] would break data.size() == size().
      .def_readonly("shape", &Tensor::shape)
      .def_readonly("strides", &Tensor::strides)
      // The logical elements in row-major order (walks strides, so correct for views),
      // as a new Python list. Not the raw shared buffer.
      .def_property_readonly("data", &Tensor::to_vector)
      .def_readonly("storage_offset", &Tensor::storage_offset)
      .def("size", &Tensor::size)
      .def("offset", &Tensor::offset, py::arg("index"))
      // Getter: Python floats are immutable, so a C++ reference can't be handed out;
      // we return the value. The lambda picks the const overload of at().
      .def("at", [](const Tensor& t, const vector<size_t>& idx) { return t.at(idx); },
           py::arg("index"))
      // Setter: writes through the non-const at() reference.
      .def("set", [](Tensor& t, const vector<size_t>& idx, float value) { t.at(idx) = value; },
           py::arg("index"), py::arg("value"))
      .def("expand", &Tensor::expand, py::arg("shape"))  // a view: shares storage
      .def("transpose", &Tensor::transpose, py::arg("dim0") = 0, py::arg("dim1") = 1)  // a view
      .def("is_contiguous", &Tensor::is_contiguous)
      .def("contiguous", &Tensor::contiguous)
      .def("__add__", [](const Tensor& a, const Tensor& b) { return a + b; }, py::is_operator())
      .def("__repr__", [](const Tensor& t) {
        string s = "Tensor(shape=[";
        for (size_t i = 0; i < t.shape.size(); ++i) s += (i ? ", " : "") + to_string(t.shape[i]);
        return s + "])";
      });

  m.def("add", &tensorlite::add, py::arg("a"), py::arg("b"));
  m.def("broadcast_shapes", &tensorlite::broadcast_shapes, py::arg("a"), py::arg("b"));

  // Minimal way in from Python data: a contiguous tensor holding a copy of `data`.
  // Used by tensorlite.from_numpy; a proper data constructor can replace it later.
  m.def(
      "_from_flat",
      [](vector<float> data, vector<int64_t> shape) {
        Tensor t(std::move(shape));
        if (data.size() != t.data().size()) {
          throw invalid_argument("_from_flat: " + to_string(data.size()) +
                                 " values for a tensor of size " + to_string(t.data().size()));
        }
        t.data() = std::move(data);
        return t;
      },
      py::arg("data"), py::arg("shape"));
}
