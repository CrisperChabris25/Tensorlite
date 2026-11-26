// Python bindings: exposes the C++ core as the `tensorlite._core` module.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <vector>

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
      .def_readonly("data", &Tensor::data)  // a *copy* as a Python list
      .def("size", &Tensor::size)
      .def("offset", &Tensor::offset, py::arg("index"))
      // Getter: Python floats are immutable, so a C++ reference can't be handed out;
      // we return the value. The lambda picks the const overload of at().
      .def("at", [](const Tensor& t, const vector<size_t>& idx) { return t.at(idx); },
           py::arg("index"))
      // Setter: writes through the non-const at() reference.
      .def("set", [](Tensor& t, const vector<size_t>& idx, float value) { t.at(idx) = value; },
           py::arg("index"), py::arg("value"))
      .def("__repr__", [](const Tensor& t) {
        string s = "Tensor(shape=[";
        for (size_t i = 0; i < t.shape.size(); ++i) s += (i ? ", " : "") + to_string(t.shape[i]);
        return s + "])";
      });
}
