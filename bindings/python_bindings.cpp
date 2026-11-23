// Python bindings: exposes the C++ core as the `tensorlite._core` module.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "tensorlite/tensor.h"

namespace py = pybind11;
using tensorlite::Shape;
using tensorlite::Tensor;

PYBIND11_MODULE(_core, m) {
  m.doc() = "tensorlite C++ core";

  py::class_<Tensor>(m, "Tensor")
      .def(py::init<Shape, float>(), py::arg("shape"), py::arg("fill") = 0.0f)
      .def(py::init<std::vector<float>, Shape>(), py::arg("data"), py::arg("shape"))
      .def_property_readonly("shape", &Tensor::shape)
      .def_property_readonly("strides", &Tensor::strides)
      .def_property_readonly("ndim", &Tensor::ndim)
      .def("numel", &Tensor::numel)
      .def("at", &Tensor::at, py::arg("index"))
      .def("set", &Tensor::set, py::arg("index"), py::arg("value"))
      .def("tolist_flat", &Tensor::to_vector)
      .def("__repr__", &Tensor::repr);

  m.def("zeros", &tensorlite::zeros, py::arg("shape"));
  m.def("ones", &tensorlite::ones, py::arg("shape"));
  m.def("contiguous_strides", &tensorlite::contiguous_strides, py::arg("shape"));
}
