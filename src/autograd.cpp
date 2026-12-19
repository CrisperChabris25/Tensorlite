#include "tensorlite/autograd.h"

#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "tensorlite/ops.h"
#include "tensorlite/reduce.h"

using namespace std;

namespace tensorlite {

namespace {

string shape_str(const vector<int64_t>& s) {
  string r = "[";
  for (size_t i = 0; i < s.size(); ++i) r += (i ? ", " : "") + to_string(s[i]);
  return r + "]";
}

// A copy of t's elements in fresh, contiguous storage with no autograd node. Leaf grads
// are stored this way so they never alias a seed, an input, or a stride-0 view.
Tensor fresh_copy(const Tensor& t) {
  Tensor c(t.shape);
  c.data() = t.to_vector();
  return c;
}

// Post-order DFS over the graph: a node is appended only after every node it depends on
// (its parents) is already in `order`. Visited is keyed by the AutogradMeta pointer, not
// the Tensor: copies of a tensor are different C++ objects that share one node.
// Recursion depth = graph depth; very deep graphs (e.g. an RNN unrolled over thousands
// of steps) would overflow the call stack and need an explicit stack instead.
void build_topo(AutogradMeta* node, unordered_set<AutogradMeta*>& visited,
                vector<AutogradMeta*>& order) {
  if (!visited.insert(node).second) return;  // already visited
  for (const Tensor& p : node->parents) {
    if (p.requires_grad()) build_topo(p.autograd.get(), visited, order);
  }
  order.push_back(node);
}

}  // namespace

// ---- Tensor's autograd methods ----

bool Tensor::requires_grad() const { return autograd && autograd->requires_grad; }

bool Tensor::is_leaf() const { return !autograd || !autograd->backward_fn; }

void Tensor::set_requires_grad(bool value) {
  if (!is_leaf()) {
    throw invalid_argument("set_requires_grad: only leaf tensors can change it; this one was "
                           "computed by an op (use detach() for a plain copy)");
  }
  if (!autograd) {
    if (!value) return;  // nothing to turn off
    autograd = make_shared<AutogradMeta>();
  }
  autograd->requires_grad = value;
}

Tensor Tensor::grad() const {
  if (!autograd || !autograd->grad) {
    throw runtime_error("grad: no gradient yet (call backward() on something that depends on "
                        "this tensor, and set_requires_grad(true) on it first)");
  }
  return *autograd->grad;
}

bool Tensor::has_grad() const { return autograd && autograd->grad; }

void Tensor::zero_grad() {
  if (autograd) autograd->grad.reset();
}

Tensor Tensor::detach() const {
  Tensor t = *this;  // shares storage
  t.autograd.reset();
  return t;
}

void Tensor::backward() {
  Tensor ones(shape);
  for (float& v : ones.data()) v = 1.0f;
  backward(ones);
}

void Tensor::backward(const Tensor& seed) {
  if (!requires_grad()) throw runtime_error("backward: this tensor does not require grad");
  if (seed.shape != shape) {
    throw invalid_argument("backward: seed shape " + shape_str(seed.shape) +
                           " does not match tensor shape " + shape_str(shape));
  }

  vector<AutogradMeta*> order;
  unordered_set<AutogradMeta*> visited;
  build_topo(autograd.get(), visited, order);

  // dL/d(node) for this pass only. Non-leaf grads live here and die with this call, so a
  // second backward() can't re-propagate stale intermediate grads.
  unordered_map<AutogradMeta*, Tensor> grads;
  grads.emplace(autograd.get(), seed.detach());

  // Reverse topological order: every node that USES a node comes before it, so by the
  // time we reach a node all contributions to its grad have been added.
  for (auto it = order.rbegin(); it != order.rend(); ++it) {
    AutogradMeta* node = *it;
    auto found = grads.find(node);
    if (found == grads.end()) continue;  // nothing flowed here
    const Tensor g = found->second;
    grads.erase(found);  // done with it: free memory as we go

    if (!node->backward_fn) {  // a leaf: accumulate into its persistent .grad
      if (!node->grad) {
        node->grad = make_shared<Tensor>(fresh_copy(g));
      } else {
        *node->grad = add(*node->grad, g);  // += across backward() calls
      }
      continue;
    }

    vector<Tensor> parent_grads = node->backward_fn(g);
    for (size_t i = 0; i < node->parents.size(); ++i) {
      const Tensor& p = node->parents[i];
      if (!p.requires_grad()) continue;
      const Tensor& pg = parent_grads.at(i);
      if (pg.shape != p.shape) {  // a backward_fn bug, not a user error
        throw logic_error("backward: gradient of shape " + shape_str(pg.shape) +
                          " for a parent of shape " + shape_str(p.shape));
      }
      // += : a tensor used by several ops (or twice by one, like mul(x, x)) gets the sum.
      auto [pos, inserted] = grads.try_emplace(p.autograd.get(), pg);
      if (!inserted) pos->second = add(pos->second, pg);
    }
  }
}

// ---- graph recording and backward helpers ----

void record_op(Tensor& out, vector<Tensor> parents, BackwardFn fn) {
  out.autograd = make_shared<AutogradMeta>();
  out.autograd->requires_grad = true;
  out.autograd->parents = std::move(parents);
  out.autograd->backward_fn = std::move(fn);
}

Tensor sum_to(const Tensor& g, const vector<int64_t>& shape) {
  if (g.shape == shape) return g;
  if (shape.size() > g.shape.size()) {
    throw invalid_argument("sum_to: can't sum " + shape_str(g.shape) + " up to " +
                           shape_str(shape));
  }
  const size_t lead = g.shape.size() - shape.size();
  vector<size_t> axes;
  for (size_t k = 0; k < g.shape.size(); ++k) {
    if (k < lead) {
      axes.push_back(k);  // a dim `shape` doesn't have at all
    } else if (shape[k - lead] == 1 && g.shape[k] != 1) {
      axes.push_back(k);  // a dim `shape` had as 1 and broadcasting stretched
    } else if (shape[k - lead] != g.shape[k]) {
      throw invalid_argument("sum_to: " + shape_str(g.shape) + " doesn't broadcast from " +
                             shape_str(shape));
    }
  }
  // keepdim=true leaves 1s at every summed axis; the leading ones are then dropped. The
  // result is fresh and contiguous, and removing leading size-1 dims doesn't change the
  // layout, so dropping them from shape and strides is safe.
  Tensor r = sum(g.detach(), axes, true);
  r.shape.erase(r.shape.begin(), r.shape.begin() + static_cast<ptrdiff_t>(lead));
  r.strides.erase(r.strides.begin(), r.strides.begin() + static_cast<ptrdiff_t>(lead));
  return r;
}

Tensor broadcast_to(const Tensor& t, const vector<int64_t>& shape) {
  return t.detach().expand(vector<size_t>(shape.begin(), shape.end()));
}

Tensor unsqueeze(const Tensor& t, size_t axis) {
  if (axis > t.shape.size()) {
    throw out_of_range("unsqueeze: axis " + to_string(axis) + " out of range for a " +
                       to_string(t.shape.size()) + "-dim tensor");
  }
  if (t.requires_grad()) {
    throw invalid_argument("unsqueeze: views of tensors that require grad aren't tracked yet "
                           "(Milestone 4 part 2); use detach() for a plain view");
  }
  Tensor v = t;  // shares storage
  v.shape.insert(v.shape.begin() + static_cast<ptrdiff_t>(axis), 1);
  // A size-1 dim's stride is never multiplied by anything but 0, so any value works; 0
  // also makes it obvious that it doesn't move through memory.
  v.strides.insert(v.strides.begin() + static_cast<ptrdiff_t>(axis), 0);
  return v;
}

}  // namespace tensorlite
