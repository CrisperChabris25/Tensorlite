# Design notes

Living document: update it as each milestone lands. Write down *why*, not just *what*.

## Storage and views (Milestone 0 → 2)
- `Tensor` = `shared_ptr<vector<float>>` + `shape` + `strides` + `offset`.
- Element `(i0, i1, ...)` lives at `offset + Σ i_k * strides[k]`.
- Several tensors can share one buffer (views). Open question to decide in Milestone 2:
  when does `reshape` need to copy?

## Broadcasting (Milestone 2)
_To write: how output shapes are computed, and why a size-1 dimension can use stride 0._

## Autograd (Milestone 4)
_To write: node structure, topological sort, gradient accumulation, how broadcasting is
undone in the backward pass._

## Performance (Milestone 6)
_To write: what each optimization changed and why, with the numbers._
