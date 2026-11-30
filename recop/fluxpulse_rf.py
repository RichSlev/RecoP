# ================================================================
# Compatibility shim for loading Nguyen et al.'s pre-trained RF
# classifier (birch_effect_detection), pickled under scikit-learn
# 1.2.2, into a newer scikit-learn (1.8.0 here).
#
# sklearn 1.3 added missing-value routing to decision trees, which
# added a `missing_go_to_left` field to the tree's internal `nodes`
# structured array. A 1.2.2-era pickle's nodes array doesn't have that
# field, so newer sklearn refuses to load it (ValueError: incompatible
# dtype). This is a known, well-documented migration issue - not a
# problem with the model itself.
#
# Fix: intercept the pickle load before it reaches Tree.__setstate__
# (a compiled Cython method that can't be monkeypatched directly),
# substitute a plain Python placeholder for sklearn.tree._tree.Tree
# during unpickling so pickle just stores the raw state dict instead of
# validating it, then reconstruct a real Tree per estimator with the
# node array upgraded to the new dtype (missing_go_to_left defaulted to
# 0 - "goes right" - which is inert here since Nguyen's own pipeline
# already drops all rows with missing feature values before calling
# .predict(), so this field is never actually consulted).
# ================================================================

import numpy as np
import joblib
from joblib.numpy_pickle import NumpyUnpickler
from sklearn.tree._tree import Tree


class _PlaceholderTree:
    def __init__(self, *args, **kwargs):
        pass
    # deliberately no __setstate__ - pickle falls back to __dict__.update(state)


class _CompatUnpickler(NumpyUnpickler):
    def find_class(self, module, name):
        if module == "sklearn.tree._tree" and name == "Tree":
            return _PlaceholderTree
        return super().find_class(module, name)


def _upgrade_nodes_array(old_nodes: np.ndarray) -> np.ndarray:
    """Adds the missing_go_to_left field (sklearn >=1.3's NODE_DTYPE),
    defaulted to 0, to an old-format (sklearn <1.3) nodes array."""
    new_dtype = np.dtype({
        "names": ["left_child", "right_child", "feature", "threshold", "impurity",
                  "n_node_samples", "weighted_n_node_samples", "missing_go_to_left"],
        "formats": ["<i8", "<i8", "<i8", "<f8", "<f8", "<i8", "<f8", "u1"],
        "offsets": [0, 8, 16, 24, 32, 40, 48, 56],
        "itemsize": 64,
    })
    new_nodes = np.zeros(old_nodes.shape[0], dtype=new_dtype)
    for field in old_nodes.dtype.names:
        new_nodes[field] = old_nodes[field]
    new_nodes["missing_go_to_left"] = 0
    return new_nodes


def _fix_tree_recursive(obj):
    """Walks a (possibly nested) sklearn object and replaces any
    _PlaceholderTree found at `.tree_` with a real, correctly-upgraded
    sklearn Tree. Also backfills `monotonic_cst` (a newer hyperparameter,
    unset on 1.2.2-era pickles) so newer sklearn's predict-time checks
    don't AttributeError - None reproduces 1.2.2's actual behaviour,
    since that version had no monotonicity-constraint feature at all."""
    if not hasattr(obj, "monotonic_cst"):
        obj.monotonic_cst = None
    if hasattr(obj, "estimators_"):
        for est in obj.estimators_:
            _fix_tree_recursive(est)
    if hasattr(obj, "tree_") and isinstance(obj.tree_, _PlaceholderTree):
        placeholder = obj.tree_
        state = placeholder.__dict__
        n_features = obj.n_features_in_
        n_classes = np.array([len(obj.classes_)], dtype=np.intp) if hasattr(obj, "classes_") else np.array([1], dtype=np.intp)
        n_outputs = getattr(obj, "n_outputs_", 1)
        real_tree = Tree(n_features, n_classes, n_outputs)
        fixed_state = dict(state)
        fixed_state["nodes"] = _upgrade_nodes_array(state["nodes"])
        real_tree.__setstate__(fixed_state)
        obj.tree_ = real_tree
    return obj


def load_compat(path):
    """Drop-in replacement for joblib.load() for pre-1.3 sklearn tree
    pickles - loads a RandomForestClassifier (or single DecisionTree)
    saved under sklearn <1.3 into a >=1.3 sklearn install."""
    with open(path, "rb") as f:
        unpickler = _CompatUnpickler(path, f, True, mmap_mode=None)
        obj = unpickler.load()
    return _fix_tree_recursive(obj)
