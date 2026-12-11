# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-the-fly descriptors: NaN/inf rows are zeroed, as the precomputed (.npz) path does.

RDKit 2D descriptors are NaN for some molecules. MoleculeDatapoint zeroes them when it
loads an .npz; the collator's on-the-fly paths (cuik-molmaker and descriptastorus) used to
pass them straight to the model, so a single such molecule made the loss and then every
weight NaN (a finetune with --use_cuikmolmaker_featurization crashed in sklearn with
"Input contains NaN").
"""
from argparse import Namespace

import numpy as np
import pytest

import kermt.data.molgraph as molgraph
from kermt.data.molgraph import MolCollator, zero_nonfinite

ROW = {"C": [0.5, np.nan, 0.25], "CC": [np.inf, 1.0, -np.inf], "CCC": [0.1, 0.2, 0.3]}
CLEAN = {"C": [0.5, 0.0, 0.25], "CC": [0.0, 1.0, 0.0], "CCC": [0.1, 0.2, 0.3]}


class _Featurizer:
    def featurize(self, smiles):
        return np.array([ROW[s] for s in smiles], dtype=np.float32)


class _Generator:
    def process(self, smiles):
        return [True] + ROW[smiles]


class _Graph:
    def get_components(self):
        return ()


@pytest.fixture(autouse=True)
def _no_graphs(monkeypatch):
    monkeypatch.setattr(molgraph, "mol2graph", lambda *a, **k: _Graph())
    monkeypatch.setattr(molgraph.rdNormalizedDescriptors, "RDKit2DNormalized", _Generator)


def _collator(cls):
    col = cls.__new__(cls)
    col.args = Namespace(use_cuikmolmaker_featurization=False)
    col.shared_dict = {}
    col.rdkit2d_featurizer = _Featurizer()
    col.feature_cache = {}
    return col


def _point(gen, smiles):
    return Namespace(smiles=smiles, features_generator=[gen], targets=[1.0])


def _check(rows, smiles):
    assert len(rows) == len(smiles)
    for r, s in zip(rows, smiles):
        np.testing.assert_allclose(r, CLEAN[s], rtol=1e-6)


def test_zero_nonfinite_keeps_finite_values_and_dtype():
    out = zero_nonfinite([np.array(ROW["C"], dtype=np.float32), ROW["CCC"]])
    np.testing.assert_array_equal(out[0], np.array(CLEAN["C"], dtype=np.float32))
    assert out[0].dtype == np.float32
    np.testing.assert_array_equal(out[1], CLEAN["CCC"])


@pytest.mark.parametrize("gen", ["rdkit_2d_normalized_cuik_molmaker", "rdkit_2d_normalized_onthefly"])
def test_mol_collator_zeroes_nonfinite_descriptors(gen):
    smiles = ["C", "CC", "CCC", "C"]
    _, _, features, _, _ = _collator(MolCollator)([_point(gen, s) for s in smiles])
    _check(features, smiles)


def test_mol_collator_zeroes_descriptors_already_in_the_cache():
    # warm_descriptor_cache fills the cache straight from the featurizer, unzeroed.
    col = _collator(MolCollator)
    col.feature_cache = {s: np.array(ROW[s]) for s in ROW}
    col.rdkit2d_featurizer = None
    smiles = ["CC", "C"]
    _, _, features, _, _ = col([_point("rdkit_2d_normalized_cuik_molmaker", s) for s in smiles])
    _check(features, smiles)


def test_precomputed_features_pass_through_untouched():
    col = _collator(MolCollator)
    feats = np.array([0.5, np.nan])
    point = Namespace(smiles="C", features_generator=None, features=feats, targets=[1.0])
    _, _, features, _, _ = col([point])
    assert features[0] is feats  # MoleculeDatapoint already zeroed these at load time
