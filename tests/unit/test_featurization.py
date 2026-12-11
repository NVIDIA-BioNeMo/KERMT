# MIT License

# Copyright (c) 2021 Tencent AI Lab.  All rights reserved.

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# The following notice applies to NVIDIA-authored modifications only.
# Existing third-party attribution and license notices remain applicable.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use the NVIDIA modifications except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, the NVIDIA
# modifications are distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
# CONDITIONS OF ANY KIND, either express or implied. See the License for the
# specific language governing permissions and limitations under the License.
import pytest
import torch
import pandas as pd
from argparse import Namespace
from kermt.data.molgraph import MolGraph, mol2graph
from kermt.util.features import get_feature_range

import cuik_molmaker


@pytest.mark.parametrize("bond_drop_rate", [0.0, 0.1, 0.2, 0.3])
def test_cuik_molmaker_featurization(bond_drop_rate: float):
    smis = pd.read_csv('tests/data/smis.csv')['smiles'].tolist()

    # Form feature arrays for cuik-molmaker
    cmm_feature_arrays = {}
    atom_onehot_props = ["atomic-number", "total-degree", "formal-charge", "chirality",
                        "num-hydrogens", "hybridization",
                        "implicit-valence", 
                        "ring-size",
                        ]

    cmm_feature_arrays["atom_onehot"] = cuik_molmaker.atom_onehot_feature_names_to_array(atom_onehot_props)
    atom_float_props = ["aromatic", "mass",
                        "hydrogen-bond-acceptor",
                            "hydrogen-bond-donor",
                            "acidic", "basic"
                            ]
    cmm_feature_arrays["atom_float"] = cuik_molmaker.atom_float_feature_names_to_array(atom_float_props)
    bond_props = ["is-null", "bond-type-onehot", "conjugated", "in-ring", "stereo"]
    cmm_feature_arrays["bond"] = cuik_molmaker.bond_feature_names_to_array(bond_props)

    # Get feature ranges for cuik-molmaker
    cmm_feature_range = get_feature_range(atom_onehot_props, atom_float_props)
    
    shared_dict = {}
    mol2graph_args = Namespace(bond_drop_rate=bond_drop_rate, no_cache=True, use_cuikmolmaker_featurization=True, 
                               seed=42, # data was also generated with seed 42
                               )

    batch_mol_graph = mol2graph(smis, shared_dict, mol2graph_args, set_seed=True,
                                cmm_feature_range=cmm_feature_range,
                                cmm_tensors=cmm_feature_arrays,
    )

    batch_mol_graph_ref = torch.load(f'tests/data/batch_mol_graph_bond_drop_rate_{bond_drop_rate}.pt')

    f_atoms, f_bonds, a2b, b2a, b2revb, a_scope, b_scope, a2a = batch_mol_graph.get_components()
    f_atoms_diff = torch.abs(f_atoms - batch_mol_graph_ref['f_atoms']).sum()
    assert torch.allclose(f_atoms, batch_mol_graph_ref['f_atoms']), f"f_atoms are not equal "
    assert torch.allclose(f_bonds, batch_mol_graph_ref['f_bonds']), f"f_bonds are not equal"
    assert torch.allclose(a2b, batch_mol_graph_ref['a2b']), f"a2b are not equal"
    assert torch.allclose(b2a, batch_mol_graph_ref['b2a']), f"b2a are not equal"
    assert torch.allclose(b2revb, batch_mol_graph_ref['b2revb']), f"b2revb are not equal"
    assert torch.allclose(a_scope, batch_mol_graph_ref['a_scope']), f"a_scope are not equal"
    assert torch.allclose(b_scope, batch_mol_graph_ref['b_scope']), f"b_scope are not equal"
    assert torch.allclose(a2a, batch_mol_graph_ref['a2a']), f"a2a are not equal"


def test_molgraph_invalid_smiles_raises_valueerror():
    """MolGraph should raise ValueError on invalid SMILES."""
    args = Namespace(use_cuikmolmaker_featurization=False, bond_drop_rate=0.0)
    with pytest.raises(ValueError, match="Invalid SMILES"):
        MolGraph("not_a_valid_smiles", args=args)
