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
import csv
from argparse import Namespace


from kermt.data.moldataset import MoleculeDataset, MoleculeDatapoint

def test_molecule_datapoint_and_dataset():
    path = 'tests/data/smis.csv'
    with open(path) as f:
        reader = csv.reader(f)
        next(reader)  # skip header

        lines = []
        for line in reader:
            lines.append(line)

    args = Namespace(features_generator=['rdkit_2d_normalized'])
    molecule_datapoints = [
        MoleculeDatapoint(line=line, args=args) for line in lines
    ]

    assert molecule_datapoints[0].smiles == "OCC3OC(OCC2OC(OC(C#N)c1ccccc1)C(O)C(O)C2O)C(O)C(O)C3O", f"SMILES should be first column of line"
    assert molecule_datapoints[0].targets == [-0.77], f"Targets should be second column of line"
    assert molecule_datapoints[0].features.shape == (200,), f"Features should be of dimension (200, 1)"
    dataset = MoleculeDataset(molecule_datapoints)

    assert len(dataset) == 100
    assert dataset.smiles()[-1] == "CC(C)c1ccccc1", f"Last SMILES should be CC(C)c1ccccc1"
    assert dataset.targets()[-1] == [-3.27], f"Last target should be [-3.27]"
    assert dataset.features()[-1].shape == (200,), f"Last features should be of dimension (200, 1)"
