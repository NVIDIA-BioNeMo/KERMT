# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""This script is used to prepare the task affinity groups for the multi-task finetuning."""

import os
import argparse
import pandas as pd
from scipy.spatial.distance import squareform
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
import matplotlib.pyplot as plt
from typing import Dict, List
from collections import defaultdict

# No correlation values for spearman, pearson, and kendall correlation methods.
NAN_VALUE = 0.0 

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare task affinity groups for multi-task finetuning."
    )
    parser.add_argument(
        "--input_folder", type=str, required=True,
        help="Path to the input folder containing train, validation, and test files.",
    )
    parser.add_argument(
        "--smiles_column", type=str, required=True,
        help="Name of the column containing the SMILES strings.",
    )
    parser.add_argument(
        "--clustering_method", type=str, required=True,
        choices=["hierarchical", "spectral", "kmeans"],
        help="Clustering method to use for grouping tasks.",
    )
    parser.add_argument(
        "--hierarchical_cutoff", type=float, default=0.6,
        help="Distance cutoff for hierarchical clustering.",
    )
    parser.add_argument(
        "--hierarchical_method", type=str, default="average", choices=["average", "complete", "ward"],
        help="Linkage method for hierarchical clustering.",
    )
    parser.add_argument(
        "--corr_method", type=str, default="pearson", choices=["pearson", "spearman", "kendall"],
        help="Method for computing correlation.",
    )
    parser.add_argument(
        "--output_folder", type=str, required=True,
        help="Path to the output folder for results.",
    )
    return parser.parse_args()


def reorder_columns(df, column_groups, smiles_column):
    """Reorder dataframe columns by flattening grouped column lists in order."""
    flat_cols = [col for group in column_groups for col in group]
    return df[[smiles_column] + flat_cols]



def hierarchical_clustering(
    df, 
    corr_method: str = 'spearman', 
    clustering_cutoff: float = 0.6, 
    plot: bool = True
) -> Dict[int, List[str]]:
    """
    Cluster columns of a dataframe based on pairwise (absolute) correlation.

    Parameters:
        df (pd.DataFrame): Numeric dataframe to cluster columns.
        corr_method (str): Method for computing correlation ('pearson', 'spearman', etc.).
        clustering_cutoff (float): Distance cutoff for fcluster.
        plot (bool): If True, plot dendrogram.

    Returns:
        Dict[int, List[str]]: Dictionary mapping cluster id to list of column names.
    """


    # Calculate correlation matrix
    corr_matrix = df.corr(method=corr_method)
    corr_matrix = corr_matrix.fillna(NAN_VALUE)

    # Use the absolute value of the correlation matrix (excluding self-correlation)
    abs_corr = corr_matrix.abs()

    # Convert correlation to distance: distance = 1 - |correlation|
    distance_matrix = 1 - abs_corr

    distance_matrix = distance_matrix.clip(lower=0.0, upper=1.0)

    # Create condensed distance matrix for hierarchical clustering
    condensed_dist = squareform(distance_matrix.values, checks=False)

    # Perform hierarchical clustering
    Z = linkage(condensed_dist, method="average")

    # Plot dendrogram for visualization
    if plot:
        fig, ax = plt.subplots(figsize=(10, 5))
        dendrogram(Z, labels=abs_corr.columns, leaf_rotation=90, ax=ax)
        ax.set_title(f"Hierarchical Clustering Dendrogram (1 - |{corr_method.title()} r| distance)")
        ax.set_xlabel("Tasks")
        # Draw a horizontal dotted line at the cutoff distance, and label it "cutoff"
        ax.axhline(y=clustering_cutoff, color="red", linestyle="dotted", linewidth=1.5, label="cutoff")
        ax.text(
            len(abs_corr.columns)-1, 
            clustering_cutoff + 0.01, 
            "cutoff", 
            color="red", 
            va="bottom", 
            ha="right",
            fontsize=10,
            fontweight="bold"
        )
        ax.set_ylabel("Distance (1 - |r|)")
        plt.tight_layout()
    else:
        fig = None

    # Cluster labels
    cluster_labels = fcluster(Z, t=clustering_cutoff, criterion='distance')

    # Group the tasks by cluster
    groups = defaultdict(list)
    for idx, cluster_id in enumerate(cluster_labels):
        groups[cluster_id].append(abs_corr.columns[idx])

    return dict(groups), fig


if __name__ == "__main__":
    args = parse_args()
    assert os.path.exists(args.input_folder), "Input folder does not exist."
    assert os.path.exists(os.path.join(args.input_folder, "train.csv")), "train.csv does not exist in the input folder."
    assert os.path.exists(os.path.join(args.input_folder, "val.csv")), "val.csv does not exist in the input folder."
    assert os.path.exists(os.path.join(args.input_folder, "test.csv")), "test.csv does not exist in the input folder."

    train_df = pd.read_csv(os.path.join(args.input_folder, "train.csv"))
    val_df = pd.read_csv(os.path.join(args.input_folder, "val.csv"))
    test_df = pd.read_csv(os.path.join(args.input_folder, "test.csv"))

    train_val_df = pd.concat([train_df, val_df], ignore_index=True)

    assert args.smiles_column in train_val_df.columns, f"{args.smiles_column} column not found in the data."
    numeric_df = train_val_df.drop(columns=[args.smiles_column])

    if args.clustering_method == "hierarchical":
        groups, fig = hierarchical_clustering(numeric_df, corr_method=args.corr_method, clustering_cutoff=args.hierarchical_cutoff, plot=True)
    else:
        raise ValueError(f"Invalid clustering method: {args.clustering_method}")

    print(f"Number of groups: {len(groups)}")
    for group_id, group_tasks in groups.items():
        print(f"Group {group_id}: {group_tasks}")

    if fig is not None:
        print(f"Saving dendrogram to hierarchical_clustering_dendrogram.png")
        plt.savefig("hierarchical_clustering_dendrogram.png")

    groups = groups.values()

    reordered_train_df = reorder_columns(train_df, groups, args.smiles_column)
    reordered_val_df = reorder_columns(val_df, groups, args.smiles_column)
    reordered_test_df = reorder_columns(test_df, groups, args.smiles_column)

    assert reordered_train_df.columns.tolist() == reordered_val_df.columns.tolist() == reordered_test_df.columns.tolist(), "The columns of the reordered dataframes are not the same."
    print(f"Reordered dataframe columns: {reordered_train_df.columns.tolist()}")

    print(f"Saving reorder files to {args.output_folder}")
    if not os.path.exists(args.output_folder):
        os.makedirs(args.output_folder)

    reordered_train_df.to_csv(os.path.join(args.output_folder, "train.csv"), index=False)
    reordered_val_df.to_csv(os.path.join(args.output_folder, "val.csv"), index=False)
    reordered_test_df.to_csv(os.path.join(args.output_folder, "test.csv"), index=False)

    # Create and print the task group index
    task_group_index = [[idx] * len(group) for idx, group in enumerate(groups)]
    task_group_index = [i for group in task_group_index for i in group]

    print(f"Use as --task_groups: {' '.join(str(i) for i in task_group_index)}")





    