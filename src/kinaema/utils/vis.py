# ----------------------------------------------------------
# Kinaema
# Copyright (c) 2026-present NAVER Corp.
#
# This source code is licensed under the terms found in the
# LICENSE file in the root directory of this source tree.
# ----------------------------------------------------------

import os

import numpy as np
from matplotlib import pyplot as plt
from torchvision.utils import save_image


def plot_arr(arr: np.ndarray, save_path: str, dpi: int = 300):
    plt.close()
    plt.figure()
    plt.plot(arr)
    plt.grid()
    plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
    np.save(save_path.replace(".png", ".npy"), arr)


def plot_histogram(
    data,
    save_path,
    bins=10,
    color="blue",
    edgecolor="black",
    title="Histogram",
    xlabel="Value",
    ylabel="Frequency",
):
    """
    Plots a histogram of the given NumPy array.

    Parameters:
    - data (np.ndarray): The input data array.
    - bins (int or sequence, optional): Number of bins or bin edges. Default is 10.
    - color (str, optional): Color of the bars. Default is 'blue'.
    - edgecolor (str, optional): Color of the bin edges. Default is 'black'.
    - title (str, optional): Title of the histogram. Default is 'Histogram'.
    - xlabel (str, optional): Label for the x-axis. Default is 'Value'.
    - ylabel (str, optional): Label for the y-axis. Default is 'Frequency'.

    Returns:
    - None
    """
    if not isinstance(data, np.ndarray):
        raise TypeError("Input data must be a NumPy array.")

    plt.figure(figsize=(8, 6))
    plt.hist(data, bins=bins, color=color, edgecolor=edgecolor, density=True)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def save_batched_image(image, save_path, nrow=8, padding=3, normalize=True):
    """
    Save a batch of images to a grid.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    kwargs = {
        "nrow": nrow,
        "padding": padding,
        "normalize": normalize,
        "scale_each": normalize,
        "pad_value": 255,
    }

    save_image(image, save_path, **kwargs)
