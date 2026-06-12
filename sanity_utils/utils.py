from collections import namedtuple
from cycler import cycler
from matplotlib import pyplot as plt
import os


Stats = namedtuple("Stats", ["min", "max", "mean", "var", "count"])


_style_dict = {
    "axes.labelsize" : 16,
    "axes.titlesize" : 19,
    "xtick.labelsize" : 16,
    "ytick.labelsize" : 16,
    "legend.fontsize" : 16,
    "legend.frameon" : True,
    "legend.framealpha" : 0.8,
    "figure.titlesize" : 24,
    "figure.titleweight" : "bold",
    "legend.loc" : "upper right",
    # Fixed color cycle: first plotted series black, second red.
    "axes.prop_cycle" : cycler(color=["black", "red"]),
    # Plain white background (ggplot's base is grey), with a solid black
    # boundary drawn around the axes view.
    "figure.facecolor" : "white",
    "axes.facecolor" : "white",
    "axes.edgecolor" : "black",
    "axes.linewidth" : 1.0,
    "axes.spines.top" : True,
    "axes.spines.right" : True,
    "axes.spines.left" : True,
    "axes.spines.bottom" : True,
    "savefig.dpi" : "figure",
    "figure.dpi" : 800,
    "savefig.bbox" : "tight",
    "savefig.transparent" : False
}


def custom_plt_style():
    """
    Configures matplotlib.pyplot to use a specific style.
    """
    plt.style.use([
        "ggplot",
        _style_dict
    ])

