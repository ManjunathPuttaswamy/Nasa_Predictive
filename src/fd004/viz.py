import numpy as np
import matplotlib.pyplot as plt

# Add plotting helpers as needed
def plot_model_bars(metric_dict):
    names = list(metric_dict.keys())
    rmse = [metric_dict[k]['rmse'] for k in names]
    fig, ax = plt.subplots(figsize=(6,4))
    ax.bar(names, rmse)
    ax.set_title("Validation RMSE")
    ax.grid(True, alpha=0.3)
    return fig
