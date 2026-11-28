import torch
import numpy as np
import matplotlib.pyplot as plt
import scienceplots
from rich.console import Console

from util import (
    select_project,
    select_group,
    select_seed,
    select_device,
    load_model,
    load_study,
    load_best_model,
    evaluate_model,
)


def predict(model, dataset, device, batch_size=256):
    """Predictions and targets for a whole dataset (for custom analysis/plots)."""
    from torch.utils.data import DataLoader
    model.eval()
    preds, targets = [], []
    with torch.inference_mode():
        for x, y in DataLoader(dataset, batch_size=batch_size, shuffle=False):
            preds.append(model(x.to(device)).cpu())
            targets.append(y)
    return torch.cat(preds).numpy(), torch.cat(targets).numpy()


def main():
    console.print("[bold green]Analyzing the model...[/bold green]")
    console.print("Select a project to analyze:")
    project = select_project()
    console.print("Select a group to analyze:")
    group_name = select_group(project)
    console.print("Select a seed to analyze:")
    seed = select_seed(project, group_name)
    console.print("Select a device:")
    device = select_device()
    model, config = load_model(project, group_name, seed)
    model = model.to(device)

    # Load the best model
    # study_name = "Optimize_Template"
    # model, config = load_best_model(project, study_name)
    # device = select_device()
    # model = model.to(device)

    # Validation split: the one used for model selection. Evaluate the held-out
    # test split only for the final, already-selected model
    # (`python -m cli evaluate --split test`).
    _, ds_val, _ = config.load_splits()
    result = evaluate_model(
        model, ds_val, config.create_criterion(), device=device,
        batch_size=config.batch_size, metric_names=config.metrics,
    )
    console.print(f"Validation ({result['n']} samples): {result}")

    preds, targets = predict(model, ds_val, device, config.batch_size)

    # Additional custom analysis can be added here (preds, targets: numpy arrays)
    # ...


if __name__ == "__main__":
    console = Console()
    main()
