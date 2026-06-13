# Google Colab Setup In VS Code

Use these steps to run `f1_weekend_predictions.ipynb` on a Colab GPU without
opening the notebook in a browser.

## Requirements

- VS Code
- The official **Google Colab** extension
- The **Jupyter** extension
- A Google account with Colab access

Sign in to the Google Colab extension with the Google account that owns the
Colab Pro subscription.

## Create A GPU Runtime

1. Open `f1_weekend_predictions.ipynb` in VS Code.
2. Click the kernel name in the upper-right corner of the notebook.
3. Choose **Select Another Kernel**.
4. Choose **Colab**.
5. Choose **New Colab Server**.
6. Select **GPU** as the accelerator.
7. Request **H100** for the fastest option shown by the extension.
8. Select **High-RAM** when the workload needs it.
9. Select the latest runtime version.
10. Enter an optional server name and finish creating the server.
11. Select **Python 3** if VS Code asks which kernel to use on the server.

GPU availability is not guaranteed. For example, Colab may assign an A100 when
an H100 is unavailable. Read the Colab notification after connecting to see the
GPU that was actually assigned.

Avoid **Auto Connect** when you want to choose the accelerator yourself. Auto
Connect may attach the notebook to a CPU runtime.

## Verify The Assigned GPU

Run this in a temporary notebook cell:

```python
!nvidia-smi
```

For PyTorch, this also prints the device name:

```python
import torch

print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
```

## Monitor Usage

The Colab status area in VS Code shows the number of active sessions and the
current compute-unit rate. Keep only the runtime used by the notebook; every
active runtime can continue consuming compute units.

## Stop An Unused Runtime

1. Open the VS Code Command Palette with `Cmd+Shift+P` on macOS or
   `Ctrl+Shift+P` on Windows/Linux.
2. Run **Colab: Remove Server**.
3. Select the unused server.
4. Confirm its removal if prompted.

Removing a server terminates that Colab runtime. Variables, installed packages,
and files stored only in `/content` are deleted. Download prediction outputs or
copy them to Google Drive before removing a runtime.

## Reconnect Later

Open the notebook's kernel selector, choose **Colab**, and select an existing
server if it is still running. Otherwise, create a new GPU server with the
steps above. A new server starts with fresh memory and must reinstall the
notebook dependencies.

## Quarto Reports

Quarto must be installed inside the runtime that executes the notebook. A
Quarto installation on your Mac is not visible to a Colab runtime whose files
live under `/content`.

The notebook's first code cell installs Quarto conditionally when connected to
Colab. After creating or reconnecting to a Colab server:

1. Run the dependency cell.
2. Confirm that it prints a Quarto executable path.
3. Run the model cells.
4. Rerun the final report cell after qualifying or race results become
   available.

Colab servers are temporary, so a newly created server must install Quarto
again. An existing server only needs the installation once.

## Download Generated Files

When the notebook uses a Colab kernel, it mounts Google Drive before defining
the output directory. New artifacts are written directly to:

`My Drive/f1-race-predictions/outputs`

Run the notebook's final export cell after generating the report. It also
rescues artifacts from the temporary `/content/outputs` directory, copies them
to the Drive folder, verifies their sizes and creates one ZIP bundle.

## Troubleshooting

- If **Colab** is missing from the kernel list, confirm that both the Google
  Colab and Jupyter extensions are enabled, then reload VS Code.
- If the requested GPU is unavailable, accept the assigned fallback or remove
  the server and try again later.
- If code is still running on CPU, verify the selected notebook kernel and run
  `!nvidia-smi`.
- If imports disappear after reconnecting, rerun the notebook's dependency
  installation cell because Colab runtimes are temporary.
- If a report says Quarto is unavailable and its path starts with `/content`,
  rerun the dependency cell in that same Colab kernel, then rerun the report
  cell.
