# Microwave Imaging Framework

A desktop app for microwave breast-imaging research. It takes raw scan data, cleans the signal, and reconstructs an image that shows where a strong reflection, such as a tumor in a test phantom, is located.

This is a research and learning project. It is not a medical device and must not be used for diagnosis.

![The preprocessing screen, showing plots of the bundled sample signal](docs/preprocessing.png)

*The preprocessing step, running on the bundled sample file.*

## How it works

```mermaid
flowchart LR
    A["Load and validate<br/>.mat or .s2p"] --> B["Clean the signal<br/>S21 preprocessing"] --> C["Reconstruct the image<br/>DAS, DMAS, DMAS-D4"] --> D["Find the region<br/>of interest"]
```

1. **Data acquisition:** loads MATLAB (`.mat`) and Touchstone (`.s2p`) files, including scans from the UM-BMID dataset, and checks them for problems.
2. **Preprocessing:** filters and calibrates the signal and removes clutter. Data that is already clean passes straight through.
3. **Reconstruction:** builds the image with one of three beamforming methods, then marks the region of interest.

## Quick start

These commands are for Windows PowerShell.

```powershell
git clone https://github.com/Alwin1122/microwave.git
cd microwave/project
python -m venv .venv_local
.\.venv_local\Scripts\activate
pip install -r requirements.txt
python main.py
```

To try it without your own data, load `datasets/sample_touchstone.s2p`.

Run the tests from the `project` folder:

```powershell
python -m unittest discover -s tests -v
```

## Built with

Python, PySide6, NumPy, SciPy, pandas, scikit-rf, h5py and Matplotlib.

## Learn more

- [Full guide](project/README.md): demos, folder structure, flowcharts and module notes
- [Project progress](project/docs/PROJECT_PROGRESS.md): what has been built and what comes next
- [UM-BMID development steps](project/docs/BMID_DEVELOPMENT_STEPS.md): dataset integration and experiment log
