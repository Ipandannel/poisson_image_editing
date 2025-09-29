# Poisson Image Editing Toolkit

This project is a Python toolkit that implements **Poisson Image Editing** techniques using OpenCV, Matplotlib, and SciPy.  
It provides interactive tools for region filling, seamless cloning, and texture flattening with polygon selection.

---

## ✨ Features
- **Task 1 – Region Filling (Greyscale):** fill/remove regions via Laplace interpolation.  
- **Task 2 – Seamless Cloning (Greyscale):** import/mix gradients for natural pasting.  
- **Task 3 – Seamless Cloning (Colour):** colour version of seamless cloning.  
- **Task 4 – Texture Flattening (Colour):** edge-aware smoothing while preserving structures.  
- Interactive polygon selection using `matplotlib.widgets.PolygonSelector`.  
- Automatic saving of results under `Results/TaskX/` with incrementing filenames.  

---

## 📦 Requirements
- Python **3.9+**
- Libraries:
  - `opencv-python`
  - `numpy`
  - `matplotlib`
  - `scipy`
  - `tkinter` (for file selection dialogs, usually bundled with Python)

### Install dependencies
```bash
# (optional) create a virtual environment
python -m venv .venv
# activate it
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

# install requirements
pip install opencv-python numpy matplotlib scipy
