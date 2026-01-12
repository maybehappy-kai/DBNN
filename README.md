# DBNN Reproduction

Based on the paper: "Mapping Biological Neuron Dynamics into an Interpretable Two-layer Artificial Neural Network"

## Structure
- `model.py`: DBNN implementation with double-exponential kernels and bilinear integration.
- `train.py`: Training script using Teacher Forcing.
- `test.py`: Autoregressive inference and threshold search.

## Usage
1. Place your data file (e.g., `L5PC.h5`) in the `data/` folder.
2. Install dependencies: `pip install -r requirements.txt`
3. Train: `python train.py`
4. Test: `python test.py`