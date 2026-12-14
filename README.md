
# Surrogate Models for Forward Simulation and Inverse Parameter Identification Using Numerical CPT Data

Code for the paper: *Surrogate models for forward simulation and inverse parameter identification using numerical cone penetration test data.*

PCE surrogate models (built with [UQPyLab](https://www.uqlab.com/)) are trained on numerical CPT simulation data to predict CPT outputs from soil parameters (forward) and recover soil parameters from CPT measurements (inverse). Sobol sensitivity indices are extracted analytically from the PCE coefficients.

---

## Structure

```text
├── data/               - simulation database (not tracked)
├── graphics/           - output figures
├── models/             - saved PCE models
├── src/
│   ├── 1000_forward_model_PCE.ipynb               - forward PCE (full dataset)
│   ├── 1010_inverse_model_PCE.ipynb               - inverse PCE
│   ├── data_loading.py / pce_utils.py / plotting.py / utils.py
│   ├── config.py           - UQPyLab token (not tracked)
│   └── config.example.py   - token template
└── environment.txt
```

## Setup

```bash
python -m venv venv
venv\Scripts\activate        # Windows — or: source venv/bin/activate
pip install -r environment.txt
cp src/config.example.py src/config.py   # then add your UQCloud token
```

Place the simulation database in `data/` before running the notebooks.

## Dependencies

`uqpylab`, `numpy`, `scipy`, `pandas`, `openpyxl`, `scikit-learn`, `matplotlib`, `seaborn`, `jupyterlab`

## Citation

If you use this code in your research, please cite:

> Felić, H., Wijaya, A. E., Melito, G. M., Schweiger, H. F., & Tschuchnigg, F. (2027). Surrogate models for forward simulation and inverse parameter identification using numerical cone penetration test data. *Computers and Geotechnics, 203*, 108749. https://doi.org/10.1016/j.compgeo.2026.108749

**BibTeX:**

```bibtex
@article{FELIC2027108749,
  title   = {Surrogate models for forward simulation and inverse parameter identification using numerical cone penetration test data},
  author  = {Felić, Haris and Wijaya, Andreas Erdian and Melito, Gian Marco and Schweiger, Helmut F. and Tschuchnigg, Franz},
  journal = {Computers and Geotechnics},
  volume  = {203},
  pages   = {108749},
  year    = {2027},
  issn    = {0266-352X},
  doi     = {10.1016/j.compgeo.2026.108749},
  url     = {https://www.sciencedirect.com/science/article/pii/S0266352X26008554}
}
```

## License

See `LICENSE`.
