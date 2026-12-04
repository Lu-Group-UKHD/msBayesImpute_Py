# Mass Spectrometry Bayesian Imputation (msBayesImpute)

msBayesImpute is a versatile framework for handling missing values in Mass Spectrometry proteomic data based on Pyro (a probabilistic progamming language). 
msBayesImpute integrates probabilistic dropout models into Bayesian matrix factorization in a data-driven manner. 
Its advantage is taking into account the mixed patterns of missing at random (MAR) and missing not at random (MNAR).

## Main folder sturcture
```bash
msbayesimputepy 
|---data # one example data (HeLa cell line proteomics data)
|---msbayesimputepy # Python scripts, also name of msBayesImpute Python version
|---msbayesimputepy.egg-info # metadata about the Python package
|---dist # the compressed Python package
|---vignettes # examples of msBayesImpute execution in Python (quick_guide_python.ipynb)
│   README.md 
|   requirements.txt # package dependencies msbayesimputepy needs
```

## Installation
Currently, as the Python package is confidential, only installation locally is feasible. The lab members 
can copy the folder from my labtop. Alternatively, I will push the whole folder to our lab's Github repository soon. 
You can download it there.

<<<<<<< Updated upstream
Install the Python package from the pre-built wheel in the `dist/` folder:

```bash
pip install dist/msbayesimputepy-0.2.0-py3-none-any.whl
```

---

## Getting started

- See the Jupyter notebook in `vignettes/quick_guide_python.ipynb` for a quick start.  
- Example dataset: provided in the `data/` folder (HeLa cell line proteomics).  

---

## Citation

If you use **msBayesImpute** in your research, please cite:  
*He J, et al. bioRxiv (2025). msBayesImpute: A Versatile Framework for Addressing Missing Values in Biomedical Mass Spectrometry Proteomics Data*

---

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20492725.svg)](https://doi.org/10.5281/zenodo.20492725)
=======
### Python package
```r
pip install dist/msbayesimputepy-0.3.0-py3-none-any.whl
```

>>>>>>> Stashed changes
