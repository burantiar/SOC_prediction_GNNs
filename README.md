# Earth observation and artificial intelligence for soil organic carbon monitoring at regional and farm scales

**Natalia Efremova, Weiying Zhao, and Aleksei Unagaev**

This repository accompanies our study of soil organic carbon (SOC) monitoring at two scales. The regional analysis compares graph neural networks for predicting SOC concentration from Earth observation and environmental covariates at 21,244 LUCAS topsoil observations from the 2015 and 2018 surveys. The farm-scale analysis illustrates how spectral clustering and conditioned Latin hypercube sampling can inform the placement of soil sampling locations.

The scripts in this repository cover the regional prediction experiments, including preprocessing, baseline comparisons, graph models, and Kernel SHAP analyses.

| File | Purpose |
|---|---|
| `preprocessing.py` | Load existing dataset, remove exact duplicates, create 50 km blocks, fit training-only preprocessing; shared metrics/output helpers |
| `baselines.py` | Ridge, Random Forest, Extra Trees, XGBoost, MLP, and Ridge regression kriging |
| `pe_gnn.py` | GCN, GraphSAGE, GAT and TransformerConv, with and without positional encoding; shared neural training loop |
| `moran.py` | Training-only local Moran auxiliary target and weights 0.25, 0.5, 0.75 |
| `shap_experiments.py` | Own-node and grouped neighbourhood Kernel SHAP of a specified graph checkpoint |

## Data preprocessing

The input is the already-created LUCAS 2015/2018 covariate CSV. 
The target is `ln(SOC)`, with no offset; SOC must be finite and positive. 
`season` identifies survey year.

## Run

Python 3.11; install `requirements.txt`. PyG's `knn_graph` additionally needs
the optional **torch-cluster** extension compatible with your PyTorch/platform;
follow the official [PyG installation instructions](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html).


```sh
python preprocessing.py /path/to/existing_covariates.csv --output results
python baselines.py --data results/data.joblib --output results/baselines
python pe_gnn.py --data results/data.joblib --output results/graphs
python moran.py --data results/data.joblib --output results/graphs
```

## Citation

If you use this code, please cite the accompanying manuscript.

```bibtex
@article{efremova_soc_monitoring,
  author    = {Efremova, Natalia and Zhao, Weiying and Unagaev, Aleksei},
  title     = {Earth observation and artificial intelligence for soil
               organic carbon monitoring at regional and farm scales},
  journal   = {Scientific Reports},
  publisher = {Nature Portfolio}
}
```

