# CatDB: Data-catalog-guided, LLM-based Generation of Data-centric ML Pipelines

CatDB uses LLMs to generate machine learning pipelines for a given dataset. The pipelines cover data cleaning, data augmentation, feature engineering and model selection. CatDB guides the LLM with rules that it derives from the data catalog. It also validates each pipeline and fixes its errors.

**Paper:** [CatDB: Data-catalog-guided, LLM-based Generation of Data-centric ML Pipelines](https://www.vldb.org/pvldb/vol18/p2639-fathollahzadeh.pdf), PVLDB 18(8), 2025. [SIGMOD 2025 demo](https://doi.org/10.1145/3722212.3725097)

**Main result:** Accuracy comparable to or better than existing LLM-based systems and AutoML tools, and up to orders of magnitude faster on large datasets.

[Installation](#installation) | [Quickstart](#quickstart) | [Publications](#publications)

![CatDB workflow](images/workflow.png)

Resource        | Links
----------------|------
**Quick Start** | [Install and Quick Start](#Installation)
**PVLDB v18 2025 Reproducibility:** | [Execute experiments with a range of datasets and compare the results to baselines](https://github.com/CoDS-GCS/CatDB/tree/main/Experiments)


## Installation
* Install Data Profiling:
    ```
    pip install -U git+https://github.com/CoDS-GCS/CatDB.git@dataprofiling --quiet 
    ```
* Install CatDB:
    ```
    pip install -U git+https://github.com/CoDS-GCS/CatDB.git --quiet 
    ```
* Install and Config Apache Spark:
    ```
    wget -q https://archive.apache.org/dist/spark/spark-3.5.3/spark-3.5.3-bin-hadoop3.tgz -O spark-3.5.3-bin-hadoop3.tgz
    tar xf spark-3.5.3-bin-hadoop3.tgz
    os.environ["SPARK_HOME"] = "spark-3.5.3-bin-hadoop3/"
    os.environ["PYSPARK_PYTHON"] = "python"
    ```    
## Quickstart
* Generate ML pipeline for `adult` dataset (`binary` classification with `income` target attribute):
```python
from catdb import config, create_report, generate_pipeline, prepare_dataset
from dataprofiling import build_catalog

cfg = config(model="gpt-4o", API_key="...", iteration=5)

data = prepare_dataset(path="adult.csv", task_type="binary", target_attribute="income")

catalog = build_catalog(data=data, categorical_ratio=0.05, n_workers=1 ,max_memory=10)

pipeline = generate_pipeline(catalog, cfg)

```

## Quickstart on Colab Notebook and Demo Video
Try out our [Colab Notebook](https://colab.research.google.com/drive/1L7UgxX4AbMvp8N4BwofymA54NuuxOM1C) and [Demo Video](https://youtu.be/6Cl7B6ZHAOM?si=L4o6IJB3mmwYEnNr) that demonstrates our APIs!

## Publications

```bibtex
@article{DBLP:journals/pvldb/FathollahzadehMB25,
  author       = {Saeed Fathollahzadeh and
                  Essam Mansour and
                  Matthias Boehm},
  title        = {CatDB: Data-catalog-guided, LLM-based Generation of Data-centric {ML} Pipelines},
  journal      = {Proc. {VLDB} Endow.},
  volume       = {18},
  number       = {8},
  pages        = {2639--2652},
  year         = {2025},
  url          = {https://www.vldb.org/pvldb/vol18/p2639-fathollahzadeh.pdf}
}
```

```bibtex
@inproceedings{DBLP:conf/sigmod/Fathollahzadeh025,
  author       = {Saeed Fathollahzadeh and
                  Essam Mansour and
                  Matthias Boehm},
  title        = {Demonstrating CatDB: LLM-based Generation of Data-centric {ML} Pipelines},
  booktitle    = {{SIGMOD/PODS} 2025, Berlin, Germany, June 22-27, 2025},
  pages        = {87--90},
  publisher    = {{ACM}},
  year         = {2025},
  url          = {https://doi.org/10.1145/3722212.3725097},
  doi          = {10.1145/3722212.3725097}
}
```

## Contributions
We encourage contributions and bug fixes, please don't hesitate to open a PR or create an issue if you face any bugs.

## Contact
For any questions please contact us:

* **Saeed Fathollahzadeh**: saeed.fathollahzadeh@concordia.ca, s.fathollahzadeh@gmail.com
* **Essam Mansour** : essam.mansour@concordia.ca
* **Matthias Boehm**: matthias.boehm@tu-berlin.de

## License

Copyright 2024 Saeed Fathollahzadeh, Essam Mansour, and Matthias Boehm. Copyright 2026 Concordia Data Systems (CoDS) Lab, Concordia University, and the authors. Licensed under the [Apache License 2.0](LICENSE.txt).
