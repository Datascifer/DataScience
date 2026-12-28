# X | Local data and model operations

From the repository root in a Python 3.12 virtual environment run

```sh
pip install -r requirements-platform.txt
python -m platform_lab.pipeline --track --seed 42
python -m unittest discover -s platform_lab/tests -v
Rscript platform_lab/check.R
uvicorn platform_lab.service:app
```

POST six raw features as JSON to /predict, e.g. `{"features":[0,1,2,3,4,5]}`. The service forms the seventh interaction and returns probabilities in class order 0, 1, 2. Restart after replacing the model. To build the local demonstration image run `docker build -f platform_lab/Dockerfile -t platform-lab .`.

Inspect outputs/x/diagnostics.png and diagnostics.html. Binary logistic regression predicts class 1 independently. One-vs-rest curves use a multiclass model. Micro pools indicators, macro averages class AUCs equally. FPR = FP/(FP+TN), TPR = TP/(TP+FN). The five training folds show pointwise standard deviation, not confidence bounds. The held-out scatterplots show observed and fitted values, residuals, a descriptive PCA projection and raw features. Color denotes class. The deliberately shifted evaluation adds three to feature zero. It tests sensitivity to corrupted inputs with the interaction frozen. Compare accuracy with majority voting, ridge MSE with the training mean and KS distances before and after corruption. The manifest records Python allocations only. Sorting scores costs O(n log n). Why use probabilities? One hard decision cannot trace a threshold curve.

## Optional templates

Use individual environments for each adapter. Run the pipeline before Spark. Install pyspark with Java, ray, prefect or great_expectations and invoke spark(), ray_means(), prefect_flow() or gx_check() from platform_lab.adapters. For Airflow 3 expose dag.py on the DAG path with this repository importable. Use python -m platform_lab.flow run for Metaflow. For DVC initialize a local project and run dvc repro platform. The dbt project under sql expects a local profile named platform_lab with staging.observations loaded from source.csv. Review index costs and dialect examples before use. Run torchrun --standalone --nproc-per-node=2 -m platform_lab.ddp for CPU gradient synchronization.

Cloud files are inert request templates. Supply a training image containing the repository, writable output storage, compute and permissions separately. Vertex /tmp is ephemeral. The demonstration Dockerfile is for local serving. No job submission is included.

[ONNX](https://onnx.ai/sklearn-onnx/) · [Pandera](https://pandera.readthedocs.io/en/stable/dataframe_schemas.html) · [Airflow](https://airflow.apache.org/docs/apache-airflow/stable/tutorial/taskflow.html)
