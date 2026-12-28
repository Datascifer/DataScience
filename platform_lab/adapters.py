"""Optional integrations. Use a separate environment for each framework."""

from .pipeline import generate, run


def airflow_dag():
    from airflow.sdk import dag, task

    @dag(schedule=None, catchup=False)
    def local_etl():
        @task
        def train():
            return run()

        train()

    return local_etl()


def prefect_flow():
    from prefect import flow

    return flow(run)()


def gx_check():
    import great_expectations as gx

    context = gx.get_context(mode="ephemeral")
    source = context.data_sources.add_pandas(name="pandas")
    asset = source.add_dataframe_asset(name="training")
    batch = asset.add_batch_definition_whole_dataframe("all").get_batch(
        batch_parameters={"dataframe": generate()}
    )
    return batch.validate(
        gx.expectations.ExpectColumnValuesToBeInSet(column="label", value_set=[0, 1, 2])
    ).success


def spark():
    from pyspark.sql import SparkSession

    engine = SparkSession.builder.master("local[2]").appName("features").getOrCreate()
    try:
        data = engine.read.csv("outputs/x/source.csv", header=True, inferSchema=True)
        return (
            data.selectExpr("label", "x0*x1 AS interaction")
            .groupBy("label")
            .avg("interaction")
            .collect()
        )
    finally:
        engine.stop()


def ray_means():
    import ray

    ray.init(num_cpus=2, include_dashboard=False)
    try:
        mean = ray.remote(lambda values: float(sum(values) / len(values)))
        return ray.get(
            [mean.remote(g.response.tolist()) for _, g in generate().groupby("label")]
        )
    finally:
        ray.shutdown()
