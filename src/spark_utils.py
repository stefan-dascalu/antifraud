from pyspark.sql import SparkSession


def get_spark_session(app_name: str = "antifraud-pipeline") -> SparkSession:
    """build and return a local spark session configured for local execution."""
    # create spark session using all local cpu cores
    session = (
        SparkSession.builder.appName(app_name)
        .master("local[*]")
        .config("spark.driver.memory", "4g")
        .config("spark.sql.shuffle.partitions", "4")
        .getOrCreate()
    )

    # set log level to avoid spamming the console with info logs
    session.sparkContext.setLogLevel("WARN")

    return session
