"""Temporal holdout experiment for the PHP-variant label."""

from pyspark.ml import Pipeline
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import HashingTF, RegexTokenizer, StopWordsRemover
from pyspark.sql import functions as F

from stages import php_variant


def classification_metrics(predictions):
    confusion = {(int(r.label), int(r.prediction)): r["count"]
                 for r in predictions.groupBy("label", "prediction").count().collect()}
    tn, fp, fn, tp = (confusion.get(pair, 0) for pair in ((0, 0), (0, 1), (1, 0), (1, 1)))
    total = tn + fp + fn + tp
    return {
        "test_rows": total, "test_positive": tp + fn,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": tp / max(tp + fp, 1), "recall": tp / (tp + fn),
        "f1": 2 * tp / max(2 * tp + fp + fn, 1),
        "baseline_accuracy": (tn + fp) / total,
        "accuracy": (tp + tn) / total,
        "auprc": BinaryClassificationEvaluator(metricName="areaUnderPR").evaluate(predictions),
        "auroc": BinaryClassificationEvaluator(metricName="areaUnderROC").evaluate(predictions),
    }


def evaluate_model(bronze):
    # Form the label from the HW3 rule. The classifier receives only description text.
    data = bronze.select(
        F.trunc(F.col("published_at").try_cast("date"), "month").alias("month"),
        php_variant().cast("double").alias("label"),
        F.substring(F.regexp_replace(F.coalesce(F.col("description"), F.lit("")),
                                     r"<[^>]+>|&[a-zA-Z]+;", " "), 1, 4000).alias("text"),
    ).where(F.col("month").isNotNull()).cache()
    months = [row.month for row in data.select("month").distinct().orderBy("month").collect()]
    if len(months) < 3:
        raise ValueError("Spark ML needs at least three publication months")
    first_test_month = months[-2]
    training = data.where(F.col("month") < first_test_month)
    test = data.where(F.col("month") >= first_test_month)
    training_totals = {int(r.label): r["count"] for r in training.groupBy("label").count().collect()}
    positive_weight = (training_totals[0] / training_totals[1]) ** 0.5
    weighted_training = training.withColumn("weight", F.when(F.col("label") == 1, positive_weight)
                                               .otherwise(1.0))
    pipeline = Pipeline(stages=[
        RegexTokenizer(inputCol="text", outputCol="words", pattern=r"[^\p{L}\p{N}+#]+", minTokenLength=2),
        StopWordsRemover(inputCol="words", outputCol="terms",
                         stopWords=StopWordsRemover.loadDefaultStopWords("russian")),
        HashingTF(inputCol="terms", outputCol="features", numFeatures=32768, binary=True),
        LogisticRegression(weightCol="weight", maxIter=24, regParam=0.005),
    ])
    model = pipeline.fit(weighted_training)
    # Keep the required full temporal test and also measure performance without exact text repeats.
    training_texts = training.select(F.sha2("text", 256).alias("text_sha")).distinct()
    training_texts = training_texts.withColumn("seen_in_training", F.lit(True))
    predictions = (model.transform(test)
                   .select("label", "prediction", "rawPrediction", F.sha2("text", 256).alias("text_sha"))
                   .join(training_texts, "text_sha", "left").cache())
    overall = classification_metrics(predictions)
    unseen = classification_metrics(predictions.where(F.col("seen_in_training").isNull()))
    result = {
        "training_months": [str(m)[:7] for m in months[:-2]],
        "test_months": [str(m)[:7] for m in months[-2:]],
        "training_rows": sum(training_totals.values()), "training_positive": training_totals[1],
        "positive_weight": positive_weight,
        **overall,
        "test_rows_with_seen_text": overall["test_rows"] - unseen["test_rows"],
        "unseen_text": unseen,
    }
    predictions.unpersist()
    data.unpersist()
    return result
