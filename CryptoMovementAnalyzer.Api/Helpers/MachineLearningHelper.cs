using CryptoMovementAnalyzer.Api.Models;
using Microsoft.ML;
using Microsoft.ML.Data;
using System.Diagnostics;

namespace CryptoMovementAnalyzer.Api.Helpers
{
    public class CrossValidationResult
    {
        public string Algorithm { get; set; } = string.Empty;
        public bool IncludeVolume { get; set; }
        public double AccuracyMean { get; set; }
        public double AccuracyStd { get; set; }
        public double MacroPrecisionMean { get; set; }
        public double MacroPrecisionStd { get; set; }
        public double MacroRecallMean { get; set; }
        public double MacroRecallStd { get; set; }
        public double MacroF1Mean { get; set; }
        public double MacroF1Std { get; set; }
        public double PrAucMean { get; set; }
        public double PrAucStd { get; set; }
        public double RocAucMean { get; set; }
        public double DurationSeconds { get; set; }
    }

    public class DetailedEvaluationMetrics
    {
        public double Accuracy { get; set; }
        public double MacroPrecision { get; set; }
        public double MacroRecall { get; set; }
        public double MacroF1 { get; set; }
        public double PositivePrecision { get; set; }
        public double PositiveRecall { get; set; }
        public double PositiveF1 { get; set; }
        public double PrAuc { get; set; }
        public double RocAuc { get; set; }
        public int TP { get; set; }
        public int FN { get; set; }
        public int FP { get; set; }
        public int TN { get; set; }
    }

    /// <summary>
    /// Makine öğrenmesi işlemleri (Zaman Sıralı Çapraz Doğrulama, RobustScaler, Metrik Hesabı) için yardımcı sınıf.
    /// </summary>
    public static class MachineLearningHelper
    {
        /// <summary>
        /// Eski /run-advanced-models uç noktası ile geriye dönük uyumluluk için korunmuştur.
        /// </summary>
        public static (double Accuracy, double Precision, double Recall, double F1) RunTimeSeriesCrossValidation(
            MLContext mlContext, List<CryptoModelInput> trainDataList, string algorithm)
        {
            int k = 5;
            int foldSize = trainDataList.Count / (k + 1);
            double totalAcc = 0, totalPrec = 0, totalRec = 0, totalF1 = 0;

            for (int i = 1; i <= k; i++)
            {
                var currentTrain = trainDataList.Take(i * foldSize).ToList();
                var currentVal = trainDataList.Skip(i * foldSize).Take(foldSize).ToList();

                var trainData = mlContext.Data.LoadFromEnumerable(currentTrain);
                var valData = mlContext.Data.LoadFromEnumerable(currentVal);

                var pipeline = BuildPipeline(mlContext, algorithm, includeVolume: true);
                var model = pipeline.Fit(trainData);
                var predictions = model.Transform(valData);
                var metrics = mlContext.BinaryClassification.EvaluateNonCalibrated(predictions, labelColumnName: "Label");

                totalAcc += SafeMetric(metrics.Accuracy);
                totalPrec += SafeMetric(metrics.PositivePrecision);
                totalRec += SafeMetric(metrics.PositiveRecall);
                totalF1 += SafeMetric(metrics.F1Score);
            }

            return (totalAcc / k, totalPrec / k, totalRec / k, totalF1 / k);
        }

        /// <summary>
        /// Hocanın tüm yönergelerine uygun: Katman içi sızıntısız RobustScaler, 5 Katlı Forward Chaining CV,
        /// Volume'lu/Volume'suz özellik seçimi, gerçek Macro metrikler, PR-AUC ve çalışma süresi hesabı.
        /// </summary>
        public static CrossValidationResult RunFullTimeSeriesCrossValidation(
            MLContext mlContext,
            List<CryptoModelInput> rawTrainDataList,
            string algorithm,
            bool includeVolume,
            int k = 5)
        {
            var stopwatch = Stopwatch.StartNew();
            int foldSize = rawTrainDataList.Count / (k + 1);

            var accList = new List<double>();
            var macroPrecList = new List<double>();
            var macroRecList = new List<double>();
            var macroF1List = new List<double>();
            var prAucList = new List<double>();
            var rocAucList = new List<double>();

            for (int i = 1; i <= k; i++)
            {
                // Orijinal veriyi bozmamak ve her katmanda sıfırdan sızıntısız ölçekleme yapmak için klonluyoruz
                var currentTrain = CloneList(rawTrainDataList.Take(i * foldSize));
                var currentVal = CloneList(rawTrainDataList.Skip(i * foldSize).Take(foldSize));

                // RobustScaler YALNIZCA bu katmanın eğitim verisinden (currentTrain) öğrenilir
                ApplyRobustScaler(currentTrain, currentVal);

                var trainData = mlContext.Data.LoadFromEnumerable(currentTrain);
                var valData = mlContext.Data.LoadFromEnumerable(currentVal);

                var pipeline = BuildPipeline(mlContext, algorithm, includeVolume);
                var model = pipeline.Fit(trainData);
                var predictions = model.Transform(valData);
                var rawMetrics = mlContext.BinaryClassification.EvaluateNonCalibrated(predictions, labelColumnName: "Label");

                var detailed = ComputeDetailedMetrics(rawMetrics);
                accList.Add(detailed.Accuracy);
                macroPrecList.Add(detailed.MacroPrecision);
                macroRecList.Add(detailed.MacroRecall);
                macroF1List.Add(detailed.MacroF1);
                prAucList.Add(detailed.PrAuc);
                rocAucList.Add(detailed.RocAuc);
            }

            stopwatch.Stop();

            return new CrossValidationResult
            {
                Algorithm = algorithm,
                IncludeVolume = includeVolume,
                AccuracyMean = accList.Average(),
                AccuracyStd = StatisticsHelper.CalculateStandardDeviation(accList),
                MacroPrecisionMean = macroPrecList.Average(),
                MacroPrecisionStd = StatisticsHelper.CalculateStandardDeviation(macroPrecList),
                MacroRecallMean = macroRecList.Average(),
                MacroRecallStd = StatisticsHelper.CalculateStandardDeviation(macroRecList),
                MacroF1Mean = macroF1List.Average(),
                MacroF1Std = StatisticsHelper.CalculateStandardDeviation(macroF1List),
                PrAucMean = prAucList.Average(),
                PrAucStd = StatisticsHelper.CalculateStandardDeviation(prAucList),
                RocAucMean = rocAucList.Average(),
                DurationSeconds = Math.Round(stopwatch.Elapsed.TotalSeconds, 2)
            };
        }

        /// <summary>
        /// Seçilen algoritma ve özellik seti (OHLCV veya OHLC) için ML.NET eğitim hattını oluşturur.
        /// </summary>
        public static IEstimator<ITransformer> BuildPipeline(MLContext mlContext, string algorithm, bool includeVolume)
        {
            string[] featureColumns = includeVolume
                ? new[] { "Open", "High", "Low", "Close", "Volume" }
                : new[] { "Open", "High", "Low", "Close" };

            var pipeline = mlContext.Transforms.Concatenate("Features", featureColumns);

            return algorithm switch
            {
                "LogisticRegression" => pipeline.Append(
                    mlContext.BinaryClassification.Trainers.SdcaLogisticRegression(
                        labelColumnName: "Label", featureColumnName: "Features")),

                // Tekil Karar Ağacı (numberOfTrees: 1 ile tek CART ağacı kurulur)
                "DecisionTree" => pipeline.Append(
                    mlContext.BinaryClassification.Trainers.FastTree(
                        labelColumnName: "Label", featureColumnName: "Features",
                        numberOfTrees: 1, numberOfLeaves: 20, minimumExampleCountPerLeaf: 10)),

                "SVM" => pipeline.Append(
                    mlContext.BinaryClassification.Trainers.LinearSvm(
                        labelColumnName: "Label", featureColumnName: "Features")),

                "RandomForest" => pipeline.Append(
                    mlContext.BinaryClassification.Trainers.FastForest(
                        labelColumnName: "Label", featureColumnName: "Features")),

                "XGBoost" or "LightGBM" => pipeline.Append(
                    mlContext.BinaryClassification.Trainers.LightGbm(
                        labelColumnName: "Label", featureColumnName: "Features")),

                _ => throw new ArgumentException($"Desteklenmeyen algoritma: {algorithm}")
            };
        }

        /// <summary>
        /// ML.NET ConfusionMatrix üzerinden hem Pozitif (Yükseliş) hem Negatif (Düşüş) sınıflarını
        /// eşit ağırlıkla değerlendiren gerçek Macro Precision, Macro Recall ve Macro F1 metriklerini hesaplar.
        /// </summary>
        public static DetailedEvaluationMetrics ComputeDetailedMetrics(BinaryClassificationMetrics metrics)
        {
            var cm = metrics.ConfusionMatrix;

            // ML.NET ConfusionMatrix: Satır = Gerçek (0: Pozitif, 1: Negatif), Sütun = Tahmin (0: Pozitif, 1: Negatif)
            double tp = cm.Counts[0][0];
            double fn = cm.Counts[0][1];
            double fp = cm.Counts[1][0];
            double tn = cm.Counts[1][1];
            double total = tp + tn + fp + fn;

            double accuracy = total > 0 ? (tp + tn) / total : 0;

            double posPrec = (tp + fp) > 0 ? tp / (tp + fp) : 0;
            double posRec = (tp + fn) > 0 ? tp / (tp + fn) : 0;
            double posF1 = (posPrec + posRec) > 0 ? 2 * posPrec * posRec / (posPrec + posRec) : 0;

            double negPrec = (tn + fn) > 0 ? tn / (tn + fn) : 0;
            double negRec = (tn + fp) > 0 ? tn / (tn + fp) : 0;
            double negF1 = (negPrec + negRec) > 0 ? 2 * negPrec * negRec / (negPrec + negRec) : 0;

            return new DetailedEvaluationMetrics
            {
                Accuracy = accuracy,
                MacroPrecision = (posPrec + negPrec) / 2.0,
                MacroRecall = (posRec + negRec) / 2.0,
                MacroF1 = (posF1 + negF1) / 2.0,
                PositivePrecision = posPrec,
                PositiveRecall = posRec,
                PositiveF1 = posF1,
                PrAuc = SafeMetric(metrics.AreaUnderPrecisionRecallCurve),
                RocAuc = SafeMetric(metrics.AreaUnderRocCurve),
                TP = (int)tp,
                FN = (int)fn,
                FP = (int)fp,
                TN = (int)tn
            };
        }

        public static List<CryptoModelInput> CloneList(IEnumerable<CryptoModelInput> source)
        {
            return source.Select(x => new CryptoModelInput
            {
                Open = x.Open,
                High = x.High,
                Low = x.Low,
                Close = x.Close,
                Volume = x.Volume,
                Label = x.Label
            }).ToList();
        }

        /// <summary>
        /// Medyan ve IQR istatistiklerini YALNIZCA trainData üzerinden öğrenip her iki kümeye uygular.
        /// </summary>
        public static void ApplyRobustScaler(List<CryptoModelInput> trainData, List<CryptoModelInput> testData)
        {
            var openStats = GetRobustStats(trainData.Select(x => (double)x.Open));
            var highStats = GetRobustStats(trainData.Select(x => (double)x.High));
            var lowStats = GetRobustStats(trainData.Select(x => (double)x.Low));
            var closeStats = GetRobustStats(trainData.Select(x => (double)x.Close));
            var volumeStats = GetRobustStats(trainData.Select(x => (double)x.Volume));

            TransformRobust(trainData, openStats, highStats, lowStats, closeStats, volumeStats);
            TransformRobust(testData, openStats, highStats, lowStats, closeStats, volumeStats);
        }

        private static void TransformRobust(List<CryptoModelInput> data,
            (double Median, double IQR) open, (double Median, double IQR) high,
            (double Median, double IQR) low, (double Median, double IQR) close, (double Median, double IQR) volume)
        {
            foreach (var item in data)
            {
                item.Open = (float)((item.Open - open.Median) / open.IQR);
                item.High = (float)((item.High - high.Median) / high.IQR);
                item.Low = (float)((item.Low - low.Median) / low.IQR);
                item.Close = (float)((item.Close - close.Median) / close.IQR);
                item.Volume = (float)((item.Volume - volume.Median) / volume.IQR);
            }
        }

        private static (double Median, double IQR) GetRobustStats(IEnumerable<double> data)
        {
            var sorted = data.OrderBy(x => x).ToList();
            double q1 = StatisticsHelper.CalculatePercentile(sorted, 0.25);
            double median = StatisticsHelper.CalculatePercentile(sorted, 0.50);
            double q3 = StatisticsHelper.CalculatePercentile(sorted, 0.75);
            double iqr = q3 - q1;
            if (iqr == 0) iqr = 1e-10;
            return (median, iqr);
        }

        private static double SafeMetric(double value) => double.IsNaN(value) || double.IsInfinity(value) ? 0.0 : value;
    }
}