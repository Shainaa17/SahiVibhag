export const MINISTRIES = [
  { name: "Agriculture", hiTotal: 178, paTotal: 43 },
  { name: "Health", hiTotal: 174, paTotal: 45 },
  { name: "Railways", hiTotal: 170, paTotal: 43 },
  { name: "Education", hiTotal: 177, paTotal: 45 },
  { name: "Finance", hiTotal: 183, paTotal: 45 },
  { name: "Road Transport", hiTotal: 177, paTotal: 37 },
  { name: "Rural Development", hiTotal: 175, paTotal: 22 },
  { name: "Labour", hiTotal: 171, paTotal: 36 },
];

export const DATASET_STATS = {
  hindiTotal: 1405,
  hindiTrain: 897,
  hindiVal: 249,
  hindiTest: 259,
  punjabiTotal: 316,
  trainWindow: "2023–2025",
  valWindow: "Jan–Jun 2026",
  testWindow: "Jul–Dec 2026",
  source: "Press Information Bureau (PIB), Government of India",
};

export const BEST_MODEL_METRICS = {
  name: "Naive Bayes (ComplementNB)",
  features: "BoW (12,562 features, alpha=1.0)",
  accuracy: 94.59,
  macroF1: 94.58,
  weightedF1: 94.59,
  rocAuc: 99.63,
  trainTime: 0.328,
  inferenceTime: 0.0013,
};

export const LEADERBOARD = [
  { model: "Naive Bayes (ComplementNB)", type: "ML", accuracy: 0.9459, macroF1: 0.9458, weightedF1: 0.9459, rocAuc: 0.9963, trainTime: 0.328 },
  { model: "Logistic Regression", type: "ML", accuracy: 0.9305, macroF1: 0.9304, weightedF1: 0.9305, rocAuc: 0.9945, trainTime: 6.873 },
  { model: "SVM (LinearSVC)", type: "ML", accuracy: 0.9305, macroF1: 0.9301, weightedF1: 0.9306, rocAuc: 0.9919, trainTime: 0.821 },
  { model: "Random Forest", type: "ML", accuracy: 0.9035, macroF1: 0.9023, weightedF1: 0.9033, rocAuc: 0.9943, trainTime: 26.241 },
  { model: "DNN - RMSProp", type: "DNN", accuracy: 0.8996, macroF1: 0.8983, weightedF1: 0.9004, rocAuc: 0.9905, trainTime: 3.145 },
  { model: "DNN - Best Config (reg.)", type: "DNN", accuracy: 0.8919, macroF1: 0.8912, weightedF1: 0.8917, rocAuc: 0.9868, trainTime: 0.343 },
  { model: "DNN - Adam", type: "DNN", accuracy: 0.8726, macroF1: 0.8707, weightedF1: 0.8728, rocAuc: 0.9865, trainTime: 3.812 },
  { model: "DNN - Momentum", type: "DNN", accuracy: 0.8456, macroF1: 0.8439, weightedF1: 0.8456, rocAuc: 0.9824, trainTime: 1.952 },
  { model: "Decision Tree", type: "ML", accuracy: 0.7954, macroF1: 0.7982, weightedF1: 0.7980, rocAuc: 0.9095, trainTime: 1.847 },
  { model: "DNN - Mini-Batch GD", type: "DNN", accuracy: 0.7954, macroF1: 0.7922, weightedF1: 0.7940, rocAuc: 0.9704, trainTime: 1.805 },
  { model: "KNN (SVD-250)", type: "ML", accuracy: 0.6950, macroF1: 0.6985, weightedF1: 0.7024, rocAuc: 0.9264, trainTime: 13.033 },
];

export const EXPERIMENT_FIGURES = [
  {
    file: "04_optimizer_convergence.png",
    title: "Optimizer Convergence",
    tag: "Optimization",
    note: "Controlled 40-epoch comparison on identical initial weights. RMSProp achieved the highest test Macro F1 (0.8983); Adam reached the lowest final validation loss (0.3843).",
  },
  {
    file: "06_activations.png",
    title: "Activation Function Comparison",
    tag: "Activations",
    note: "Sigmoid (Xavier init) led validation Macro F1 (0.9445, val loss 0.2588), ahead of Tanh (0.9329), Leaky ReLU (0.8872), and ReLU (0.8867).",
  },
  {
    file: "07_learning_rate.png",
    title: "Learning Rate Sweep",
    tag: "Tuning",
    note: "Adam with lr=0.001 produced the lowest, smoothest validation loss. lr=0.1 diverged (0.0294 Macro F1) and lr=0.0001 underfit (0.7292).",
  },
  {
    file: "08_batch_size.png",
    title: "Batch Size Sweep",
    tag: "Tuning",
    note: "Batch size 64 reached the highest validation Macro F1 (0.8905), while batch size 16 achieved the lowest validation loss (0.3752).",
  },
  {
    file: "05_train_vs_val_loss.png",
    title: "Overfitting Analysis (Train vs Val Loss)",
    tag: "Regularization",
    note: "Unregularized baseline diverges after early epochs; Combined (L2 + Dropout + Early Stopping) stops at epoch 33 with a smaller generalization gap (0.0643 vs 0.1004).",
  },
  {
    file: "09_regularization.png",
    title: "Regularization Comparison",
    tag: "Regularization",
    note: "Inverted Dropout (0.4) achieved the highest test Macro F1 (0.9142, +0.0422 over the unregularized baseline of 0.8720).",
  },
  {
    file: "12_confusion_matrices.png",
    title: "Confusion Matrices",
    tag: "Evaluation",
    note: "Independent Jul–Dec 2026 Hindi test set matrices for ComplementNB (left) and Best Scratch DNN (right).",
  },
  {
    file: "13_roc_curves.png",
    title: "One-vs-Rest ROC Curves",
    tag: "Evaluation",
    note: "Macro ROC-AUC of 0.9963 for ComplementNB and 0.9868 for Best Scratch DNN across all eight ministries.",
  },
];

export const EXTRA_HIGHLIGHTS = [
  { label: "Zero-shot Hindi → Punjabi (raw Gurmukhi)", value: "3.67% Macro F1" },
  { label: "Zero-shot Hindi → Punjabi (Gurmukhi → Devanagari)", value: "58.62% Macro F1" },
  { label: "LinearSVC without minister masking", value: "93.01% Macro F1" },
  { label: "LinearSVC with minister masking", value: "93.38% Macro F1" },
  { label: "NumPy DNN gradient check max rel error", value: "1.611e-08 (Passed)" },
];
