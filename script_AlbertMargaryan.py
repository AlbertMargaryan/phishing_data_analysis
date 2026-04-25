import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.preprocessing import StandardScaler

from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn import tree

import pandas as pd
from scipy.io import arff

data, meta = arff.loadarff("PhishingData.arff")
df = pd.DataFrame(data).astype(int)

X = df.drop(columns=["Result"]).values
y = df["Result"].values

feature_names = df.drop(columns=["Result"]).columns.tolist()
class_names   = ["Phishing (-1)", "Suspicious (0)", "Legitimate (1)"]

print(f"Dataset shape : {X.shape}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=1, stratify=y
)

scaler  = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)


classifiers = {
    "kNN (k=9)"       : KNeighborsClassifier(n_neighbors=9),
    "Neural Network"  : MLPClassifier(hidden_layer_sizes=(64, 32),
                                      activation="relu",
                                      max_iter=750,
                                      random_state=1 ),
    "Naive Bayes"     : GaussianNB(),
    "SVM (RBF)"       : SVC(kernel="rbf", C=1.0, gamma="scale", random_state=1),
    "Decision Tree"   : tree.DecisionTreeClassifier(max_depth=6, random_state=1),
}

cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

cv_means, cv_stds, test_accs = [], [], []

print("\n{:<20} {:>16} {:>14}".format("Model", "CV Acc (mean+-std)", "Test Acc"))
print("-------------------------------------------------------")

for name, clf in classifiers.items():
    cv_scores = cross_val_score(clf, X_train, y_train, cv=cv, scoring="accuracy")

    clf.fit(X_train, y_train)
    test_acc = accuracy_score(y_test, clf.predict(X_test))

    cv_means.append(cv_scores.mean())
    cv_stds.append(cv_scores.std())
    test_accs.append(test_acc)

    print(f"{name:<20}  {cv_scores.mean():.4f} +- {cv_scores.std():.4f}     {test_acc:.4f}")

#plots for report:
# accuracy comparison bar chart
model_names = list(classifiers.keys())
x = np.arange(len(model_names))
w = 0.35

fig, ax = plt.subplots(figsize=(10, 5))
ax.bar(x - w/2, cv_means, w, label="CV Accuracy", yerr=cv_stds,
       capsize=5, color="#4682B4")
ax.bar(x + w/2, test_accs, w, label="Test Accuracy", color="#FF8C00")

ax.set_xticks(x)
ax.set_xticklabels(model_names, fontsize=10)
ax.set_ylim(0.5, 1.05)
ax.set_ylabel("Accuracy")
ax.set_title("Classifier Performance")
ax.legend()
ax.grid(axis="y", alpha=0.3)

for i, (cv_m, t) in enumerate(zip(cv_means, test_accs)):
    ax.text(i - w/2, cv_m + 0.01, f"{cv_m:.3f}", ha="center", fontsize=8)
    ax.text(i + w/2, t   + 0.01, f"{t:.3f}",    ha="center", fontsize=8)

plt.tight_layout()
plt.show()

# conf matrices
fig, axes = plt.subplots(2, 3, figsize=(14, 8))
fig.suptitle("Confusion Matrices (test set)", fontsize=13)

for ax, (name, clf) in zip(axes.flat, classifiers.items()):
    cm = confusion_matrix(y_test, clf.predict(X_test), labels=[-1, 0, 1])
    disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                                  display_labels=["Phishing", "Suspicious", "Legitimate"])
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(name, fontsize=10)


plt.tight_layout()
plt.show()

#knn sensitivity
k_range    = range(1, 31)
k_cv_means = []
k_cv_stds  = []
k_test     = []

for k in k_range:
    knn = KNeighborsClassifier(n_neighbors=k)
    scores = cross_val_score(knn, X_train, y_train, cv=cv, scoring="accuracy")
    k_cv_means.append(scores.mean())
    k_cv_stds.append(scores.std())
    knn.fit(X_train, y_train)
    k_test.append(accuracy_score(y_test, knn.predict(X_test)))

best_k = list(k_range)[np.argmax(k_cv_means)]

fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(k_range, k_cv_means, "o-", label="CV Accuracy", color="#4682B4")
ax.fill_between(k_range,
                np.array(k_cv_means) - np.array(k_cv_stds),
                np.array(k_cv_means) + np.array(k_cv_stds),
                alpha=0.2, color="#4682B4")
ax.plot(k_range, k_test, "s--", label="Test Accuracy", color="#FF8C00")
ax.axvline(best_k, color="green", linestyle=":", label=f"Best k={best_k}")
ax.set_xlabel("k - number of neighbors")
ax.set_ylabel("Accuracy")
ax.set_title("kNN- k vs accuracy")
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
plt.show()

print(f"\nBest k by cv: {best_k}")

#decision tree feature importance
dt_clf = classifiers["Decision Tree"]
importances = dt_clf.feature_importances_
order = np.argsort(importances)

fig, ax = plt.subplots(figsize=(7, 4))
ax.barh([feature_names[i] for i in order], importances[order], color="#4682B4")
ax.set_xlabel("Feature Importance by gini")
ax.set_title("Decision Tree - feature importances")
ax.grid(axis="x", alpha=0.3)
plt.tight_layout()
plt.show()
