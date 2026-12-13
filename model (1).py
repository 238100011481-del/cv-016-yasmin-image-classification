"""Classifier factory for the project's k-NN and SVM comparisons."""
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def make_classifier(name, seed=42):
    if name == 'k-NN':
        return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))
    if name == 'SVM':
        return make_pipeline(StandardScaler(), SVC(kernel='rbf', random_state=seed))
    raise ValueError(f'Unsupported classifier: {name}')
