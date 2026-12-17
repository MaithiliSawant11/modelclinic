"""Synthetic audit examples. Each entry is an issue label and a notebook cell.
The model predicts relevance for review, not presence of a defect.
"""

ISSUES = ["Preprocessing leakage", "Data splitting", "Model training", "Evaluation metrics"]
QUERIES = ["Where did I fit preprocessing before splitting?", "How did I split data?",
           "Where did I train the classifier?", "How did I measure test performance?"]


def training_families():
    for data, transformer, estimator in [
        ("orders", "StandardScaler()", "LogisticRegression()"),
        ("transactions", "MinMaxScaler()", "RandomForestClassifier()"),
        ("events", "OneHotEncoder()", "DecisionTreeClassifier()"),
        ("patients", "SimpleImputer()", "SVC()"),
        ("surveys", "RobustScaler()", "GaussianNB()"),
        ("messages", "TfidfVectorizer()", "MultinomialNB()"),
    ]:
        yield [
            ("", "import numpy as np\nimport pandas as pd"),
            ("", f"{data} = pd.read_csv('{data}.csv')"),
            ("", f"{data}.drop_duplicates(inplace=True)"),
            ("", f"X, y = {data}.iloc[:, :-1], {data}.iloc[:, -1]"),
            ("0", f"Z = {transformer}.fit_transform(X)"),
            ("01", "xtr, xte, ytr, yte = train_test_split(Z, y, test_size=0.25)"),
            ("2", f"clf = {estimator}\nclf.fit(xtr, ytr)"),
            ("", "predictions = clf.predict(xte)"),
            ("3", "print(accuracy_score(yte, predictions))"),
            ("3", "print(classification_report(yte, predictions))"),
            ("", f"{data}.hist()"),
            ("", "joblib.dump(clf, 'classifier.pkl')"),
        ]
        yield [
            ("", f"frame = read_table('{data}')"),
            ("", "print(frame.describe())"),
            ("01", "A, B, labels, truth = train_test_split(features, target, stratify=target)"),
            ("0", f"prep = {transformer}\nprep.fit(A)"),
            ("0", "A = prep.transform(A)\nB = prep.transform(B)"),
            ("1", "cv = StratifiedKFold(n_splits=5)\nfolds = list(cv.split(A, labels))"),
            ("2", f"trained = {estimator}.fit(A, labels)"),
            ("", "scores = trained.predict_proba(B)"),
            ("3", "matrix = confusion_matrix(truth, scores.argmax(axis=1))"),
            ("3", "print(f1_score(truth, scores.argmax(axis=1)))"),
            ("", "plt.xlabel('Month')\nplt.show()"),
            ("", "df.to_csv('export.csv')"),
        ]


# Distinct hand-written holdouts with different cell structures and library calls.
HOLDOUT = {
    "tickets": [
        ("", "from sklearn.model_selection import train_test_split as divide"),
        ("", "tickets = pd.read_parquet('queue.parquet')"),
        ("", "tickets['created'] = pd.to_datetime(tickets.created)"),
        ("", "response = tickets.pop('late')"),
        ("0", "mapped = QuantileTransformer(output_distribution='normal').fit_transform(tickets)"),
        ("01", "build, check, a, b = divide(mapped, response, random_state=82)"),
        ("2", "booster = HistGradientBoostingClassifier(max_iter=42)\nbooster.fit(build, a)"),
        ("", "forecast = booster.predict(check)"),
        ("3", "performance = balanced_accuracy_score(b, forecast)"),
        ("3", "by_group = recall_score(b, forecast, average=None)"),
        ("", "print(booster.classes_)"),
        ("", "display(tickets.sample(2))"),
    ],
    "stores": [
        ("", "import sklearn.model_selection as ms"),
        ("", "raw = pd.concat(months, ignore_index=True)"),
        ("", "stores = raw.pop('shop_id')"),
        ("1", "policy = ms.GroupShuffleSplit(n_splits=1, test_size=.15)"),
        ("01", "past, future = next(policy.split(raw, flag, groups=stores))"),
        ("0", "encoder = OrdinalEncoder().fit(raw.iloc[past])"),
        ("0", "encoded = encoder.transform(raw.iloc[future])"),
        ("2", "forest.fit(encoder.transform(raw.iloc[past]), flag.iloc[past])"),
        ("", "proba = forest.predict_proba(encoded)[:, 1]"),
        ("3", "auc = roc_auc_score(flag.iloc[future], proba)"),
        ("", "display(stores.nunique())"),
        ("", "print('done')"),
    ],
    "temporal": [
        ("", "from sklearn.preprocessing import PowerTransformer"),
        ("", "series = traffic.sort_values('timestamp')"),
        ("", "cutoff = '2024-04-01'"),
        ("01", "old = series.loc[series.timestamp < cutoff]\nrecent = series.loc[series.timestamp >= cutoff]"),
        ("0", "normalizer = PowerTransformer()\nold_values = normalizer.fit_transform(old[columns])"),
        ("0", "new_values = normalizer.transform(recent[columns])"),
        ("2", "net = MLPClassifier(hidden_layer_sizes=(20,))\nnet.fit(old_values, old.kind)"),
        ("", "guesses = net.predict(new_values)"),
        ("3", "print(precision_score(recent.kind, guesses, average='macro'))"),
        ("3", "display(pd.crosstab(recent.kind, guesses))"),
        ("", "plt.plot(traffic.volume)"),
        ("", "plt.tight_layout()"),
    ],
}
