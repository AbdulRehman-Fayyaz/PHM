import pandas as pd  # Reads and organizes the saved bearing measurement table.
from sklearn.model_selection import train_test_split  # Separates examples for learning and fair testing.
from sklearn.ensemble import RandomForestClassifier  # Provides a model that learns to classify bearing conditions.
from sklearn.metrics import accuracy_score, confusion_matrix  # Measures model correctness and its types of mistakes.

df = pd.read_csv("bearing_features.csv")  # Loads the file created by dataset.py from the current folder.
X = df.drop(columns="label")  # Keeps the measured signal features that the model will use to make a guess.
y = df["label"]  # Keeps the known bearing condition that the model should learn to predict.

# Reserve some examples for testing; the model will not see these while learning.
X_train, X_test, y_train, y_test = train_test_split(  # Splits features and correct answers into learning and test sets.
    X, y, test_size=0.3, random_state=42, stratify=y)  # Uses 30% for testing, repeatable splitting, and equal class ratios.

# Compare a model with two basic measurements against a model using every measurement.
for name, cols in [("Only RMS + kurtosis", ["rms", "kurtosis"]),  # First test uses only signal size and spike shape.
                   ("All 6 features", list(X.columns))]:  # Second test uses every measurement column.
    model = RandomForestClassifier(n_estimators=200, random_state=42)  # Creates a repeatable model from 200 decision trees.
    model.fit(X_train[cols], y_train)  # Teaches the model to connect the selected measurements with known conditions.
    pred = model.predict(X_test[cols])  # Asks the trained model to guess conditions for the hidden test examples.
    print(f"{name}: accuracy = {accuracy_score(y_test, pred):.2f}")  # Prints the share of test guesses that were correct.

# Show the detailed results from the final test above, which uses all six measurements.
labels = ["healthy", "outer", "inner"]  # Sets the order used to display the three bearing conditions.
print("\nConfusion matrix (rows = true, columns = predicted):")  # Explains how to read the next table of guesses.
print(pd.DataFrame(confusion_matrix(y_test, pred, labels=labels),  # Counts correct guesses and mistakes for each condition.
                   index=labels, columns=labels))  # Labels rows with actual conditions and columns with guessed conditions.

print("\nFeature importance:")  # Introduces the next list of measurements ranked by their usefulness.
print(pd.Series(model.feature_importances_, index=X.columns)  # Pairs each input measurement with its learned importance.
        .sort_values(ascending=False).round(3))  # Shows the most useful measurements first, rounded to 3 decimals.
