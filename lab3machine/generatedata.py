import random
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from collections import Counter


# Student IDs for generating a random seed
id_1 = 8097  # First student ID
id_2 = 8046  # Second student ID
id_3 = 0000  # Third student ID (leave 0000 if team of 2)

# Setting the random seed for reproducibility
random_seed = id_1 + id_2 + id_3
random.seed(random_seed)

# File paths
data_path = "C:/part1machine/lab3machine/Data.csv"
output_path_train = "C:/part1machine/lab3machine/train.csv"
output_path_val = "C:/part1machine/lab3machine/validation.csv"
output_path_test = "C:/part1machine/lab3machine/test.csv"

# Read the data
all_data = pd.read_csv(data_path)
all_columns = all_data.columns.tolist()

# Target column
target_column = 'smoking'

# Remove the target column from the list of columns for selection
all_columns.remove(target_column)

# Randomly select 10 columns (excluding the target column)
selected_columns = random.sample(all_columns, 10)

# Print the selected columns (required)
print(selected_columns)

# Add the target column back to the selected columns
selected_columns = np.append(selected_columns, target_column)

# Create a DataFrame with the selected columns
sample_df = all_data[selected_columns].copy()

# Split the data into train (70%), validation (15%), and test (15%)
train_df, temp_df = train_test_split(sample_df, test_size=0.3, random_state=random_seed)
val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=random_seed)

# Save the datasets to CSV files
train_df.to_csv(output_path_train, index=False)
val_df.to_csv(output_path_val, index=False)
test_df.to_csv(output_path_test, index=False)

# Separate features and target for training
X_train = train_df.drop(columns=[target_column])
y_train = train_df[target_column]

X_val = val_df.drop(columns=[target_column])
y_val = val_df[target_column]

X_test = test_df.drop(columns=[target_column])
y_test = test_df[target_column]


class RandomForest:
    def __init__(self, n_estimators=10, max_features=None, random_state=None):

        self.n_estimators = n_estimators
        self.max_features = max_features
        self.random_state = random_state
        self.trees = []
        self.feature_indices = []

    def fit(self, X, y):
        np.random.seed(self.random_state)
        n_samples, n_features = X.shape

        if self.max_features is None:
            self.max_features = int(np.sqrt(n_features))

        for i in range(self.n_estimators):
            sample_indices = np.random.choice(range(n_samples), size=n_samples, replace=True)
            X_sample = X.iloc[sample_indices]
            y_sample = y.iloc[sample_indices]

            feature_indices = np.random.choice(range(n_features), size=self.max_features, replace=False)
            self.feature_indices.append(feature_indices)

            tree = DecisionTreeClassifier(random_state=self.random_state)
            tree.fit(X_sample.iloc[:, feature_indices], y_sample)

            self.trees.append(tree)

    def predict(self, X):
        predictions = []

        for tree, feature_indices in zip(self.trees, self.feature_indices):
            
            tree_predictions = tree.predict(X.iloc[:, feature_indices])
            predictions.append(tree_predictions)

       
        predictions = np.array(predictions).T  
        final_predictions = [Counter(row).most_common(1)[0][0] for row in predictions]

        return np.array(final_predictions)


class Bagging:
    def __init__(self, n_estimators=10, random_state=None):

        self.n_estimators = n_estimators
        self.random_state = random_state
        self.models = []

    def fit(self, X, y):
        np.random.seed(self.random_state)
        n_samples = X.shape[0]

        for i in range(self.n_estimators):
            sample_indices = np.random.choice(range(n_samples), size=n_samples, replace=True)
            X_sample = X.iloc[sample_indices]
            y_sample = y.iloc[sample_indices]

         
            model = DecisionTreeClassifier(random_state=self.random_state)
            model.fit(X_sample, y_sample)

            self.models.append(model)

    def predict(self, X):
 
        predictions = []

        for model in self.models:
            predictions.append(model.predict(X))

     
        predictions = np.array(predictions).T  
        final_predictions = [Counter(row).most_common(1)[0][0] for row in predictions]

        return np.array(final_predictions)


class Boosting:
    def __init__(self, n_estimators=50, learning_rate=1.0, random_state=None):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.random_state = random_state
        self.models = []
        self.model_weights = []

    def fit(self, X, y):
       
        np.random.seed(self.random_state)
        n_samples = X.shape[0]

  
        sample_weights = np.ones(n_samples) / n_samples

        for i in range(self.n_estimators):
      
            model = DecisionTreeClassifier(max_depth=1, random_state=self.random_state)
            model.fit(X, y, sample_weight=sample_weights)
            predictions = model.predict(X)

            error = np.sum(sample_weights * (predictions != y)) / np.sum(sample_weights)

      
            if error >= 0.5 or error == 0:
                break

          
            model_weight = self.learning_rate * np.log((1 - error) / error)
            self.models.append(model)
            self.model_weights.append(model_weight)

       
            sample_weights *= np.exp(model_weight * (predictions != y))
            sample_weights /= np.sum(sample_weights)

    def predict(self, X):
       
       
        final_predictions = np.zeros(X.shape[0])

        for model, model_weight in zip(self.models, self.model_weights):
            final_predictions += model_weight * model.predict(X)

      
        return np.sign(final_predictions)

def custom_grid_search(model_class, param_grid, X_train, y_train, X_val, y_val):
    best_params = None
    best_accuracy = 0
    best_model=None
   
    from itertools import product
    param_combinations = list(product(*param_grid.values()))
    
    for params in param_combinations:
        param_dict = dict(zip(param_grid.keys(), params))
        model = model_class(**param_dict)
        model.fit(X_train, y_train)
        val_predictions = model.predict(X_val)
        val_accuracy = accuracy_score(y_val, val_predictions)

        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            best_params = param_dict

    return best_model,best_params, best_accuracy

def custom_randomized_search(model_class, param_grid, X_train, y_train, X_val, y_val):
    best_params = None
    best_accuracy = 0
    tested_combinations = set()
    best_model=None
 
    param_keys = list(param_grid.keys())
    param_values = list(param_grid.values())

    from itertools import product
    param_combinations = list(product(*param_grid.values()))
    n_iter=len(param_combinations)//2
    
    for _ in range(n_iter):
   
        params = {key: random.choice(values) for key, values in zip(param_keys, param_values)}
        
      
        param_tuple = tuple(params.items())
        if param_tuple in tested_combinations:
            continue
        tested_combinations.add(param_tuple)

        model = model_class(**params)
        model.fit(X_train, y_train)
        val_predictions = model.predict(X_val)
        val_accuracy = accuracy_score(y_val, val_predictions)

        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            best_params = params
            best_model=model

    return best_model,best_params, best_accuracy

model=[]

rf_param_grid = {
    'n_estimators': [10, 50, 100],
    'max_features': [2, 3, 5],
    'random_state': [random_seed]
}

best_model,best_rf_params, best_rf_accuracy = custom_grid_search(RandomForest, rf_param_grid, X_train, y_train, X_val, y_val)
print(f"Best Grid Random Forest Params: {best_rf_params}, Validation Accuracy: {best_rf_accuracy:.2f}")
model.append(best_model)

best_model,best_rf_params, best_rf_accuracy = custom_randomized_search(RandomForest, rf_param_grid, X_train, y_train, X_val, y_val)
print(f"Best randomized Random Forest Params: {best_rf_params}, Validation Accuracy: {best_rf_accuracy:.2f}")
model.append(best_model)


bagging_param_grid = {
    'n_estimators': [10, 50, 100],
    'random_state': [random_seed]
}

best_model,best_bagging_params, best_bagging_accuracy = custom_grid_search(Bagging, bagging_param_grid, X_train, y_train, X_val, y_val)
print(f"Best grid Bagging Params: {best_bagging_params}, Validation Accuracy: {best_bagging_accuracy:.2f}")
model.append(best_model)

best_model,best_bagging_params, best_bagging_accuracy = custom_randomized_search(Bagging, bagging_param_grid, X_train, y_train, X_val, y_val)
print(f"Best randomized Bagging Params: {best_bagging_params}, Validation Accuracy: {best_bagging_accuracy:.2f}")
model.append(best_model)

boosting_param_grid = {
    'n_estimators': [10, 50, 100],
    'learning_rate': [0.01, 0.1, 1.0],
    'random_state': [random_seed]
}

best_model,best_boosting_params, best_boosting_accuracy = custom_grid_search(Boosting, boosting_param_grid, X_train, y_train, X_val, y_val)
print(f"Best grid Boosting Params: {best_boosting_params}, Validation Accuracy: {best_boosting_accuracy:.2f}")
model.append(best_model)
best_model,best_boosting_params, best_boosting_accuracy = custom_randomized_search(Boosting, boosting_param_grid, X_train, y_train, X_val, y_val)
print(f"Best randomized Boosting Params: {best_boosting_params}, Validation Accuracy: {best_boosting_accuracy:.2f}")
model.append(best_model)

best_acc,best_model=0,None
for m in model:
    y_predictions=m.predict(X_test,y_test)
    acc=accuracy_score(y_predictions,y_test)
    if acc > best_acc:
        best_acc=acc
        best_model=m
print(f"Best Model: {type(best_model).__name__} with Test Accuracy: {best_acc:.2f}")

