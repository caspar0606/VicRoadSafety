from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import plot_tree
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay, f1_score, roc_curve, auc
import matplotlib.pyplot as plt
import pandas as pd

#Loads in vehicle data
vehicle_data = pd.read_csv('datasets/combined_person_vehicle.csv')

#Assigns seatbelt and seating position data to X, and injury level to y
seatpos_belt_data = vehicle_data[['SEATBELT_USED','SEAT_CATEGORY']]
injury_data = vehicle_data[['SERIOUS_INJURY']]
X = seatpos_belt_data
y = injury_data

#Partitions data for training and testing
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=3, test_size=.33, stratify=y)

#=======================Random Forest Model (RF)==========================#

#Initialises weights for random tree model, instantiates model and fits training data
rf_custom_weights = {0: 1, 1: 5}
rf_model = RandomForestClassifier(criterion='entropy', random_state=3, class_weight=rf_custom_weights)
rf_model.fit(X_train, y_train.values.ravel())  #.values.ravel() flattens the y_train into a 1D Array

#Creates prediction from trained model based on test data 
rf_y_pred = rf_model.predict(X_test)

#Prints relevant test metrics and feature importance (Accuracy, recall, F1's)
features = pd.DataFrame(rf_model.feature_importances_, index= X.columns)
rf_f1ma = f1_score(y_test, rf_y_pred, average='macro')
rf_f1w = f1_score(y_test, rf_y_pred, average='weighted')
print(classification_report(y_test, rf_y_pred))
print(features)
print("Macro F1 Score:", rf_f1ma)
print("Weighted F1 Score: ", rf_f1w)
print("Accuracy:", rf_model.score(X_test, y_test))

#Selects and plots first decision tree from RF using estimator
estimator = rf_model.estimators_[0]
plt.figure(figsize=(15,10))
plot_tree(estimator, feature_names=X.columns, 
          class_names=['0: Minor or no injury','1: Major or fatal injury'], 
          filled=True,fontsize=8)
plt.title("Decision Tree from Random Forest Model")
plt.savefig("sml/rf_decision_tree.png")

#Creates and plots confusion matrix for RF based on test and prediction data
rf_cm = confusion_matrix(y_test, rf_y_pred)
rf_disp = ConfusionMatrixDisplay(confusion_matrix=rf_cm, 
        display_labels=['0: Minor or no injury','1: Major or fatal injury'])
rf_fig, rf_ax = plt.subplots(figsize=(9, 6))
rf_disp.plot(ax=rf_ax)
plt.title("Random Forest Confusion Matrix")
plt.savefig('sml/confusion_matrix_rf.png')

#======================Logistic Regression Model (LOG)========================#

#Initialises weights for LOG model, instantiates model and fits training data
log_custom_weights = {0: 1, 1: 4.5}
log_model = LogisticRegression(solver='newton-cholesky', max_iter=1000, class_weight=log_custom_weights)
log_model.fit(X_train, y_train.values.ravel())   #.values.ravel() flattens the y_train into a 1D Array

#Creates prediction from trained model based on test data 
log_y_pred = log_model.predict(X_test)

#Prints relevant test metrics and feature importance (Accuracy, recall, F1's)
log_f1ma = f1_score(y_test, log_y_pred, average='macro')
log_f1w = f1_score(y_test, log_y_pred, average='weighted')
print(classification_report(y_test, log_y_pred))
print("Macro F1 Score:", log_f1ma)
print("Weighted F1 Score: ", log_f1w)
print("Accuracy:", log_model.score(X_test, y_test))

#Creates and plots confusion matrix for LOG model based on test and prediction data
log_cm = confusion_matrix(y_test, log_y_pred)
log_disp = ConfusionMatrixDisplay(confusion_matrix=log_cm, 
                                  display_labels=['0: Minor or no injury','1: Major or fatal injury'])
log_fig, log_ax = plt.subplots(figsize=(9, 6))
log_disp.plot(ax=log_ax)
plt.title("Logistic Regression Confusion Matrix")
plt.savefig('sml/confusion_matrix_log.png')


#Creates and plots coefficient matrix for LOG model
coefficients = pd.Series(log_model.coef_[0], index=X.columns)
coefficients = coefficients.sort_values()

plt.figure(figsize=(10, 6))
coefficients.plot(kind='barh')
plt.title("Influence of Features on Class Prediction (Logistical Regression Model)")
plt.xlabel("Coefficient Value")
plt.grid(True)
plt.savefig('sml/log_coefficents.png')
