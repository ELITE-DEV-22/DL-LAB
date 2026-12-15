import matplotlib.pyplot as plt

# def plot_2d_data(X, y, title="Linear Data"):
#     plt.scatter(X[:,0], X[:,1], c=y)
#     plt.title(title)
#     plt.xlabel("x1")
#     plt.ylabel("x2")
#     plt.show()
import matplotlib.pyplot as plt

def plot_predictions(X_test, y_test, y_pred):
    plt.scatter(X_test["Hours"], y_test, label="Actual")
    plt.scatter(X_test["Hours"], y_pred, marker="x",
                label="Predicted")

    plt.xlabel("Hours")
    plt.ylabel("Marks")
    plt.title("Actual vs Predicted Marks")
    plt.legend()
    plt.show()