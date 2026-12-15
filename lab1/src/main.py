# #from file_name import function_name
# from data import  generate_linear_funct
# from lab1.src.visual import plot_2d_data

# def main():
#     X, y = generate_linear_funct()
#     plot_2d_data(X,y, title="Linear Seperable Data")

# if __name__ == "__main__":
#     main()

from lab1.src.data import prepare_data
from lab1.src.train import train_model
from lab1.src.evaluate import evaluate_model
from lab1.src.visual import plot_predictions

def main():

    config = load_config()
    
    X_train, X_test, y_train, y_test = prepare_data(
        test_size=config["data"]["test_size"],
        random_state=config["data"]["random_state"]
    )

    # 2. Train model
    model = train_model(X_train, y_train)

    # 3. Evaluate model
    y_pred, metrics = evaluate_model(model, X_test, y_test)

    # 4. Print results
    print("Intercept:", model.intercept_)
    print("Slope:", model.coef_)

    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

    # 5. Visualize results
    plot_predictions(X_test, y_test, y_pred)


if __name__ == "__main__":
    main()