import numpy as np
import matplotlib.pyplot as plt


def predict(x, w, b):
    return w * x + b


def compute_cost(x, y, w, b):
    m = len(y)
    predictions = predict(x, w, b)
    errors = predictions - y
    squared_errors = errors ** 2
    J = np.sum(squared_errors) / (2 * m)
    return J


def compute_gradient(x, y, w, b):
    m = len(y)
    predictions = predict(x, w, b)
    errors = predictions - y
    dj_dw = np.sum(errors * x) / m
    dj_db = np.sum(errors) / m
    return dj_dw, dj_db


def gradient_descent(x, y, w_start, b_start, alpha, num_iters, print_every=500):
    w = w_start
    b = b_start
    J_history = []

    for i in range(num_iters):
        dj_dw, dj_db = compute_gradient(x, y, w, b)
        w = w - alpha * dj_dw
        b = b - alpha * dj_db
        J = compute_cost(x, y, w, b)
        J_history.append(J)

        if i % print_every == 0 or i == num_iters - 1:
            print(f"Iteration {i:5d} | J = {J:10.6f} | w = {w:8.4f} | b = {b:8.4f}")

    return w, b, J_history


x_train = np.array([1, 2, 3, 4, 5], dtype=float)
y_train = np.array([5, 8, 11, 14, 17], dtype=float)

m = x_train.shape[0]
print("m =", m)
print("x_train:", x_train)
print("y_train:", y_train)

print("\nw=0, b=0  ->  J =", compute_cost(x_train, y_train, 0, 0))
print("w=3, b=2  ->  J =", compute_cost(x_train, y_train, 3, 2))

w, b = 1.0, 1.0
eps = 0.000001
slope_w = (compute_cost(x_train, y_train, w + eps, b) - compute_cost(x_train, y_train, w - eps, b)) / (2 * eps)
slope_b = (compute_cost(x_train, y_train, w, b + eps) - compute_cost(x_train, y_train, w, b - eps)) / (2 * eps)
print("\nmy gradient:     ", compute_gradient(x_train, y_train, w, b))
print("numerical check: ", (slope_w, slope_b))

print()
w_final, b_final, J_history = gradient_descent(x_train, y_train, 0, 0, 0.01, 5000)
print("\nw =", w_final)
print("b =", b_final)
print("final J =", J_history[-1])
print("prediction at x = 10:", predict(10, w_final, b_final))

plt.plot(J_history)
plt.xlabel("iteration")
plt.ylabel("cost J")
plt.title("Cost vs iterations")
plt.savefig("cost_history.png")
plt.close()

plt.scatter(x_train, y_train, s=30, label="data")
plt.plot(x_train, predict(x_train, w_final, b_final), color="red", label="fitted line")
plt.xlabel("x")
plt.ylabel("y")
plt.legend()
plt.savefig("fit.png")
plt.close()