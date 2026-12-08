# Teaching a computer to discover the rule y = 3x + 2 from examples.

xs = [1, 2, 3, 4, 5]        # inputs
ys = [5, 8, 11, 14, 17]     # correct outputs (the computer is NOT told the rule)

w = 0.0                     # the "slope" guess, starts at zero
b = 0.0                     # the "offset" guess, starts at zero
learning_rate = 0.01        # how big each correction step is

for step in range(5001):
    dw = 0.0                # how much the loss changes if w changes
    db = 0.0                # how much the loss changes if b changes
    loss = 0.0

    for x, y in zip(xs, ys):
        prediction = w * x + b
        error = prediction - y
        loss += error ** 2
        dw += 2 * error * x
        db += 2 * error

    n = len(xs)
    loss /= n
    dw /= n
    db /= n

    w -= learning_rate * dw
    b -= learning_rate * db

    if step % 500 == 0:
        print(f"step {step:4d} | w = {w:.4f} | b = {b:.4f} | loss = {loss:.6f}")

print(f"\nLearned rule: y = {w:.2f} * x + {b:.2f}")
print(f"Prediction for x = 10: {w * 10 + b:.2f}")