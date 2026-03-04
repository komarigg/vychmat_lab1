import numpy as np
import matplotlib.pyplot as plt


eps_default = np.float32(1e-3)
max_it_default = 500
ln2 = np.float32(np.log(2.0))


#  основное уравнение
# f(x) = 2^x - 5x^2 + 10
def f(x: np.float32) -> np.float32:
    return np.exp(x * ln2).astype(np.float32) - np.float32(5.0) * x * x + np.float32(10.0)


def fp(x: np.float32) -> np.float32:
    return ln2 * np.exp(x * ln2).astype(np.float32) - np.float32(10.0) * x


# второе уранение
# h(x) = 100x^2 - 10000x - v
def h(x: np.float32, v: np.float32) -> np.float32:
    return np.float32(100.0) * x * x - np.float32(10000.0) * x - v


def hp(x: np.float32) -> np.float32:
    return np.float32(200.0) * x - np.float32(10000.0)


def read_interval():
    s = input("введите интервал (a;b): ").strip()
    a, b = s.split(";")
    a = np.float32(a.replace(",", "."))
    b = np.float32(b.replace(",", "."))
    if a > b:
        a, b = b, a
    return a, b


#  метод половинного деления
def bisection(func, a, b, eps, max_it, verbose=True):
    fa = func(a)
    fb = func(b)

    if fa * fb > 0:
        if verbose:
            print("\nметод половинного деления")
            print("нет смены знака на интервале")
        return None

    if verbose:
        print("\nметод половинного деления")
        print("k      a           b           c           f(c)        |b-a|/2")

    for k in range(max_it):
        c = np.float32((a + b) / 2)
        fc = func(c)
        half = np.abs(b - a) / 2

        if verbose:
            print(f"{k:<5d} {float(a): .7f}  {float(b): .7f}  "
                  f"{float(c): .7f}  {float(fc): .7f}  {float(half): .7f}")

        if half <= eps:
            return c

        if fa * fc <= 0:
            b, fb = c, fc
        else:
            a, fa = c, fc

    return c


# метод ньютона
def newton(func, dfunc, x0, eps, max_it, verbose=True):
    x = np.float32(x0)

    if verbose:
        print("\nметод ньютона")
        print("k      x_k         f(x_k)      f'(x_k)     x_{k+1}     |dx|")

    for k in range(max_it):
        fx = func(x)
        fpx = dfunc(x)

        if np.abs(fpx) < 1e-7:
            return x

        x_next = np.float32(x - fx / fpx)
        dx = np.abs(x_next - x)

        if verbose:
            print(f"{k:<5d} {float(x): .7f}  {float(fx): .7f}  "
                  f"{float(fpx): .7f}  {float(x_next): .7f}  {float(dx): .7f}")

        if dx <= eps:
            return x_next

        x = x_next

    return x


# метод простых итераций
def simple_iteration(func, dfunc, a, b, x0, eps, max_it, verbose=True):
    x = np.float32(x0)

    xs = np.linspace(float(a), float(b), 800, dtype=np.float32)
    vals = dfunc(xs)
    m = np.min(vals)
    M = np.max(vals)

    if m <= 0 <= M:
        if verbose:
            print("\nметод простых итераций")
            print("на интервале f'(x) меняет знак, метод не запускается")
        return x

    lam = (np.float32(1.0) / m) if (M < 0) else (-np.float32(1.0) / M)
    q = max(abs(1 + lam * m), abs(1 + lam * M))

    if q >= 1:
        if verbose:
            print("\nметод простых итераций")
            print("q >= 1, метод не запускается")
        return x

    stop_dx = eps if q < 0.5 else eps * (1 - q) / q

    if verbose:
        print("\nметод простых итераций")
        print("k      x_k         f(x_k)      x_{k+1}     |dx|")

    for k in range(max_it):
        fx = func(x)
        x_next = np.float32(x + lam * fx)
        dx = np.abs(x_next - x)

        if verbose:
            print(f"{k:<5d} {float(x): .7f}  {float(fx): .7f}  "
                  f"{float(x_next): .7f}  {float(dx): .7f}")

        if dx <= stop_dx:
            return x_next

        x = x_next

    return x

# построение графиков
def plot_graphs():
    print("\nпостроение графиков")

    x = np.linspace(-3, 10, 2000)

    y = 2**x - 5*x**2 + 10
    y_der = np.log(2.0) * 2**x - 10*x

    plt.figure()
    plt.plot(x, y)
    plt.axhline(0)
    plt.title("f(x)")
    plt.grid(True)
    plt.show()

    plt.figure()
    plt.plot(x, y_der)
    plt.axhline(0)
    plt.title("f'(x)")
    plt.grid(True)
    plt.show()


# main
def main():
    print("\nввод")
    a, b = read_interval()
    eps = eps_default
    max_it = max_it_default

    print("\nметоды")
    bisection(f, a, b, eps, max_it)
    newton(f, fp, a, eps, max_it)
    newton(f, fp, b, eps, max_it)
    simple_iteration(f, fp, a, b, a, eps, max_it)
    simple_iteration(f, fp, a, b, b, eps, max_it)

    # второе уравнение
    v = np.float32(2.0)
    print("\nвторое уравнение 100x^2 - 10000x - v")
    newton(lambda x: h(x, v), hp, np.float32(100.0), eps, max_it)

    plot_graphs()


if __name__ == "__main__":
    main()
