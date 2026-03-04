import numpy as np
import matplotlib.pyplot as plt

ln2 = np.log(2.0)

def f(x):
    return 2**x - 5*x**2 + 10

def fp(x):
    return ln2 * 2**x - 10*x


# диапазон для анализа
x = np.linspace(-3, 10, 2000)

plt.figure()
plt.plot(x, f(x))
plt.axhline(0)
plt.title("f(x) = 2^x - 5x^2 + 10")
plt.grid(True)
plt.show()


plt.figure()
plt.plot(x, fp(x))
plt.axhline(0)
plt.title("f'(x)")
plt.grid(True)
plt.show()
