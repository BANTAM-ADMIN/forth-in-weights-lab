def fact(n):
    if n <= 1:
        return 1
    return n * fact(n - 1)

def sieve(n):
    flags = [1] * n
    flags[0] = 0
    flags[1] = 0
    i = 2
    while i * i < n:
        if flags[i]:
            j = i * i
            while j < n:
                flags[j] = 0
                j += i
        i += 1
    c = 0
    for k in range(n):
        if flags[k] == 0:
            continue
        c += 1
    return c

limit = 100
def uses_global():
    return limit + 1

x = 0
for a in range(10):
    if a == 7:
        break
    if a % 2 == 0:
        continue
    x += a
print(fact(7) + sieve(100) + uses_global() + x + (5 if x > 3 else 9) + min(3, 4) + max(3, 4) + abs(0 - 6))
