def is_prime(n):
    if n < 2:
        return 0
    d = 2
    while d * d <= n:
        if n % d == 0:
            return 0
        d += 1
    return 1

count = 0
for n in range(400):
    if is_prime(n):
        count += 1
print(count)
