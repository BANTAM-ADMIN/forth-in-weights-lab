def digit_sum(n):
    s = 0
    while n > 0:
        s += n % 10
        n = n // 10
    return s

def power(b, e):
    r = 1
    for _ in range(e):
        r = r * b
    return r

print(digit_sum(power(2, 14)) + digit_sum(power(3, 9)))
