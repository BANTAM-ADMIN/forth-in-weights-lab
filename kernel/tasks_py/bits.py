def ones(n):
    c = 0
    while n:
        c += n & 1
        n = n >> 1
    return c

count = 0
for n in range(1, 501):
    if ones(n) == 3:
        count += 1
print(count)
