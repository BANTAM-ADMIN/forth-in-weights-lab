k = 1
best = 0
while True:
    t = (k * (k + 1)) >> 1
    if t >= 20000:
        break
    best = t
    k += 1
print(best)
