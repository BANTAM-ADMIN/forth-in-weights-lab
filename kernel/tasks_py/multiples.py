total = 0
for k in range(300):
    if k % 3 == 0 or k % 7 == 0:
        total += k
print(total)
