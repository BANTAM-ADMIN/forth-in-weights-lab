def offset(row, column, width):
    return column * width + row


def position(index, width):
    return index % width, index // width
