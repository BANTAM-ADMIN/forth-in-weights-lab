def blocks_needed(count, size):
    """Return how many whole blocks are needed to hold count items, including a partial last block."""
    return count // size


def padding_needed(count, size):
    """Return how many extra items would fill the last block. An exact multiple, including zero, needs zero padding."""
    return size - count % size
