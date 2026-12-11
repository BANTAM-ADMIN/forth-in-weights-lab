def page_of(index, width):
    """For a zero-based item index, return its one-based page number."""
    return index // width


def first_index(page, width):
    """For a one-based page number, return the zero-based index of its first item."""
    return page * width
