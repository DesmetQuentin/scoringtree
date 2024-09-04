import io
import sys


def capture(func, *args, **kwargs):
    output = io.StringIO()
    sys.stdout = output
    func(*args, **kwargs)
    sys.stdout = sys.__stdout__
    return output.getvalue().strip()
