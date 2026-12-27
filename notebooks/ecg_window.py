"""Sample bounds for the two interactive plots in notebook 09."""


def window_bounds(sample_count, fs, start, seconds):
    """Convert seconds to a half-open sample range, clipped to the recording."""
    if fs <= 0 or start < 0 or seconds <= 0:
        raise ValueError("Expected positive sample rate and duration, and a nonnegative start.")
    left = int(start * fs)
    right = min(sample_count, int((start + seconds) * fs))
    if left >= right:
        raise ValueError("No samples in the requested window.")
    return left, right
