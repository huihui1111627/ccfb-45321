"""Hand-sign video translation distillation demo (numpy only).

A large teacher teaches a small student, but the teacher is slow.  So the
teacher's outputs are computed once over the training set, compressed and
cached; students then train by reading the cache.  A small web dashboard shows
the cache, the loss curves, the metrics, per-step timing and sample inspection.
"""

__version__ = "1.0.0"
