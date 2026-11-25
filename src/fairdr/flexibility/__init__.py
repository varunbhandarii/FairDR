"""Curtailment depth and duration positioned against production flexibility statistics.

``trace`` turns the Alibaba cluster-trace-gpu-v2026 sufficient statistics published with
Beyond Scalar Flexibility (Li, arXiv 2609.05406) into hourly IT power and removable power per
cluster, under that paper's utilization-aware model and under our V100 power ratios.
``windows`` computes dependable relief and feasible depth by event duration, and ``venus``
computes the same ceiling from recorded Helios Venus occupancy.
"""
