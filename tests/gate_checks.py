"""Regression checks: a broken model must fail even when the data is valid."""

import numpy as np
import pandas as pd

from mlops.pipeline_gates import model_gate, output_gate


def main():
    test = pd.DataFrame(
        {"delivery_time_min": np.arange(1, 11), "cancelled": [0] * 9 + [1]}
    )
    eta = test.delivery_time_min.to_numpy(dtype=float)
    risk = test.cancelled.to_numpy(dtype=float)
    assert model_gate(test, test, eta, risk)[0]
    assert output_gate(eta, risk)[0]

    # Isolate each failure so one working rule cannot hide a missing check.
    assert not model_gate(test, test, np.full(10, eta.mean()), risk)[0]
    assert not model_gate(test, test, eta, np.full(10, 0.1))[0]
    assert not model_gate(test, test, eta, np.full(10, np.nan))[0]
    assert not model_gate(test, test, eta, risk * 2)[0]
    assert not output_gate(eta - 1, risk)[0]
    assert not output_gate(eta, risk * 2)[0]
    print(
        "Rejected baseline ETA, constant risk, NaN, invalid risk, zero ETA and invalid flag."
    )


if __name__ == "__main__":
    main()
