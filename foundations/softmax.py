import numpy as np
from numpy.typing import NDArray


class Solution:

    def softmax(self, z: NDArray[np.float64]) -> NDArray[np.float64]:
        shifted = z - np.max(z)
        e = np.exp(shifted)
        result = e / np.sum(e)
        return np.round(result, 4)
