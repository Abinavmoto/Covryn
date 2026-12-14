# Third-party notices

This implementation follows the documented equations and selected semantics of FilterPy by Roger R. Labbe Jr. Its MIT notice is preserved below. FilterPy is the upstream project; this experimental port is independent and is not endorsed by the upstream maintainers.

Source: https://github.com/rlabbe/filterpy

The MIT License (MIT)

Copyright (c) 2015 Roger R. Labbe Jr

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.

Rust dependencies retain their own licenses: nalgebra (Apache-2.0), PyO3 (MIT OR Apache-2.0), and rust-numpy (BSD-2-Clause). Dependency versions are recorded in Cargo.lock; each dependency's distribution contains its applicable license notices.

## External SKAB evaluation data

The optional IIoT benchmark downloads the Skoltech Anomaly Benchmark by Iurii D.
Katser and Vyacheslav O. Kozitsin (2020), DOI
[10.34740/KAGGLE/DSV/1693952](https://doi.org/10.34740/KAGGLE/DSV/1693952).
Its [Kaggle version-1 page](https://www.kaggle.com/datasets/yuriykatser/skoltech-anomaly-benchmark-skab)
declares AGPL-3.0; the [upstream repository](https://github.com/waico/SKAB)
identifies GPL-3.0. The benchmark records this discrepancy and does not relicense
the dataset under MIT. Dataset archives, per-observation records and data-derived
figures are external evaluation artifacts, excluded from the source distribution.
The loader and evaluation implementation are original project code; no upstream
SKAB algorithm implementation is bundled.
