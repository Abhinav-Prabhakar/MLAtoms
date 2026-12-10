# 22 · Signals & vision

> Classical feature extraction that still runs on the edge.

Not every vision problem needs a transformer. These are the transforms and descriptors that remain in production because they are fast, interpretable and need no training data.

<!-- catalog:begin -->
**9 atoms · 45 variants**

<div class="atom-table">

| Atom | Tier | Variants |
|:--|:--:|:--|
| **[Fourier features](fft_features.md)**<br>[`fft_features.py`](fft_features.py) · 6 variants<br><span class="atom-table__blurb">DFT, periodogram, spectral centroid and filter banks.</span> | 2 | [`dft`](fft_features.md#dft) [`fft`](fft_features.md#fft) [`periodogram`](fft_features.md#periodogram) [`spectral_centroid`](fft_features.md#spectral_centroid) [`filter_bank`](fft_features.md#filter_bank) [`stft`](fft_features.md#stft) |
| **[Spectrograms](spectrogram.md)**<br>[`spectrogram.py`](spectrogram.py) · 4 variants<br><span class="atom-table__blurb">STFT, windowing and log-mel representations.</span> | 2 | [`stft`](spectrogram.md#stft) [`mel`](spectrogram.md#mel) [`log_mel`](spectrogram.md#log_mel) [`windowing`](spectrogram.md#windowing) |
| **[Wavelets](wavelets.md)**<br>[`wavelets.py`](wavelets.py) · 6 variants<br><span class="atom-table__blurb">DWT, CWT, denoising and multiresolution features.</span> | 2 | [`dwt`](wavelets.md#dwt) [`cwt`](wavelets.md#cwt) [`haar`](wavelets.md#haar) [`daubechies`](wavelets.md#daubechies) [`denoising`](wavelets.md#denoising) [`wavelet_packet`](wavelets.md#wavelet_packet) |
| **[MFCC](mfcc.md)**<br>[`mfcc.py`](mfcc.py) · 5 variants<br><span class="atom-table__blurb">Mel filterbanks and cepstral coefficients for audio.</span> | 2 | [`mel_filterbank`](mfcc.md#mel_filterbank) [`dct`](mfcc.md#dct) [`delta`](mfcc.md#delta) [`delta_delta`](mfcc.md#delta_delta) [`log_mel`](mfcc.md#log_mel) |
| **[Image descriptors](image_features.md)**<br>[`image_features.py`](image_features.py) · 5 variants<br><span class="atom-table__blurb">HOG, LBP, Gabor and colour histograms.</span> | 2 | [`hog`](image_features.md#hog) [`lbp`](image_features.md#lbp) [`gabor`](image_features.md#gabor) [`color_hist`](image_features.md#color_hist) [`haralick`](image_features.md#haralick) |
| **[Edge detection](edge_detection.md)**<br>[`edge_detection.py`](edge_detection.py) · 6 variants<br><span class="atom-table__blurb">Sobel, Canny and non-maximum suppression.</span> | 2 | [`sobel`](edge_detection.md#sobel) [`prewitt`](edge_detection.md#prewitt) [`scharr`](edge_detection.md#scharr) [`canny`](edge_detection.md#canny) [`laplacian`](edge_detection.md#laplacian) [`nms`](edge_detection.md#nms) |
| **[SIFT](sift.md)**<br>[`sift.py`](sift.py) · 4 variants<br><span class="atom-table__blurb">Difference-of-Gaussians keypoints and orientation descriptors.</span> | 3 | [`dog`](sift.md#dog) [`keypoint`](sift.md#keypoint) [`orientation`](sift.md#orientation) [`descriptor`](sift.md#descriptor) |
| **[Optical flow](optical_flow.md)**<br>[`optical_flow.py`](optical_flow.py) · 4 variants<br><span class="atom-table__blurb">Lucas-Kanade and Horn-Schunck motion estimation.</span> | 3 | [`lucas_kanade`](optical_flow.md#lucas_kanade) [`pyramidal_lk`](optical_flow.md#pyramidal_lk) [`horn_schunck`](optical_flow.md#horn_schunck) [`farneback`](optical_flow.md#farneback) |
| **[Sampling theory](sampling_theory.md)**<br>[`sampling_theory.py`](sampling_theory.py) · 5 variants<br><span class="atom-table__blurb">Nyquist limits, resampling and anti-aliasing filters.</span> | 3 | [`nyquist`](sampling_theory.md#nyquist) [`downsampling`](sampling_theory.md#downsampling) [`upsampling`](sampling_theory.md#upsampling) [`anti_aliasing`](sampling_theory.md#anti_aliasing) [`resampling`](sampling_theory.md#resampling) |

</div>
<!-- catalog:end -->

---

## How to read an atom

Each atom is two files with the same stem: `name.py` is the implementation,
`name.md` is the companion document (intuition, derivation, variant map,
complexity, failure modes, applications). Start with the `.md`.

See [`docs/conventions.md`](../docs/conventions.md) for the file contract and
[`docs/tiers.md`](../docs/tiers.md) for what the tier column means.
