# Non-Contact Real-Time Vibrometry System

## Project Overview
This repository implements a high-performance, non-contact vibration measurement pipeline using Computer Vision. The system is designed to **"visualize the invisible"** by extracting micro-oscillations from video streams, providing a software-based alternative to traditional contact accelerometers.

The project bridges the gap between **Physical Phenomena** (vibration and resonance) and **Edge Computing**, utilizing sub-pixel motion tracking and spectral analysis to monitor structural health in real-time.

## Technical Architecture
The system operates on a low-latency pipeline optimized for high-speed image processing:

* **Sub-pixel Feature Tracking:** Utilizes the **Lucas-Kanade Pyramidal Optical Flow** algorithm to detect displacements at a sub-pixel level, enabling the detection of high-frequency micro-vibrations.
* **Signal Detrending:** Implements real-time mean-subtraction to eliminate **DC offset** and low-frequency drift, ensuring the FFT analysis focuses strictly on oscillating components.
* **Spectral Decomposition:** Fast Fourier Transform (FFT) is used to convert time-domain displacement data into the frequency domain ($Hz$) for harmonic identification.
* **High-Speed I/O:** Optimized for 60+ FPS processing on standard hardware, with an architecture ready for migration to **C++/CUDA** for ultra-high-speed (1000 FPS+) industrial cameras.

## Tech Stack
* **Language:** Python 3.x (Architected for C++ porting)
* **Vision Engine:** OpenCV (Optical Flow / ROI Management)
* **Signal Processing:** SciPy (FFT), NumPy (Vectorized Matrix Operations)
* **Visualization:** Matplotlib (Spectral Density Plots)

## System Performance
| Metric | Performance |
| :--- | :--- |
| **Tracking Accuracy** | Sub-pixel (Lucas-Kanade) |
| **Filtering** | DC-Removal / Mean Detrending |
| **Domain Analysis** | Power Spectral Density (PSD) |
| **Execution Target** | Ubuntu / Linux Edge (Jetson/NUC) |

## Implementation Methodology
1.  **ROI Selection:** The system initializes a tracking point on a high-contrast mechanical surface.
2.  **Displacement Mapping:** Frame-by-frame coordinate shifts are recorded as a time-series signal.
3.  **Frequency Analysis:** The signal is processed through an FFT window to isolate dominant resonance peaks, allowing for anomaly detection and mechanical diagnostics.

## Future Scalability
* **GPU Acceleration:** Transitioning Python bottlenecks to **CUDA kernels** to minimize end-to-end latency.
* **Edge Deployment:** Integration with **NVIDIA Jetson** via TensorRT for real-time AI-driven anomaly detection.
* **Multi-Point Sensing:** Scaling from single-point tracking to wide-area non-contact vibrography.

## Analytical Output
The following spectral plot demonstrates the isolation of harmonic frequencies after removing signal bias.

![Vibration Frequency Spectrum](results/fft_vibration_result.jpg)

---
**Developed by:** **Harshita Pahadia** Indian Institute of Technology (IIT) Jodhpur  
