import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import fft, fftfreq
import time

# --- SETUP ---
cap = cv2.VideoCapture(0)
ret, frame = cap.read()
if not ret:
    print("Camera not found")
    exit()

h, w = frame.shape[:2]
track_pt = np.array([[[w//2, h//2]]], dtype=np.float32) # Locks onto center
prev_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

displacements = []
times = []
start_t = time.time()

print("Capturing... Play the 50Hz sound now!")

while len(displacements) < 400:
    ret, frame = cap.read()
    if not ret: break
    
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    # Lucas-Kanade Optical Flow (Sub-pixel)
    p1, st, err = cv2.calcOpticalFlowPyrLK(prev_gray, gray, track_pt, None)
    
    if st[0] == 1:
        y_val = p1[0][0][1] # Track vertical vibration
        displacements.append(y_val)
        times.append(time.time() - start_t)
        cv2.circle(frame, (int(p1[0][0][0]), int(p1[0][0][1])), 5, (0, 255, 0), -1)

    cv2.imshow("Tracking (Press q to stop)", frame)
    prev_gray = gray
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()

# --- ANALYSIS ---
y = np.array(displacements)
y = y - np.mean(y) # Remove DC Offset (The big spike at 0)
n = len(y)
fs = n / (times[-1] - times[0]) # Sampling Frequency

yf = fft(y)
xf = fftfreq(n, 1/fs)[:n//2]
amp = 2.0/n * np.abs(yf[:n//2])

# --- PLOTTING ---
plt.figure(figsize=(10, 6))
plt.subplot(2, 1, 1)
plt.plot(times, y, color='#1f77b4', linewidth=1)
plt.title("Sub-pixel Displacement Tracking (Time Domain)", fontsize=12)
plt.ylabel("Relative Position")

plt.subplot(2, 1, 2)
plt.plot(xf, amp, color='#d62728', linewidth=1.5)
plt.title("Vibration Frequency Spectrum (FFT)", fontsize=12)
plt.xlabel("Frequency (Hz)")
plt.ylabel("Amplitude")
plt.xlim(1, 100) # Zoom into the relevant vibration range
plt.grid(True, linestyle='--', alpha=0.7)

plt.tight_layout()
plt.savefig("results/fft_vibration_result.jpg", dpi=300) # Saves the professional file
plt.show()

print("Success! Graph saved in 'results/fft_vibration_result.jpg'")