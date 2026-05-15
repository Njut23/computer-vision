#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Program Computer Vision - Manual Object Tracking dengan Webcam
Memilih objek secara manual lalu melakukan tracking dengan KCF Tracker

Cara penggunaan:
    python object_tracking.py
    
Instruksi:
- Klik kiri + drag untuk membuat kotak seleksi pada objek yang ingin di-track
- Lepaskan mouse untuk mulai tracking
- Tekan 'r' untuk reset seleksi dan pilih objek baru
- Tekan 'q' atau ESC untuk keluar
"""

import cv2
import numpy as np

# Variabel global untuk mouse interaction
drawing = False  # True jika sedang menggambar kotak
ix, iy = -1, -1  # Koordinat awal mouse
fx, fy = -1, -1  # Koordinat akhir mouse
selected_roi = None  # Region of Interest yang dipilih
tracking_object = False  # Apakah sedang dalam mode tracking
tracker = None  # KCF Tracker object
init_tracker = False  # Flag untuk inisialisasi tracker
object_hsv_range = None  # Range warna objek yang dipilih (fallback)

def mouse_callback(event, x, y, flags, param):
    global ix, iy, drawing, fx, fy, selected_roi, tracking_object, tracker, init_tracker
    
    if event == cv2.EVENT_LBUTTONDOWN:
        # Mouse ditekan - mulai seleksi
        drawing = True
        ix, iy = x, y
        fx, fy = x, y
        tracking_object = False  # Reset tracking saat mulai seleksi baru
        tracker = None  # Reset tracker
        
    elif event == cv2.EVENT_MOUSEMOVE:
        # Mouse bergerak - update ukuran kotak
        if drawing:
            fx, fy = x, y
            
    elif event == cv2.EVENT_LBUTTONUP:
        # Mouse dilepas - selesai seleksi
        drawing = False
        fx, fy = x, y
        
        # Normalisasi koordinat (pastikan x1 < x2, y1 < y2)
        x1 = min(ix, fx)
        y1 = min(iy, fy)
        x2 = max(ix, fx)
        y2 = max(iy, fy)
        
        # Pastikan seleksi tidak terlalu kecil
        if x2 - x1 > 20 and y2 - y1 > 20:
            selected_roi = (x1, y1, x2, y2)
            tracking_object = True
            init_tracker = True  # Flag untuk inisialisasi tracker di frame berikutnya
            print(f"Objek terpilih: ({x1}, {y1}) sampai ({x2}, {y2})")
            print("Mulai tracking... Tekan 'r' untuk reset")
        else:
            selected_roi = None
            print("Seleksi terlalu kecil, coba lagi!")

def get_object_color_range(hsv_frame, roi):
    """
    Mengambil range warna HSV dari objek yang dipilih
    """
    x1, y1, x2, y2 = roi
    
    # Extract ROI dari HSV frame
    roi_hsv = hsv_frame[y1:y2, x1:x2]
    
    # Hitung statistik warna
    lower = np.percentile(roi_hsv, 5, axis=(0, 1))
    upper = np.percentile(roi_hsv, 95, axis=(0, 1))
    
    # Tambahkan margin untuk toleransi
    margin = np.array([15, 40, 40])
    lower = np.clip(lower - margin, 0, [180, 255, 255])
    upper = np.clip(upper + margin, 0, [180, 255, 255])
    
    return lower, upper

def main():
    global selected_roi, tracking_object, tracker, init_tracker, object_hsv_range
    
    # Buka webcam
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Tidak dapat mengakses webcam!")
        print("Pastikan webcam terhubung dan tidak digunakan aplikasi lain.")
        return
    
    print("=" * 60)
    print("Program Manual Object Tracking dengan Webcam")
    print("Menggunakan KCF Tracker untuk tracking yang lebih akurat")
    print("=" * 60)
    print("\nInstruksi:")
    print("- Klik kiri + drag untuk membuat kotak pada objek yang mau di-track")
    print("- Lepaskan mouse untuk mulai tracking")
    print("- Tekan 'r' untuk reset seleksi dan pilih objek baru")
    print("- Tekan 'q' atau ESC untuk keluar")
    print("=" * 60)
    
    # Setup window dan mouse callback
    window_name = 'Manual Object Tracking - Pilih Objek'
    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, mouse_callback)
    
    kernel = np.ones((5, 5), np.uint8)
    
    while True:
        ret, frame = cap.read()
        
        if not ret:
            print("Error: Tidak dapat membaca frame dari webcam!")
            break
        
        # Flip horizontal agar lebih natural (seperti cermin)
        frame = cv2.flip(frame, 1)
        
        # Convert ke HSV untuk color detection (fallback)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        mask = None
        contours = []
        
        # Jika ada objek yang dipilih dan sedang tracking
        if tracking_object and selected_roi is not None:
            x1, y1, x2, y2 = selected_roi
            w = x2 - x1
            h = y2 - y1
            
            # Inisialisasi tracker jika flag aktif
            if init_tracker:
                tracker = cv2.TrackerKCF_create()
                bbox = (x1, y1, w, h)
                tracker.init(frame, bbox)
                init_tracker = False
                print(f"Tracker diinisialisasi dengan bbox: {bbox}")
            
            # Update tracker jika sudah diinisialisasi
            if tracker is not None:
                success, bbox = tracker.update(frame)
                
                if success:
                    x, y, w, h = [int(v) for v in bbox]
                    
                    # Gambar bounding box dari tracker
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    
                    # Label
                    label = f"Tracked: {w}x{h}"
                    cv2.putText(
                        frame, 
                        label, 
                        (x, y - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 
                        0.5, 
                        (0, 255, 0), 
                        2
                    )
                    
                    # Centroid
                    centroid_x = x + w // 2
                    centroid_y = y + h // 2
                    cv2.circle(frame, (centroid_x, centroid_y), 4, (0, 0, 255), -1)
                    
                    objects_detected = 1
                else:
                    # Tracker gagal, fallback ke color detection
                    print("Tracker kehilangan objek, menggunakan fallback color detection...")
                    if object_hsv_range is None:
                        object_hsv_range = get_object_color_range(hsv, selected_roi)
                        print(f"Color range: {object_hsv_range[0]} - {object_hsv_range[1]}")
                    
                    lower, upper = object_hsv_range
                    
                    # Buat mask berdasarkan warna
                    mask = cv2.inRange(hsv, lower, upper)
                    
                    # Morphological operations untuk membersihkan noise
                    mask = cv2.dilate(mask, kernel, iterations=2)
                    mask = cv2.erode(mask, kernel, iterations=1)
                    
                    # Cari kontur
                    contours, _ = cv2.findContours(
                        mask, 
                        cv2.RETR_EXTERNAL, 
                        cv2.CHAIN_APPROX_SIMPLE
                    )
                    objects_detected = 0
            else:
                objects_detected = 0
        else:
            objects_detected = 0
        
        # Jika menggunakan fallback color detection
        if mask is not None and len(contours) > 0:
            for contour in contours:
                area = cv2.contourArea(contour)
                min_area = 500
                
                if area > min_area:
                    objects_detected += 1
                    
                    x, y, w, h = cv2.boundingRect(contour)
                    
                    # Gambar kotak tracking
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    
                    # Label
                    label = f"Tracked: {w}x{h}"
                    cv2.putText(
                        frame, 
                        label, 
                        (x, y - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 
                        0.5, 
                        (0, 255, 0), 
                        2
                    )
                    
                    # Centroid
                    centroid_x = x + w // 2
                    centroid_y = y + h // 2
                    cv2.circle(frame, (centroid_x, centroid_y), 4, (0, 0, 255), -1)
        
        # Jika sedang menggambar kotak seleksi (dragging)
        if drawing and selected_roi is None:
            x1 = min(ix, fx)
            y1 = min(iy, fy)
            x2 = max(ix, fx)
            y2 = max(iy, fy)
            
            # Gambar kotak seleksi sementara (merah)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(
                frame, 
                "Lepaskan mouse untuk track", 
                (x1, y1 - 10), 
                cv2.FONT_HERSHEY_SIMPLEX, 
                0.5, 
                (0, 0, 255), 
                2
            )
        
        # Jika ada ROI terpilih tapi belum tracking (baru saja dilepas)
        elif selected_roi is not None and not tracking_object:
            x1, y1, x2, y2 = selected_roi
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
        
        # Tampilkan informasi
        cv2.putText(
            frame, 
            f"Objects Tracked: {objects_detected}", 
            (10, 30), 
            cv2.FONT_HERSHEY_SIMPLEX, 
            1, 
            (0, 255, 0), 
            2
        )
        
        if tracking_object:
            status = "TRACKING"
            color = (0, 255, 0)
        else:
            status = "SELECT OBJECT (Click + Drag)"
            color = (0, 0, 255)
        
        cv2.putText(
            frame, 
            status, 
            (10, 60), 
            cv2.FONT_HERSHEY_SIMPLEX, 
            0.7, 
            color, 
            2
        )
        
        cv2.putText(
            frame, 
            "'r' = Reset | 'q' = Quit", 
            (10, 90), 
            cv2.FONT_HERSHEY_SIMPLEX, 
            0.6, 
            (255, 255, 255), 
            2
        )
        
        # Tampilkan frame utama
        cv2.imshow(window_name, frame)
        
        # Tampilkan mask jika sedang tracking (untuk debugging)
        if mask is not None:
            cv2.imshow('Mask (Debug)', mask)
        
        # Handle keyboard input
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q') or key == 27:  # 'q' atau ESC
            break
        elif key == ord('r'):
            # Reset seleksi
            selected_roi = None
            tracking_object = False
            object_hsv_range = None
            tracker = None  # Reset tracker
            init_tracker = False  # Reset flag
            print("Seleksi direset! Silakan pilih objek baru.")
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    print("\nProgram selesai.")

if __name__ == "__main__":
    main()
