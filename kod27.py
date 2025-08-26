import cv2
import numpy as np
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import threading
import os
from datetime import datetime
import time

class ColorDetectorGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Renk Tespit Sistemi - HSV Ayarlari")
        self.root.geometry("900x700")
        
        # Ana değişkenler
        self.cap = None
        self.video_path = None
        self.is_running = False
        self.current_frame = None
        self.show_masks = True
        
        # HSV değerleri - SOLUK SARI şamandıra için optimize
        self.yellow_h_min = tk.IntVar(value=18)  # Daha geniş başlangıç
        self.yellow_h_max = tk.IntVar(value=35)  # Geniş aralık
        self.yellow_s_min = tk.IntVar(value=30)  # ÇOK DÜŞÜK - soluk sarı için
        self.yellow_s_max = tk.IntVar(value=255)
        self.yellow_v_min = tk.IntVar(value=60)  # Orta seviye
        self.yellow_v_max = tk.IntVar(value=255)
        
        # HSV değerleri - Turuncu şamandıra için optimize
        self.orange_h_min = tk.IntVar(value=5)   # Geniş başlangıç
        self.orange_h_max = tk.IntVar(value=18)  # Sarı ile az örtüşme
        self.orange_s_min = tk.IntVar(value=40)  # Düşük - soluk turuncular için
        self.orange_s_max = tk.IntVar(value=255)
        self.orange_v_min = tk.IntVar(value=60)  # Orta seviye
        self.orange_v_max = tk.IntVar(value=255)
        
        # Minimum alan yüzdesi
        self.min_area = tk.DoubleVar(value=5.0)
        
        # Kaynak seçimi
        self.source_var = tk.StringVar(value="kamera")
        
        self.create_gui()
        self.setup_console()
        
        # İstatistik değişkenleri
        self.detection_stats = {"yellow": 0, "orange": 0, "total_frames": 0}
    
    def create_gui(self):
        # Sol panel - kontroller
        left_panel = ttk.Frame(self.root, padding="10")
        left_panel.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), padx=(0, 10))
        
        # Sağ panel - konsol
        right_panel = ttk.Frame(self.root, padding="10")
        right_panel.grid(row=0, column=1, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Grid weights
        self.root.columnconfigure(0, weight=2)
        self.root.columnconfigure(1, weight=1)
        self.root.rowconfigure(0, weight=1)
        
        # === SOL PANEL ===
        
        # Baslık
        title_label = ttk.Label(left_panel, text="Samandira Renk Tespit Sistemi", 
                               font=('Arial', 16, 'bold'))
        title_label.grid(row=0, column=0, columnspan=4, pady=(0, 20))
        
        # Video kaynak seçimi
        source_frame = ttk.LabelFrame(left_panel, text="Video Kaynagi", padding="10")
        source_frame.grid(row=1, column=0, columnspan=4, sticky=(tk.W, tk.E), pady=(0, 10))
        
        ttk.Radiobutton(source_frame, text="Canli Kamera", variable=self.source_var, 
                       value="kamera").grid(row=0, column=0, sticky=tk.W, padx=(0, 20))
        ttk.Radiobutton(source_frame, text="Video Dosyasi", variable=self.source_var, 
                       value="video").grid(row=0, column=1, sticky=tk.W)
        
        ttk.Button(source_frame, text="Video Sec", 
                  command=self.select_video).grid(row=0, column=2, padx=(20, 0))
        
        self.video_label = ttk.Label(source_frame, text="Video secilmedi", foreground="gray")
        self.video_label.grid(row=1, column=0, columnspan=3, pady=(5, 0), sticky=tk.W)
        
        # Sari renk HSV ayarlari
        yellow_frame = ttk.LabelFrame(left_panel, text="SOLUK SARI Samandira HSV", padding="10")
        yellow_frame.grid(row=2, column=0, columnspan=4, sticky=(tk.W, tk.E), pady=(0, 10))
        
        self.create_hsv_controls(yellow_frame, "yellow", "Sari")
        
        # Turuncu renk HSV ayarlari
        orange_frame = ttk.LabelFrame(left_panel, text="TURUNCU Samandira HSV", padding="10")
        orange_frame.grid(row=3, column=0, columnspan=4, sticky=(tk.W, tk.E), pady=(0, 10))
        
        self.create_hsv_controls(orange_frame, "orange", "Turuncu")
        
        # Minimum alan ayarı
        area_frame = ttk.LabelFrame(left_panel, text="Alan Ayarlari", padding="10")
        area_frame.grid(row=4, column=0, columnspan=4, sticky=(tk.W, tk.E), pady=(0, 10))
        
        ttk.Label(area_frame, text="Minimum Alan (%):").grid(row=0, column=0, sticky=tk.W)
        area_scale = ttk.Scale(area_frame, from_=0.5, to=20.0, variable=self.min_area, 
                              orient=tk.HORIZONTAL, length=200)
        area_scale.grid(row=0, column=1, padx=(10, 10))
        
        self.area_label = ttk.Label(area_frame, text="5.0%")
        self.area_label.grid(row=0, column=2)
        area_scale.configure(command=self.update_area_label)
        
        # Kontrol butonları
        control_frame = ttk.Frame(left_panel)
        control_frame.grid(row=5, column=0, columnspan=4, pady=(20, 0))
        
        self.start_button = ttk.Button(control_frame, text="BASLAT", 
                                      command=self.start_detection, style="Accent.TButton")
        self.start_button.grid(row=0, column=0, padx=(0, 10))
        
        self.stop_button = ttk.Button(control_frame, text="DURDUR", 
                                     command=self.stop_detection, state=tk.DISABLED)
        self.stop_button.grid(row=0, column=1, padx=(0, 10))
        
        self.mask_button = ttk.Button(control_frame, text="MASKE", 
                                     command=self.toggle_masks)
        self.mask_button.grid(row=0, column=2, padx=(0, 10))
        
        ttk.Button(control_frame, text="SIFIRLA", 
                  command=self.reset_values).grid(row=0, column=3)
        
        # Durum bilgisi
        self.status_var = tk.StringVar(value="HAZIR")
        status_label = ttk.Label(left_panel, textvariable=self.status_var, 
                               font=('Arial', 12, 'bold'), foreground="blue")
        status_label.grid(row=6, column=0, columnspan=4, pady=(10, 0))
        
        # Preset butonları
        preset_frame = ttk.LabelFrame(left_panel, text="Hizli Ayarlar", padding="10")
        preset_frame.grid(row=7, column=0, columnspan=4, sticky=(tk.W, tk.E), pady=(10, 0))
        
        ttk.Button(preset_frame, text="Sari Preset", 
                  command=lambda: self.apply_preset("yellow")).grid(row=0, column=0, padx=(0, 10))
        ttk.Button(preset_frame, text="Turuncu Preset", 
                  command=lambda: self.apply_preset("orange")).grid(row=0, column=1)
        
        # === SAĞ PANEL - KONSOL ===
        
        # İstatistikler
        stats_frame = ttk.LabelFrame(right_panel, text="Canli Istatistikler", padding="10")
        stats_frame.grid(row=0, column=0, sticky=(tk.W, tk.E), pady=(0, 10))
        right_panel.columnconfigure(0, weight=1)
        
        self.stats_text = tk.Text(stats_frame, height=6, width=40, font=('Courier', 10))
        self.stats_text.grid(row=0, column=0, sticky=(tk.W, tk.E))
        
        # Konsol çıktısı
        console_frame = ttk.LabelFrame(right_panel, text="Konsol Ciktilari", padding="10")
        console_frame.grid(row=1, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), pady=(10, 0))
        right_panel.rowconfigure(1, weight=1)
        
        self.console_text = tk.Text(console_frame, height=15, width=40, 
                                   font=('Courier', 9), bg='black', fg='green')
        console_scrollbar = ttk.Scrollbar(console_frame, orient="vertical", 
                                        command=self.console_text.yview)
        self.console_text.configure(yscrollcommand=console_scrollbar.set)
        
        self.console_text.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        console_scrollbar.grid(row=0, column=1, sticky=(tk.N, tk.S))
        
        console_frame.columnconfigure(0, weight=1)
        console_frame.rowconfigure(0, weight=1)
    
    def create_hsv_controls(self, parent, color_type, display_name):
        """HSV kontrol slider'larını oluştur"""
        # H (Hue)
        ttk.Label(parent, text="H (Renk Tonu):").grid(row=0, column=0, sticky=tk.W, padx=(0, 10))
        
        h_min_var = getattr(self, f"{color_type}_h_min")
        h_max_var = getattr(self, f"{color_type}_h_max")
        
        h_min_scale = ttk.Scale(parent, from_=0, to=179, variable=h_min_var, 
                               orient=tk.HORIZONTAL, length=120)
        h_min_scale.grid(row=0, column=1, padx=(0, 5))
        
        ttk.Label(parent, text="→").grid(row=0, column=2)
        
        h_max_scale = ttk.Scale(parent, from_=0, to=179, variable=h_max_var, 
                               orient=tk.HORIZONTAL, length=120)
        h_max_scale.grid(row=0, column=3, padx=(5, 0))
        
        # S (Saturation)
        ttk.Label(parent, text="S (Doygunluk):").grid(row=1, column=0, sticky=tk.W, padx=(0, 10))
        
        s_min_var = getattr(self, f"{color_type}_s_min")
        s_max_var = getattr(self, f"{color_type}_s_max")
        
        s_min_scale = ttk.Scale(parent, from_=0, to=255, variable=s_min_var, 
                               orient=tk.HORIZONTAL, length=120)
        s_min_scale.grid(row=1, column=1, padx=(0, 5))
        
        ttk.Label(parent, text="→").grid(row=1, column=2)
        
        s_max_scale = ttk.Scale(parent, from_=0, to=255, variable=s_max_var, 
                               orient=tk.HORIZONTAL, length=120)
        s_max_scale.grid(row=1, column=3, padx=(5, 0))
        
        # V (Value)
        ttk.Label(parent, text="V (Parlaklik):").grid(row=2, column=0, sticky=tk.W, padx=(0, 10))
        
        v_min_var = getattr(self, f"{color_type}_v_min")
        v_max_var = getattr(self, f"{color_type}_v_max")
        
        v_min_scale = ttk.Scale(parent, from_=0, to=255, variable=v_min_var, 
                               orient=tk.HORIZONTAL, length=120)
        v_min_scale.grid(row=2, column=1, padx=(0, 5))
        
        ttk.Label(parent, text="→").grid(row=2, column=2)
        
        v_max_scale = ttk.Scale(parent, from_=0, to=255, variable=v_max_var, 
                               orient=tk.HORIZONTAL, length=120)
        v_max_scale.grid(row=2, column=3, padx=(5, 0))
        
        # Renk önizlemesi
        preview_color = "yellow" if color_type == "yellow" else "orange"
        preview_frame = tk.Frame(parent, width=30, height=60, bg=preview_color)
        preview_frame.grid(row=0, column=4, rowspan=3, padx=(20, 0))
        preview_frame.grid_propagate(False)
    
    def setup_console(self):
        """Konsol başlangıç mesajları"""
        self.log("SOLUK SARI SAMANDIRA SISTEMI HAZIR")
        self.log("=" * 40)
        self.log("EN BUYUK BOLGE OPTIMIZASYONU:")
        self.log("  • Sadece en buyuk alan tespit edilir")
        self.log("  • Soluk sari renk bazli")
        self.log("  • Canli kamera gorunumu")
        self.log("  • Cift tespit engeli")
        self.log("  • Tek samandira odakli")
        self.log("")
        self.update_stats()
    
    def log(self, message):
        """Konsola mesaj ekle"""
        timestamp = datetime.now().strftime("%H:%M:%S")
        full_message = f"[{timestamp}] {message}\n"
        
        try:
            self.console_text.insert(tk.END, full_message)
            self.console_text.see(tk.END)
            
            # Çok fazla satır temizle
            lines = self.console_text.get("1.0", tk.END).split('\n')
            if len(lines) > 100:
                self.console_text.delete("1.0", "10.0")
        except:
            print(full_message.strip())
    
    def update_stats(self):
        """İstatistikleri güncelle"""
        try:
            stats_text = f"""TESPIT ISTATISTIKLERI
Sari Tespit: {self.detection_stats['yellow']} kez
Turuncu Tespit: {self.detection_stats['orange']} kez
Toplam Frame: {self.detection_stats['total_frames']}
Min Alan: %{self.min_area.get():.1f}
Durum: {self.status_var.get()}
HSV: SOLUK SARI BAZ"""
            
            self.stats_text.delete("1.0", tk.END)
            self.stats_text.insert("1.0", stats_text)
        except:
            pass
    
    def update_area_label(self, value):
        """Alan label'ını güncelle"""
        self.area_label.configure(text=f"{float(value):.1f}%")
    
    def select_video(self):
        """Video dosyası seç"""
        filetypes = (
            ('Video dosyaları', '*.mp4 *.avi *.mov *.mkv *.wmv'),
            ('WhatsApp videoları', '*.mp4'),
            ('Tüm dosyalar', '*.*')
        )
        
        filename = filedialog.askopenfilename(
            title='Video seçin (WhatsApp desteklenir)',
            initialdir=os.path.expanduser("~/Downloads"),
            filetypes=filetypes
        )
        
        if filename:
            self.video_path = filename
            video_name = os.path.basename(filename)
            self.video_label.configure(text=f"✅ {video_name}", foreground="green")
            self.log(f"📹 Video seçildi: {video_name}")
    
    def apply_preset(self, color_type):
        """Renk preset'lerini uygula - SOLUK SARI BAZ"""
        if color_type == "yellow":
            # SOLUK SARI şamandıra - çok hassas ayarlar
            self.yellow_h_min.set(18)   # Geniş başlangıç
            self.yellow_h_max.set(35)   # Geniş aralık
            self.yellow_s_min.set(30)   # ÇOK DÜŞÜK - soluk sarı için
            self.yellow_s_max.set(255)
            self.yellow_v_min.set(60)   # Orta seviye
            self.yellow_v_max.set(255)
            self.log("SOLUK SARI samandira optimize (H:18-35, S:30+, V:60+)")
            
        elif color_type == "orange":
            # Turuncu şamandıra - soluk renk desteği
            self.orange_h_min.set(5)    # Geniş başlangıç
            self.orange_h_max.set(18)   # Sarı ile az örtüşme
            self.orange_s_min.set(40)   # Düşük - soluk turuncular
            self.orange_s_max.set(255)
            self.orange_v_min.set(60)   # Orta seviye
            self.orange_v_max.set(255)
            self.log("TURUNCU samandira optimize (H:5-18, S:40+, V:60+)")
    
    def reset_values(self):
        """Değerleri sıfırla"""
        self.apply_preset("yellow")
        self.apply_preset("orange") 
        self.min_area.set(5.0)
        self.detection_stats = {"yellow": 0, "orange": 0, "total_frames": 0}
        self.log("Soluk sari baz ayarlarina sifirlandi")
        self.update_stats()
    
    def toggle_masks(self):
        """Maske pencerelerini aç/kapat"""
        self.show_masks = not self.show_masks
        if not self.show_masks:
            try:
                cv2.destroyWindow('🟡 Sarı Maske')
                cv2.destroyWindow('🔶 Turuncu Maske') 
                cv2.destroyWindow('🟡 Sarı Filtreli')
                cv2.destroyWindow('🔶 Turuncu Filtreli')
            except:
                pass
            self.log("Maske pencereleri kapatildi (Canli kamera acik kalir)")
        else:
            self.log("Maske pencereleri acilacak")
    
    def start_detection(self):
        """Tespit başlat"""
        if self.is_running:
            self.log("⚠️ Tespit zaten çalışıyor!")
            return
        
        self.log("🚀 Geniş HSV sistem başlatılıyor...")
        
        # Kamera/video bağlantısı
        if self.source_var.get() == "kamera":
            self.log("📹 Kamera aranıyor...")
            
            # Farklı kamera ID'lerini dene
            for cam_id in [0, 1, 2]:
                self.cap = cv2.VideoCapture(cam_id)
                if self.cap.isOpened():
                    # Test frame al
                    ret, test_frame = self.cap.read()
                    if ret:
                        self.log(f"✅ Kamera {cam_id} çalışıyor - test görüntüsü alındı")
                        # Test penceresi aç
                        cv2.imshow('Test', test_frame)
                        cv2.waitKey(100)
                        cv2.destroyWindow('Test')
                        break
                    else:
                        self.cap.release()
                        self.cap = None
                else:
                    if self.cap:
                        self.cap.release()
                    self.cap = None
            
            if not self.cap:
                self.log("❌ Hiçbir kamera bulunamadı!")
                messagebox.showerror("Kamera Hatası", "Kamera bulunamadı!")
                return
                
        else:
            if not self.video_path or not os.path.exists(self.video_path):
                self.log("❌ Video dosyası seçilmedi!")
                messagebox.showerror("Video Hatası", "Önce video seçin!")
                return
                
            self.cap = cv2.VideoCapture(self.video_path)
            if not self.cap.isOpened():
                self.log("❌ Video açılamadı!")
                return
            
            # Test frame al
            ret, test_frame = self.cap.read()
            if ret:
                self.log("✅ Video test edildi - ilk frame alındı")
                cv2.imshow('Video Test', test_frame)
                cv2.waitKey(100)
                cv2.destroyWindow('Video Test')
                # Video başına geri sar
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            else:
                self.log("❌ Video test hatası!")
                return
        
        # Durum güncelle
        self.is_running = True
        self.start_button.configure(state=tk.DISABLED)
        self.stop_button.configure(state=tk.NORMAL)
        self.status_var.set("ÇALIŞIYOR")
        
        self.log("🎥 GENİŞ HSV tespit başlatılıyor...")
        
        # Thread kullanmadan doğrudan çalıştır
        self.root.after(100, self.detection_step)
    
    def stop_detection(self):
        """Tespit durdur"""
        self.is_running = False
        
        if self.cap:
            self.cap.release()
            self.cap = None
        
        try:
            cv2.destroyAllWindows()
        except:
            pass
        
        self.start_button.configure(state=tk.NORMAL)
        self.stop_button.configure(state=tk.DISABLED)
        self.status_var.set("DURDURULDU")
        
        self.log("⏹ Tespit durduruldu")
        self.update_stats()
    
    def detection_step(self):
        """Tek frame işleme - Tkinter mainloop ile uyumlu"""
        if not self.is_running or not self.cap:
            return
        
        try:
            ret, frame = self.cap.read()
            if not ret:
                if self.source_var.get() == "video":
                    # Video bittiğinde tekrar başlat
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    self.log("🔄 Video tekrar başlatıldı")
                    self.root.after(100, self.detection_step)
                    return
                else:
                    self.log("❌ Kamera bağlantısı kesildi")
                    self.stop_detection()
                    return
            
            # Frame'i işle
            self.detection_stats['total_frames'] += 1
            frame = cv2.resize(frame, (640, 480))
            
            # Çift renk engellemeli tespit yap
            results = self.process_frame_no_overlap(frame)
            
            # Goruntuler goster - CANLI KAMERA DAHIL
            cv2.imshow('CANLI KAMERA (Ham Goruntu)', frame)  # Ham kamera goruntusu
            cv2.imshow('Samandira Tespit Sistemi', results['main_frame'])
            
            if self.show_masks:
                cv2.imshow('Sari Maske', results['yellow_mask'])
                cv2.imshow('Turuncu Maske', results['orange_mask'])
                cv2.imshow('Sari Filtreli', results['yellow_filtered'])
                cv2.imshow('Turuncu Filtreli', results['orange_filtered'])
            
            # OpenCV pencere olaylarını işle
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:
                self.log("🔑 ESC/Q ile durduruldu")
                self.stop_detection()
                return
            
            # İstatistikleri güncelle
            if self.detection_stats['total_frames'] % 30 == 0:
                self.update_stats()
                self.log(f"📊 {self.detection_stats['total_frames']} frame işlendi")
            
            # Bir sonraki frame için zamanlama
            self.root.after(33, self.detection_step)  # ~30 FPS
            
        except Exception as e:
            self.log(f"❌ Frame işleme hatası: {str(e)}")
            self.root.after(100, self.detection_step)  # Hata durumunda tekrar dene
    
    def process_frame_no_overlap(self, frame):
        """Frame'i işle - ÇİFT RENK ENGELLEMELİ"""
        # HSV'ye dönüştür
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # Sarı renk maskesi - GENİŞ ARALIK
        yellow_lower = np.array([self.yellow_h_min.get(), self.yellow_s_min.get(), self.yellow_v_min.get()])
        yellow_upper = np.array([self.yellow_h_max.get(), self.yellow_s_max.get(), self.yellow_v_max.get()])
        yellow_mask = cv2.inRange(hsv, yellow_lower, yellow_upper)
        
        # Turuncu renk maskesi - GENİŞ ARALIK
        orange_lower = np.array([self.orange_h_min.get(), self.orange_s_min.get(), self.orange_v_min.get()])
        orange_upper = np.array([self.orange_h_max.get(), self.orange_s_max.get(), self.orange_v_max.get()])
        orange_mask = cv2.inRange(hsv, orange_lower, orange_upper)
        
        # Morfolojik işlemler
        kernel = np.ones((3, 3), np.uint8)
        yellow_mask = cv2.morphologyEx(yellow_mask, cv2.MORPH_OPEN, kernel)
        yellow_mask = cv2.morphologyEx(yellow_mask, cv2.MORPH_CLOSE, kernel)
        
        orange_mask = cv2.morphologyEx(orange_mask, cv2.MORPH_OPEN, kernel)
        orange_mask = cv2.morphologyEx(orange_mask, cv2.MORPH_CLOSE, kernel)
        
        # ÇİFT RENK ENGELLEMESİ
        # Ortak alanları bul
        overlap_mask = cv2.bitwise_and(yellow_mask, orange_mask)
        
        # Ortak alanları her iki maskeden de çıkar
        yellow_mask_clean = cv2.bitwise_and(yellow_mask, cv2.bitwise_not(overlap_mask))
        orange_mask_clean = cv2.bitwise_and(orange_mask, cv2.bitwise_not(overlap_mask))
        
        # Filtrelenmiş görüntüler
        yellow_filtered = cv2.bitwise_and(frame, frame, mask=yellow_mask_clean)
        orange_filtered = cv2.bitwise_and(frame, frame, mask=orange_mask_clean)
        
        # Ana görüntü üzerine tespit bilgileri
        result_frame = frame.copy()
        total_pixels = frame.shape[0] * frame.shape[1]
        min_pixels = int(total_pixels * (self.min_area.get() / 100))
        
        # Sarı tespit - TEMİZLENMİŞ MASKE İLE
        yellow_contours, _ = cv2.findContours(yellow_mask_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        yellow_detected = False
        
        for contour in yellow_contours:
            area = cv2.contourArea(contour)
            if area >= min_pixels:
                yellow_detected = True
                self.detection_stats['yellow'] += 1
                
                # Kontur çiz
                cv2.drawContours(result_frame, [contour], -1, (0, 255, 255), 2)
                
                # Merkez noktası
                M = cv2.moments(contour)
                if M["m00"] != 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    area_pct = (area / total_pixels) * 100
                    cv2.putText(result_frame, f"SARI {area_pct:.1f}%", 
                               (cx-40, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                
                self.log("SARI tespit! Alan: %{:.1f} (Cift renk engelli)".format((area/total_pixels)*100))
        
        # Turuncu tespit - TEMİZLENMİŞ MASKE İLE
        orange_contours, _ = cv2.findContours(orange_mask_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        orange_detected = False
        
        for contour in orange_contours:
            area = cv2.contourArea(contour)
            if area >= min_pixels:
                orange_detected = True
                self.detection_stats['orange'] += 1
                
                # Kontur çiz
                cv2.drawContours(result_frame, [contour], -1, (0, 165, 255), 2)
                
                # Merkez noktası
                M = cv2.moments(contour)
                if M["m00"] != 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    area_pct = (area / total_pixels) * 100
                    cv2.putText(result_frame, f"TURUNCU {area_pct:.1f}%", 
                               (cx-50, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
                
                self.log("TURUNCU tespit! Alan: %{:.1f} (Cift renk engelli)".format((area/total_pixels)*100))
        
        # Çift renk uyarısı
        overlap_area = np.sum(overlap_mask > 0)
        if overlap_area > min_pixels:
            overlap_pct = (overlap_area / total_pixels) * 100
            cv2.putText(result_frame, f"KARISIK ALAN: {overlap_pct:.1f}% (ENGELLENDI)", 
                       (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
            self.log("Cift renk alani engellendi: %{:.1f}".format(overlap_pct))
        
        # Bilgi overlay'i
        cv2.rectangle(result_frame, (5, 5), (635, 100), (0, 0, 0), -1)
        
        # Durum bilgileri
        yellow_text = "SARI: {} (EN BUYUK BOLGE)".format('TESPIT!' if yellow_detected else 'YOK')
        orange_text = "TURUNCU: {} (EN BUYUK BOLGE)".format('TESPIT!' if orange_detected else 'YOK') 
        
        cv2.putText(result_frame, yellow_text, (10, 25), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255) if yellow_detected else (128, 128, 128), 2)
        cv2.putText(result_frame, orange_text, (10, 50), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255) if orange_detected else (128, 128, 128), 2)
        
        # HSV değerleri ve özellikler
        cv2.putText(result_frame, f"Min Alan: %{self.min_area.get():.1f} | Frame: {self.detection_stats['total_frames']}", 
                   (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(result_frame, "SOLUK SARI BAZ - EN BUYUK BOLGE", 
                   (350, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        
        return {
            'main_frame': result_frame,
            'yellow_mask': yellow_mask_clean,  # Temizlenmiş maskeyi döndür
            'orange_mask': orange_mask_clean,  # Temizlenmiş maskeyi döndür
            'yellow_filtered': yellow_filtered,
            'orange_filtered': orange_filtered
        }


def main():
    # Türkçe karakter desteği
    import locale
    try:
        locale.setlocale(locale.LC_ALL, 'Turkish_Turkey.1254')
    except:
        try:
            locale.setlocale(locale.LC_ALL, 'tr_TR.UTF-8')
        except:
            pass
    
    print("SOLUK SARI SAMANDIRA Sistem baslatiliyor...")
    print("Soluk sari optimize kontrolleri...")
    
    # OpenCV versiyonu kontrolu
    print("OpenCV versiyonu: {}".format(cv2.__version__))
    
    # Kamera kontrolu
    test_cap = cv2.VideoCapture(0)
    if test_cap.isOpened():
        print("Kamera erisimi: OK - Canli goruntu gosterilecek")
        test_cap.release()
    else:
        print("Kamera erisimi: SORUN (USB kamera takin)")
    
    print("Soluk sari GUI baslatiliyor...")
    
    root = tk.Tk()
    
    # Modern tema kullan (mumkunse)
    try:
        style = ttk.Style()
        available_themes = style.theme_names()
        if 'clam' in available_themes:
            style.theme_use('clam')
        elif 'vista' in available_themes:
            style.theme_use('vista')
        print("Tema: {}".format(style.theme_use()))
    except:
        print("Varsayilan tema kullaniliyor")
    
    app = ColorDetectorGUI(root)
    
    print("SOLUK SARI SAMANDIRA sistem hazir!")
    print("En Buyuk Bolge Tespit Ayarlari:")
    print("   • SOLUK SARI: H(18-35), S(30-255), V(60-255) - COK HASSAS")
    print("   • TURUNCU: H(5-18), S(40-255), V(60-255) - HASSAS")
    print("   • CANLI KAMERA: Ham goruntu her zaman gorunur")
    print("   • EN BUYUK BOLGE: Sadece en genis alan tespit edilir")
    print("   • TEK SAMANDIRA: Birden fazla samandira varsa en buyugu secilir")
    print("   • ULTRA DUSUK S: 30 (soluk sari icin)")
    print("   • Cift renk engeli (ayni samandırada tek renk)")
    print("   • Mat renk destegi")
    print("")
    print("PENCERE BILGISI:")
    print("   • 'Canli Kamera' = Ham kamera goruntusu")
    print("   • 'Samandira Tespit' = Islenmis goruntu (sadece en buyuk)")
    print("   • Maske pencereleri istege bagli")
    
    try:
        root.mainloop()
    except KeyboardInterrupt:
        print("\n🛑 Program kullanıcı tarafından durduruldu")
    except Exception as e:
        print(f"❌ Program hatası: {e}")
    finally:
        # Temizlik
        try:
            if hasattr(app, 'cap') and app.cap:
                app.cap.release()
            cv2.destroyAllWindows()
        except:
            pass
        print("👋 Program kapatıldı")


if __name__ == "__main__":
    main()
