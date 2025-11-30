import sys
import requests
from PyQt5.QtWidgets import (QApplication, QMainWindow, QVBoxLayout, QHBoxLayout, 
                             QPushButton, QLabel, QFileDialog, QWidget, QFrame,
                             QProgressBar, QMessageBox, QListWidget, QTextEdit)
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QPixmap

class PredictionThread(QThread):
    prediction_finished = pyqtSignal(dict)
    error_occurred = pyqtSignal(str)
    
    def __init__(self, image_path):
        super().__init__()
        self.image_path = image_path
    
    def run(self):
        try:
            with open(self.image_path, 'rb') as f:
                files = {'file': f}
                response = requests.post('http://localhost:5000/predict', files=files)
                
            if response.status_code == 200:
                self.prediction_finished.emit(response.json())
            else:
                self.error_occurred.emit(f"API Error: {response.status_code}")
        except Exception as e:
            self.error_occurred.emit(f"Connection error: {str(e)}")

class DogBreedClassifierApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('Классификатор пород собак')
        self.setFixedSize(900, 700)
        
        self.setStyleSheet("""
            QMainWindow { background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #667eea, stop:1 #764ba2); }
            QWidget { background: transparent; background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #764ba2, stop:1 #667eea);}
            QFrame { background: rgba(255, 255, 255, 0.95); border-radius: 15px; border: 2px solid #ddd; }
            QPushButton {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #667eea, stop:1 #764ba2);
                border: none; border-radius: 10px; color: white; padding: 12px 24px;
                font-size: 14px; font-weight: bold;
            }
            QPushButton:hover { background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #764ba2, stop:1 #667eea); }
            QPushButton:disabled { background: #cccccc; color: #666666; }
            QLabel { color: #333; font-size: 14px; }
            QProgressBar { border: 2px solid #ddd; border-radius: 10px; background: white; }
            QProgressBar::chunk { background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #667eea, stop:1 #764ba2); }
            QListWidget { border: 2px solid #ddd; border-radius: 10px; background: white; font-size: 14px; padding: 5px; }
            QTextEdit { border: 2px solid #ddd; border-radius: 10px; background: white; font-size: 13px; padding: 10px; }
        """)
        
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        layout = QVBoxLayout(central_widget)
        
        title = QLabel('Классификатор пород собак')
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet("color: white; font-size: 28px; font-weight: bold; padding: 20px; background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #764ba2, stop:1 #667eea)")
        layout.addWidget(title)
        
        content_layout = QHBoxLayout()
        
        left_panel = QFrame()
        left_layout = QVBoxLayout(left_panel)
        
        self.upload_btn = QPushButton('Загрузить изображение собаки')
        self.upload_btn.clicked.connect(self.upload_image)
        left_layout.addWidget(self.upload_btn)
        
        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setStyleSheet("border: 3px dashed #ccc; border-radius: 10px; min-height: 300px; background: white;")
        self.image_label.setText("Изображение не выбрано")
        left_layout.addWidget(self.image_label)
        
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        left_layout.addWidget(self.progress_bar)
        
        right_panel = QFrame()
        right_layout = QVBoxLayout(right_panel)
        
        results_title = QLabel('Результаты классификации')
        results_title.setStyleSheet("font-size: 18px; font-weight: bold; margin-bottom: 10px;")
        right_layout.addWidget(results_title)
        
        self.results_list = QListWidget()
        right_layout.addWidget(self.results_list)
        
        info_title = QLabel('Информация о предсказании')
        info_title.setStyleSheet("font-size: 16px; font-weight: bold; margin-top: 10px; margin-bottom: 5px;")
        right_layout.addWidget(info_title)
        
        self.info_text = QTextEdit()
        self.info_text.setReadOnly(True)
        self.info_text.setMaximumHeight(120)
        self.info_text.setHtml("<div style='color: #666; font-style: italic;'>Загрузите изображение собаки</div>")
        right_layout.addWidget(self.info_text)
        
        content_layout.addWidget(left_panel, 1)
        content_layout.addWidget(right_panel, 1)
        layout.addLayout(content_layout)
        
        control_layout = QHBoxLayout()
        
        self.predict_btn = QPushButton('Определить породу')
        self.predict_btn.clicked.connect(self.predict_breed)
        self.predict_btn.setEnabled(False)
        control_layout.addWidget(self.predict_btn)
        
        self.clear_btn = QPushButton('Очистить')
        self.clear_btn.clicked.connect(self.clear_all)
        control_layout.addWidget(self.clear_btn)
        
        layout.addLayout(control_layout)
        
        self.current_image_path = None
        
    def upload_image(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Выберите изображение собаки", "", "Image Files (*.png *.jpg *.jpeg *.bmp)")
        if file_path:
            self.current_image_path = file_path
            pixmap = QPixmap(file_path)
            scaled_pixmap = pixmap.scaled(400, 300, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            self.image_label.setPixmap(scaled_pixmap)
            self.predict_btn.setEnabled(True)
            self.results_list.clear()
            self.info_text.setHtml("<div style='color: #666;'>Изображение загружено!</div>")
            
    def predict_breed(self):
        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, 0)
        self.predict_btn.setEnabled(False)
        
        self.prediction_thread = PredictionThread(self.current_image_path)
        self.prediction_thread.prediction_finished.connect(self.on_prediction_finished)
        self.prediction_thread.error_occurred.connect(self.on_prediction_error)
        self.prediction_thread.start()
        
    def on_prediction_finished(self, result):
        self.progress_bar.setVisible(False)
        self.predict_btn.setEnabled(True)
        
        predictions = result['predictions']
        self.results_list.clear()
        
        for pred in predictions:
            item_text = f"{pred['rank']}. {pred['breed']} - {pred['probability']:.2f}%"
            self.results_list.addItem(item_text)
        
        top_prediction = predictions[0]
        info_text = f"<b>🏆 Наиболее вероятная порода:</b> {top_prediction['breed']}<br><b>📈 Уверенность:</b> {top_prediction['probability']:.2f}%"
        self.info_text.setHtml(info_text)
            
    def on_prediction_error(self, error_message):
        self.progress_bar.setVisible(False)
        self.predict_btn.setEnabled(True)
        QMessageBox.critical(self, "Ошибка", f"Не удалось выполнить классификацию:\n{error_message}")
        
    def clear_all(self):
        self.current_image_path = None
        self.image_label.clear()
        self.image_label.setText("Изображение не выбрано")
        self.results_list.clear()
        self.info_text.setHtml("<div style='color: #666; font-style: italic;'>Загрузите изображение собаки</div>")
        self.predict_btn.setEnabled(False)
        self.progress_bar.setVisible(False)

if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = DogBreedClassifierApp()
    window.show()
    sys.exit(app.exec_())