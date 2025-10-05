import sys
import os
from pathlib import Path
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                            QHBoxLayout, QGridLayout, QScrollArea, QLabel, 
                            QSlider, QFileDialog, QMenuBar, QMessageBox,
                            QFrame)
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QSize
from PyQt6.QtGui import QPixmap, QImage, QAction
import cv2
import numpy as np
from PIL import Image
import threading

class ImageProcessor(QThread):
    """Thread for processing images to avoid UI blocking"""
    imageProcessed = pyqtSignal(QPixmap)
    
    def __init__(self, image_path, threshold_value):
        super().__init__()
        self.image_path = image_path
        self.threshold_value = threshold_value
    
    def run(self):
        try:
            # Load image
            image = cv2.imread(str(self.image_path))
            if image is None:
                return
            
            # Convert to grayscale
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
            # Apply adaptive thresholding
            # Using Gaussian adaptive threshold for better faint detail capture
            binary = cv2.adaptiveThreshold(
                gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                cv2.THRESH_BINARY, 11, self.threshold_value
            )
            
            # Convert to QImage
            height, width = binary.shape
            bytes_per_line = width
            q_image = QImage(binary.data, width, height, bytes_per_line, QImage.Format.Format_Grayscale8)
            
            # Convert to QPixmap
            pixmap = QPixmap.fromImage(q_image)
            
            # Let the label handle scaling to fit while maintaining aspect ratio
            self.imageProcessed.emit(pixmap)
            
        except Exception as e:
            print(f"Error processing image: {e}")

class ThumbnailWidget(QLabel):
    """Custom widget for image thumbnails with selection"""
    clicked = pyqtSignal(str)
    
    def __init__(self, image_path):
        super().__init__()
        self.image_path = image_path
        # A4 portrait aspect ratio: 210/297 ≈ 0.707
        # Size calculated for 6 columns with 5px margins
        thumbnail_width = 118
        thumbnail_height = int(thumbnail_width / 0.707)  # A4 portrait ratio
        self.setFixedSize(thumbnail_width, thumbnail_height)
        self.setStyleSheet("""
            QLabel {
                border: 2px solid gray;
                border-radius: 5px;
            }
            QLabel:hover {
                border: 2px solid blue;
            }
        """)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setScaledContents(True)
        self.load_thumbnail()
    
    def load_thumbnail(self):
        """Load and display thumbnail"""
        try:
            pixmap = QPixmap(str(self.image_path))
            if not pixmap.isNull():
                # Scale to fit thumbnail size, accounting for border
                thumbnail_width = 118
                thumbnail_height = int(thumbnail_width / 0.707)  # A4 portrait ratio
                # Subtract border width (2px on each side = 4px total)
                scaled_pixmap = pixmap.scaled(thumbnail_width - 4, thumbnail_height - 4, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
                self.setPixmap(scaled_pixmap)
            else:
                self.setText("Error")
        except Exception as e:
            self.setText("Error")
            print(f"Error loading thumbnail: {e}")
    
    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(str(self.image_path))
    
    def setSelected(self, selected):
        """Update border based on selection"""
        if selected:
            self.setStyleSheet("""
                QLabel {
                    border: 3px solid red;
                    border-radius: 5px;
                }
            """)
        else:
            self.setStyleSheet("""
                QLabel {
                    border: 2px solid gray;
                    border-radius: 5px;
                }
                QLabel:hover {
                    border: 2px solid blue;
                }
            """)

class MonochromeThresholdLocator(QMainWindow):
    def __init__(self):
        super().__init__()
        self.image_paths = []
        self.current_image_path = None
        self.current_threshold = 50  # Default threshold value
        self.thumbnails = []
        self.image_processor = None
        
        self.init_ui()
    
    def init_ui(self):
        self.setWindowTitle("Monochrome Threshold Locator")
        self.setGeometry(100, 100, 1200, 800)
        self.showMaximized()  # Open full screen by default
        
        # Create menu bar
        self.create_menu_bar()
        
        # Create central widget
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # Create main layout
        main_layout = QHBoxLayout(central_widget)
        
        # Left panel for thumbnails
        self.create_thumbnail_panel(main_layout)
        
        # Right panel for image display and controls
        self.create_image_panel(main_layout)
    
    def create_menu_bar(self):
        menubar = self.menuBar()
        
        # File menu
        file_menu = menubar.addMenu('File')
        
        load_action = QAction('Load Images', self)
        load_action.triggered.connect(self.load_images)
        file_menu.addAction(load_action)
        
        file_menu.addSeparator()
        
        exit_action = QAction('Exit', self)
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)
    
    def create_thumbnail_panel(self, main_layout):
        """Create the left panel with thumbnails"""
        # Thumbnail panel
        thumbnail_frame = QFrame()
        thumbnail_frame.setFrameStyle(QFrame.Shape.StyledPanel)
        thumbnail_layout = QVBoxLayout(thumbnail_frame)
        
        # Scroll area for thumbnails
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        
        # Thumbnail container
        self.thumbnail_container = QWidget()
        self.thumbnail_layout = QGridLayout(self.thumbnail_container)
        self.thumbnail_layout.setSpacing(5)
        
        scroll_area.setWidget(self.thumbnail_container)
        thumbnail_layout.addWidget(scroll_area)
        
        main_layout.addWidget(thumbnail_frame, 2)  # 2/3 of the width
    
    def create_image_panel(self, main_layout):
        """Create the right panel for image display and controls"""
        image_frame = QFrame()
        image_frame.setFrameStyle(QFrame.Shape.StyledPanel)
        image_layout = QVBoxLayout(image_frame)
        
        # Image display
        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setMinimumSize(200, 200)
        self.image_label.setScaledContents(True)  # Enable scaling to fit
        self.image_label.setStyleSheet("""
            QLabel {
                border: 1px solid gray;
                background-color: white;
            }
        """)
        self.image_label.setText("No image selected")
        
        # Threshold slider (moved to bottom)
        threshold_layout = QHBoxLayout()
        threshold_layout.addWidget(QLabel("Threshold:"))
        
        self.threshold_slider = QSlider(Qt.Orientation.Horizontal)
        self.threshold_slider.setRange(0, 255)
        self.threshold_slider.setValue(self.current_threshold)
        self.threshold_slider.valueChanged.connect(self.on_threshold_changed)
        
        self.threshold_value_label = QLabel(str(self.current_threshold))
        self.threshold_value_label.setMinimumWidth(40)
        
        threshold_layout.addWidget(self.threshold_slider)
        threshold_layout.addWidget(self.threshold_value_label)
        
        # Add to layout - image first, then slider at bottom
        image_layout.addWidget(self.image_label, 1)  # Give image most of the space
        image_layout.addLayout(threshold_layout, 0)  # Slider at bottom
        
        main_layout.addWidget(image_frame, 1)  # 1/3 of the width
    
    def load_images(self):
        """Load images from selected folder"""
        folder_path = QFileDialog.getExistingDirectory(self, "Select Folder with Images")
        
        if folder_path:
            self.image_paths = []
            self.thumbnails = []
            
            # Clear existing thumbnails
            for i in reversed(range(self.thumbnail_layout.count())):
                self.thumbnail_layout.itemAt(i).widget().setParent(None)
            
            # Supported extensions
            extensions = {'.jpg', '.jpeg', '.tiff', '.tif', '.png'}
            
            # Find all image files
            folder = Path(folder_path)
            for file_path in folder.iterdir():
                if file_path.suffix.lower() in extensions and file_path.is_file():
                    self.image_paths.append(file_path)
            
            if not self.image_paths:
                QMessageBox.information(self, "No Images", "No supported image files found in the selected folder.")
                return
            
            # Create thumbnails
            self.create_thumbnails()
            
            # Select first image if available
            if self.image_paths:
                self.select_image(self.image_paths[0])
    
    def create_thumbnails(self):
        """Create thumbnail widgets for all images"""
        columns = 6
        row = 0
        col = 0
        
        for i, image_path in enumerate(self.image_paths):
            thumbnail = ThumbnailWidget(image_path)
            thumbnail.clicked.connect(self.select_image)
            self.thumbnails.append(thumbnail)
            
            self.thumbnail_layout.addWidget(thumbnail, row, col)
            
            col += 1
            if col >= columns:
                col = 0
                row += 1
    
    def select_image(self, image_path):
        """Select an image and update display"""
        self.current_image_path = image_path
        
        # Update thumbnail selection
        for i, thumbnail in enumerate(self.thumbnails):
            thumbnail.setSelected(self.image_paths[i] == image_path)
        
        # Process the image with current threshold
        self.process_current_image()
    
    def on_threshold_changed(self, value):
        """Handle threshold slider change"""
        self.current_threshold = value
        self.threshold_value_label.setText(str(value))
        
        # Process current image with new threshold
        if self.current_image_path:
            self.process_current_image()
    
    def process_current_image(self):
        """Process the current image with the current threshold"""
        if not self.current_image_path:
            return
        
        # Cancel any existing processing
        if self.image_processor and self.image_processor.isRunning():
            self.image_processor.terminate()
            self.image_processor.wait()
        
        # Create new processor
        self.image_processor = ImageProcessor(self.current_image_path, self.current_threshold)
        self.image_processor.imageProcessed.connect(self.update_image_display)
        self.image_processor.start()
    
    def update_image_display(self, pixmap):
        """Update the image display with processed image"""
        self.image_label.setPixmap(pixmap)

def main():
    app = QApplication(sys.argv)
    window = MonochromeThresholdLocator()
    window.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
