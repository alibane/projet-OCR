import time
import os
import sys
import argparse
import watchdog
import watchdog.events
import watchdog.observers
from stage_projet_python import process_images, convert_pdf_to_png, images_to_pdf, delete_folder

# Global variable to store the uploaded file size
uploaded_file_size = None

# ==================================================
# Your PDF processing function
def process_pdf(pdf_file, name_picture, output_folder):
    print(f"Processing file: {pdf_file}")

    
    output_pdf_path = f"C:\\Solution\\Stage\\corrected_images\\{name_picture}_corrected.pdf"
    # Convert PDF to PNG images
    convert_pdf_to_png(pdf_file, output_folder, name_picture)

    # Process images
    process_images(output_folder, name_picture)




    # Convert processed images back to PDF

    images_to_pdf(output_folder, output_pdf_path)

    # Clean up: delete the temporary image folder
    delete_folder(output_folder)
    delete_folder(f"C:\\Solution\\Stage\\watchdog_folder\\{name_picture}.pdf")

# ==================================================

class PDFHandler(watchdog.events.PatternMatchingEventHandler):
    def __init__(self):
        # Set the pattern to monitor for PDF files
        watchdog.events.PatternMatchingEventHandler.__init__(self, patterns=['*.pdf'])
        self.expected_size = None 
    
    # checking the file size
    def monitor_file_size(self, pdf_file):
        global uploaded_file_size
        while uploaded_file_size != self.expected_size:
            self.expected_size = os.path.getsize(pdf_file)
            time.sleep(1)
        return True
    
    # Define the event handler for when a new PDF file is created
    def on_created(self, event):
        global uploaded_file_size
        print(f"New PDF detected: {event.src_path}")
        
        # Extract the file name from the path
        pdf_file = event.src_path
        file_name = os.path.basename(pdf_file)
        name_picture = os.path.splitext(file_name)[0]  # Use the file name as the picture name
        ouput_folder = f"C:\\Solution\\Stage\\corrected_images\\{name_picture}_pictures"

        # get size
        uploaded_file_size = os.path.getsize(pdf_file)
        
        # check file size
        #print(self.monitor_file_size(event.src_path))

        # Process the PDF file
        if self.monitor_file_size:
            process_pdf(pdf_file, name_picture, ouput_folder)

    
#===================================================

# Function to start the watchdog observer
def start_watchdog_observer(scan_dir):

    observer = watchdog.observers.Observer()
    handler = PDFHandler()
    observer.schedule(PDFHandler(), scan_dir, recursive=False)
    observer.start()
    print(f"Watching directory: {scan_dir}")

    try:
         while True:
            time.sleep(1)
    except KeyboardInterrupt:
         observer.stop()
    observer.join()

if __name__ == "__main__":
    # Directory to monitor for new PDF files
    scan_dir = "C:\Solution\Stage\watchdog_folder"
    start_watchdog_observer(scan_dir)
