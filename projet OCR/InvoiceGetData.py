import os
import time
import cv2
import json
import shutil
import spacy
import re
from datetime import datetime
import numpy as np
import xml.etree.ElementTree as ET
from PIL import Image
from pdf2image import convert_from_path
from paddleocr import PaddleOCR
from watchdog.events import PatternMatchingEventHandler
from watchdog.observers import Observer
import pytesseract
from skimage import io
from skimage.transform import rotate
from skimage.color import rgb2gray
from deskew import determine_skew


# Path to poppler for PDF conversion
poppler_path = '.\\poppler\\Library\\bin'
os.environ['TESSDATA_PREFIX'] = r'C:\Program Files\Tesseract-OCR\tessdata'
# Set the path to Tesseract executable
pytesseract.pytesseract.tesseract_cmd = r'C:\\Program Files\\Tesseract-OCR\\tesseract.exe'


def clean_text(text):
    # Replace newline characters with a space
    text = text.replace('\n', ' ')

    # Replace double quotes with escaped double quotes
    text = text.replace('"', '\\"')

    return text

# Generate a unique ID based on the current time
def generate_unique_id():
    return datetime.now().strftime("%Y%m%d%H%M%S%f")


def rename_folder(old_folder_path, new_folder_path):
    try:
        os.rename(old_folder_path, new_folder_path)
        print(f"Folder renamed from {old_folder_path} to {new_folder_path}")
    except FileNotFoundError:
        print(f"Error: The folder {old_folder_path} does not exist")
    except PermissionError:
        print(f"Error: Permission denied to rename the folder {old_folder_path}")
    except Exception as e:
        print(f"An error occurred: {e}")

# Convert PDF to PNG images
def convert_pdf_to_png(pdf_path, output_folder, name_picture):
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    images = convert_from_path(pdf_path, dpi=800, poppler_path=poppler_path)
    for i, image in enumerate(images):
        output_path = os.path.join(output_folder, f'{name_picture}_page{i + 1}_corrected.png')
        image.save(output_path, 'PNG')
        print(f"Saved {output_path}")


# Convert images to a single PDF
def images_to_pdf(image_folder, output_pdf_path):
    image_files = [f for f in os.listdir(image_folder) if f.endswith(('png', 'jpg', 'jpeg', 'tiff', 'bmp', 'gif'))]
    image_files.sort()
    image_list = []
    for image_file in image_files:
        img_path = os.path.join(image_folder, image_file)
        img = Image.open(img_path)
        if img.mode == 'RGBA':
            img = img.convert('RGB')
        image_list.append(img)
    if image_list:
        image_list[0].save(output_pdf_path, save_all=True, append_images=image_list[1:])
        print(f"PDF saved at: {output_pdf_path}")


# Denoise image
def denoise_image_bilateral(image_path, output_path, d=9, sigmaColor=75, sigmaSpace=75):
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: Unable to load image at path '{image_path}'")
        return
    resized_image = cv2.resize(image, (0, 0), fx=0.5, fy=0.5)
    denoised_image = cv2.bilateralFilter(resized_image, d, sigmaColor, sigmaSpace)
    cv2.imwrite(output_path, denoised_image)
    print(f"Denoised image saved at {output_path}")



# Get image orientation
def get_image_orientation(image_path):
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: Could not load image from {image_path}")
        return None
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    osd = pytesseract.image_to_osd(gray)
    rotation_angle = int(re.search('(?<=Rotate: )\d+', osd).group(0))
    return rotation_angle


# Rotate image
def rotate_image(image_path, angle, output_path):
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: Could not load image from {image_path}")
        return
    (h, w) = image.shape[:2]
    center = (w // 2, h // 2)
    if angle == 90 or angle == 270:
        rotated = cv2.transpose(image)
        rotated = cv2.flip(rotated, 1 if angle == 90 else 0)
    else:
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(image, M, (w, h))
    cv2.imwrite(output_path, rotated)
    print(f"Rotated image saved at {output_path}")


# Sharpen image
def sharpen_image(image_path, output_path, kernel_size=(5, 5), sigma=1.0, alpha=1.5, beta=-0.5):
    img = cv2.imread(image_path)
    if img is None:
        print(f"Error: Unable to load image at path '{image_path}'")
        return
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(img_gray, kernel_size, sigma)
    sharpened = cv2.addWeighted(img_gray, alpha, blurred, beta, 0)
    sharpened_bgr = cv2.cvtColor(sharpened, cv2.COLOR_GRAY2BGR)
    cv2.imwrite(output_path, sharpened_bgr)
    print(f"Sharpened image saved at {output_path}")


# Remove border
def remove_border(image_path, output_path):
    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    max_area = 0
    best_contour = None
    for contour in contours:
        area = cv2.contourArea(contour)
        if area > max_area:
            max_area = area
            best_contour = contour
    if best_contour is not None:
        x, y, w, h = cv2.boundingRect(best_contour)
        cropped_img = img[y:y + h, x:x + w]
        cv2.imwrite(output_path, cropped_img)
        print(f"Cropped image saved at {output_path}")
    else:
        print("No contour found, unable to remove border.")


# Inverse text correction
def inverse_text_correction(image_path, output_path):
    img = cv2.imread(image_path)
    if img is None:
        print(f"Error: Unable to load image at path '{image_path}'")
        return
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mean_intensity = np.mean(gray)
    if mean_intensity < 127:
        inverted_img = cv2.bitwise_not(gray)
        cv2.imwrite(output_path, inverted_img)
        print(f"Inverse corrected image saved at {output_path}")
    else:
        print(f"Original image in correct form")



#deskew
def deskew(image_path, output_path):
    image = cv2.imread(image_path)

    # Check if the image was successfully loaded
    if image is None:
        print(f"Error: Unable to load image at path '{image_path}'")
        return None

    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Apply Gaussian blur
    blurred = cv2.GaussianBlur(gray, (9, 9), 0)

    # Apply edge detection
    edges = cv2.Canny(blurred, 50, 150, apertureSize=3)

    # Apply Hough Line Transform to find lines in the image
    lines = cv2.HoughLines(edges, 1, np.pi / 180, 200)

    # Check if lines were found
    if lines is None:
        print("Error: No lines found.")
        return image  # Return the original image if no lines were found

    # Calculate the average angle of the lines
    angles = []
    for line in lines:
        rho, theta = line[0]
        angle = (theta * 180 / np.pi) - 90  # Convert from radians to degrees
        if -45 <= angle <= 45:  # Filter out extreme angles that are likely noise
            angles.append(angle)

    # Check if any valid angles were found
    if not angles:
        print("Error: No valid angles found.")
        return image  # Return the original image if no valid angles were found

    # Calculate the median angle
    median_angle = np.median(angles)

    # Rotate the image to correct the skew
    (h, w) = image.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, median_angle, 1.0)
    deskewed_image = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    # Save the result
    cv2.imwrite(output_path, deskewed_image)
    print(f"Deskewed image saved at: {output_path}")

    return deskewed_image



def deskew2(image_path,output_path):
    image = io.imread(image_path)
    grayscale = rgb2gray(image)
    angle = determine_skew(grayscale)
    rotated = rotate(image, angle, resize=True) * 255

    cv2.imwrite(output_path, rotated)


# Process images
def process_images(image_folder, name_picture):
    for i in range(num_images):
        image_path = os.path.join(image_folder, f'{name_picture}_page{i + 1}_corrected.png')
        denoise_image_bilateral(image_path, image_path)
        rotation_angle = get_image_orientation(image_path)

        if rotation_angle != 0:
            rotate_image(image_path, rotation_angle, image_path)
        deskew2(image_path, image_path)
        sharpen_image(image_path, image_path)
        remove_border(image_path, image_path)
        inverse_text_correction(image_path, image_path)


# Delete folder
def delete_folder(path):
    try:
        if os.path.exists(path):
            if os.path.isfile(path):
                os.remove(path)
                print(f"Deleted file: {path}")
            elif os.path.isdir(path):
                shutil.rmtree(path)
                print(f"Deleted folder and its contents: {path}")
            else:
                print(f"Path is neither a file nor a folder: {path}")
        else:
            print(f"Path does not exist: {path}")
    except PermissionError as e:
        print(f"Error deleting {path}: {e}")
    except Exception as e:
        print(f"An error occurred: {e}")

# Extract text using Tesseract OCR
def extract_text_from_image(img_path):
    image = cv2.imread(img_path)
    if image is None:
        print(f"Error: Unable to load image at path '{img_path}'")
        return ""
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    text = pytesseract.image_to_string(gray_image, lang='fra')
    print(clean_text(text))
    return text


# Process PDF
def process_pdf(pdf_file):
    name_pdf = os.path.basename(pdf_file)
    name_folder = os.path.splitext(name_pdf)[0]
    name_picture = f"{name_folder}_image"
    folder_path = os.path.join(output_folder, name_folder)
    convert_pdf_to_png(pdf_file, folder_path, name_picture)
    process_images(folder_path, name_picture)


# Save to txt
def save_to_txt(data, output_path):
    with open(output_path, 'w') as file:
            file.write(data)
    print(f"Text file saved at: {output_path}")


# Extract data using Spacy
def extract_data(text):
    nlp = spacy.load("C:\\Solution\\Stage\\TrainedModel")
    doc = nlp(text)
    invoice_details={}
    extracted_data=""
    for ent in doc.ents:
        invoice_details[ent.label_]=ent.text

    for key,value in invoice_details.items():
        extracted_data += f"{key}: {value}"+"\n"
    return extracted_data

def move_pdf(source_path, destination_path):
    try:
        shutil.move(source_path, destination_path)
    except FileNotFoundError:
        print(f"Source file not found: {source_path}")
    except PermissionError:
        print(f"Permission denied: {source_path} or {destination_path}")
    except Exception as e:
        print(f"An error occurred: {e}")

# Handle new file
def on_created(event):
    if event.src_path.endswith('.pdf'):
        print(f"New PDF detected: {event.src_path}")
        pdf_file = event.src_path
        uploaded_file_size=-1
        while uploaded_file_size != os.path.getsize(pdf_file):
            uploaded_file_size = os.path.getsize(pdf_file)
            time.sleep(1)

        start_time = time.time()
        process_pdf(event.src_path)
        name_pdf = os.path.basename(event.src_path)
        name_folder = os.path.splitext(name_pdf)[0]
        name_picture = f"{name_folder}_image"
        for i in range(num_images):
            image_path = os.path.join(output_folder, f"{name_folder}/{name_picture}_page{i + 1}_corrected.png")
            text = extract_text_from_image(image_path)
            extracted_data = extract_data(text)
            txt_output_path = os.path.join(output_folder, f"{name_folder}/{name_picture}_page{i + 1}.txt")
            save_to_txt(extracted_data, txt_output_path)
        pathtomove=f"{output_folder}/{name_folder}"
        move_pdf(event.src_path,pathtomove)
        PathtoRename=f"{output_folder}/{generate_unique_id()}"
        rename_folder(pathtomove,PathtoRename)
        end_time = time.time()
        time_spent = end_time - start_time
        print(f'Time spent: {time_spent} seconds')
# Watch for changes
class Watcher:
    def __init__(self, folder_to_watch):
        self.observer = Observer()
        self.folder_to_watch = folder_to_watch

    def run(self):
        event_handler = PatternMatchingEventHandler(patterns=["*.pdf"], ignore_patterns=None, ignore_directories=True,
                                                    case_sensitive=True)
        event_handler.on_created = on_created
        self.observer.schedule(event_handler, self.folder_to_watch, recursive=False)
        self.observer.start()
        print(f"Watching folder: {self.folder_to_watch}")
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            self.observer.stop()
        self.observer.join()


# Parameters
num_images = 1  # Number of pages in the PDF to process
output_folder = "C:\\Solution\\Stage\\watchdog_output"

# Run watcher
if __name__ == "__main__":
    folder_to_watch = "C:\\Solution\\Stage\\watchdog_folder"  # Folder to watch for new PDF files
    watcher = Watcher(folder_to_watch)
    watcher.run()
