import os
import img2pdf
from PIL import Image
from pdf2image import convert_from_path
import cv2
import numpy as np
import pytesseract
import re
import shutil

poppler_path = '.\\poppler\\Library\\bin'
num_images = 0 
def convert_pdf_to_png(pdf_path, output_folder, name_picture):
    global num_images
    # Ensure the output folder exists
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
    
    # Convert PDF to a list of images
    images = convert_from_path(pdf_path, dpi=800, poppler_path=poppler_path)  # You can adjust the DPI value for better quality
    num_images = len(images)
    # Save each page as a PNG file
    for i, image in enumerate(images):
        output_path = os.path.join(output_folder, f'{name_picture}_page{i+1}_corrected.png')
        image.save(output_path, 'PNG')
        print(f"Saved {output_path}")
    


# Example usage:
# name_picture = 'Ingram'
# pdf_file = f'C:\\Users\\USER\\Downloads\\{name_picture}.pdf'
# output_folder = f'C:\\Users\\USER\\Pictures\\{name_picture}'

# convert_pdf_to_png(pdf_file, output_folder, name_picture)

# ===================================================================

def images_to_pdf(image_folder, output_pdf_path):
    # Get a list of all image files in the folder
    image_files = [f for f in os.listdir(image_folder) if f.endswith(('png', 'jpg', 'jpeg', 'tiff', 'bmp', 'gif'))]
    image_files.sort()  # Sort the images by name

    # Create a list of image objects
    image_list = []
    for image_file in image_files:
        img_path = os.path.join(image_folder, image_file)
        img = Image.open(img_path)
        if img.mode == 'RGBA':
            img = img.convert('RGB')
        image_list.append(img)

    # Save all images to a single PDF file
    if image_list:
        image_list[0].save(output_pdf_path, save_all=True, append_images=image_list[1:])
        print(f"PDF saved at: {output_pdf_path}")
    else:
        print("No images found in the folder.")


# =========================================================================================

def denoise_image_bilateral(image_path, output_path, d=9, sigmaColor=75, sigmaSpace=75):
    # Read the image
    image = cv2.imread(image_path)
    
    # Check if the image was successfully loaded
    if image is None:
        print(f"Error: Unable to load image at path '{image_path}'")
        return
    
    # Resize the image to reduce processing time (adjust dimensions as needed)
    resized_image = cv2.resize(image, (0, 0), fx=0.5, fy=0.5)  # Resize to 50% of original size
    
    # Apply Bilateral Filter
    denoised_image = cv2.bilateralFilter(resized_image, d, sigmaColor, sigmaSpace)
    
    # Save the denoised image
    cv2.imwrite(output_path, denoised_image)
    print(f"Denoised image saved at {output_path}")

# ============================================================================================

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
    
    if lines is None:
        print("Error: No lines found.")
        return None
    
    # Calculate the average angle of the lines
    angles = []
    for line in lines:
        rho, theta = line[0]
        angle = (theta * 180 / np.pi) - 90  # Convert from radians to degrees
        angles.append(angle)
    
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

# =====================================================================================================

# Specify the path to the Tesseract executable
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'


def get_image_orientation(image_path):
    # Read the image
    image = cv2.imread(image_path)

    # Check if the image was successfully loaded
    if image is None:
        print(f"Error: Could not load image from {image_path}")
        return None

    # Convert the image to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Use pytesseract to detect the text orientation
    osd = pytesseract.image_to_osd(gray)
    rotation_angle = int(re.search('(?<=Rotate: )\d+', osd).group(0))

    print(f"Detected rotation angle by Tesseract: {rotation_angle}")
    return rotation_angle


def rotate_image(image_path, angle, output_path):
    # Read the image
    image = cv2.imread(image_path)

    # Check if the image was successfully loaded
    if image is None:
        print(f"Error: Could not load image from {image_path}")
        return

    # Get the image dimensions
    (h, w) = image.shape[:2]

    # Calculate the center of the image
    center = (w // 2, h // 2)

    # Perform the rotation
    if angle == 90 or angle == 270:
        rotated = cv2.transpose(image)
        rotated = cv2.flip(rotated, 1 if angle == 90 else 0)
    else:
        M = cv2.getRotationMatrix2D(center, -angle, 1.0)
        rotated = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    # Save the rotated image
    cv2.imwrite(output_path, rotated)
    print(f"Rotated image saved at {output_path}")


# ===========================================================================================

def sharpen_image(image_path, output_path, kernel_size=(5, 5), sigma=1.0, alpha=1.5, beta=-0.5):
    # Read the image
    img = cv2.imread(image_path)
    
    # Check if the image was successfully loaded
    if img is None:
        print(f"Error: Unable to load image at path '{image_path}'")
        return
    
    # Convert image to grayscale
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Apply GaussianBlur to reduce noise
    blurred = cv2.GaussianBlur(img_gray, kernel_size, sigma)
    
    # Apply unsharp masking
    sharpened = cv2.addWeighted(img_gray, alpha, blurred, beta, 0)
    
    # Convert back to BGR (if needed)
    sharpened_bgr = cv2.cvtColor(sharpened, cv2.COLOR_GRAY2BGR)
    
    # Save the sharpened image
    cv2.imwrite(output_path, sharpened_bgr)
    print(f"Sharpened image saved at {output_path}")

# =================================================================================================

def remove_border(image_path, output_path):
    # Read the image
    img = cv2.imread(image_path)
    
    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Apply binary thresholding
    _, thresh = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY)
    
    # Find contours
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Find the largest contour (assumed to be the document)
    max_area = 0
    best_contour = None
    for contour in contours:
        area = cv2.contourArea(contour)
        if area > max_area:
            max_area = area
            best_contour = contour
    
    # Get the bounding box of the largest contour
    if best_contour is not None:
        x, y, w, h = cv2.boundingRect(best_contour)
        
        # Crop the image using the bounding box
        cropped_img = img[y:y+h, x:x+w]
        
        # Save the cropped image
        cv2.imwrite(output_path, cropped_img)
        print(f"Cropped image saved at {output_path}")
    else:
        print("No contour found, unable to remove border.")


# =============================================================================================

def inverse_text_correction(image_path, output_path):
    # Read the image
    img = cv2.imread(image_path)
    
    if img is None:
        print(f"Error: Unable to load image at path '{image_path}'")
        return
    
    # Convert image to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Calculate mean pixel intensity
    mean_intensity = np.mean(gray)
    
    # Determine if the image is in conventional form (black text on white background)
    if mean_intensity < 127:  # If mean intensity is high (light background)
        # Invert the image to transform text to black and background to white
        inverted_img = cv2.bitwise_not(gray)
        cv2.imwrite(output_path, inverted_img)
        print(f"Inverse corrected image saved at {output_path}")
    else:
        print(f"Original image in correct form")
    

# ===================================================================

def process_images(image_folder, name_picture):
    for i in range(num_images):
        image_path = os.path.join(image_folder, f'{name_picture}_page{i+1}_corrected.png')
        
        # Denoise the image
        denoise_image_bilateral(image_path, image_path)
        
        # Deskew the image
        deskew(image_path, image_path)
        
        # Get image orientation and rotate if necessary
        rotation_angle = get_image_orientation(image_path)
        if rotation_angle != 0:
            rotate_image(image_path, rotation_angle, image_path)
        
        # Sharpen the image
        sharpen_image(image_path, image_path)
        
        # Remove borders
        remove_border(image_path, image_path)
        
        # Inverse text correction
        inverse_text_correction(image_path, image_path)

# process_images(output_folder, name_picture)

# ==================================================
# output_pdf_path = f'C:\\Users\\USER\\Downloads\\{name_picture}_corrected.pdf'
# images_to_pdf(output_folder,output_pdf_path)

# ================================================================
def delete_folder(path):
    try:
        # Check if the path exists
        if os.path.exists(path):
            # Check if the path is a file or a directory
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

# delete_folder(output_folder)
