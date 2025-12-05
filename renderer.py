import os
import cv2
import numpy as np
import time
from glob import glob
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm

def process_file(file_path, input_root, output_root, quality=90):
    """
    Reads a WebP file, extracts color/alpha, stacks them side-by-side,
    and saves as a high-quality JPEG.
    Handles RGB images (no alpha) by creating a fully opaque mask.
    """
    try:
        # 1. Load Image (Any format supported by OpenCV)
        # IMREAD_UNCHANGED is crucial to get the Alpha channel if it exists
        img = cv2.imread(file_path, cv2.IMREAD_UNCHANGED)
        if img is None:
            return False, "Load failed"

        h, w = img.shape[:2]
        
        # 2. Extract channels
        if img.ndim == 3 and img.shape[2] == 4:
            # Standard BGRA (Blue, Green, Red, Alpha)
            b, g, r, a = cv2.split(img)
        elif img.ndim == 3 and img.shape[2] == 3:
            # BGR only (No Alpha) -> Assume Opaque (Alpha = 255)
            b, g, r = cv2.split(img)
            # Create a white (255) mask of the same size
            a = np.full((h, w), 255, dtype=np.uint8)
        elif img.ndim == 2:
            # Grayscale -> Treat as BGR + Opaque
            b = g = r = img
            a = np.full((h, w), 255, dtype=np.uint8)
        else:
            return False, f"Unsupported format: {img.shape}"

        # 3. Create Side-by-Side canvas (Double Width)
        # Left: Color (BGR)
        color_bgr = cv2.merge([b, g, r])
        
        # Right: Alpha (Gray -> BGR for JPEG compatibility)
        # We merge the single Alpha channel into 3 identical channels
        # so it stacks cleanly with the 3-channel Color image.
        alpha_bgr = cv2.merge([a, a, a])

        # Stack horizontally: [Color | Alpha]
        sbs = np.hstack([color_bgr, alpha_bgr])

        # 4. Construct Output Path
        rel_path = os.path.relpath(file_path, input_root)
        # Force extension to .jpg
        rel_path_jpg = os.path.splitext(rel_path)[0] + ".jpg"
        out_path = os.path.join(output_root, rel_path_jpg)

        # Ensure output dir exists
        os.makedirs(os.path.dirname(out_path), exist_ok=True)

        # 5. Save as JPEG
        # Use high quality (default 90) to minimize compression artifacts in the mask
        success = cv2.imwrite(out_path, sbs, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        
        return success, None

    except Exception as e:
        return False, str(e)

def main():
    print("--- Side-by-Side (SBS) JPEG Converter ---")
    print("Converts WebP/PNG (RGBA) -> JPEG (RGB + Alpha Mask side-by-side)")
    print("Handles missing alpha channels by assuming full opacity.")
    
    # 1. Interactive Input
    default_input = "images"
    input_dir = input(f"Enter source folder path [default: {default_input}]: ").strip()
    if not input_dir:
        input_dir = default_input

    if not os.path.isdir(input_dir):
        print(f"Error: Directory '{input_dir}' not found.")
        return

    default_output = input_dir + "_sbs"
    output_dir = input(f"Enter output folder path [default: {default_output}]: ").strip()
    if not output_dir:
        output_dir = default_output

    quality_str = input("Enter JPEG Quality (1-100) [default: 90]: ").strip()
    quality = int(quality_str) if quality_str.isdigit() else 90

    print(f"\nScanning '{input_dir}' for image files...")
    # Recursive glob for common image formats
    # Note: We scan for webp, png, jpg, etc. to be versatile
    extensions = ("*.webp", "*.png", "*.jpg", "*.jpeg")
    files = []
    for ext in extensions:
        files.extend(glob(os.path.join(input_dir, "**", ext), recursive=True))
    
    # Remove duplicates if any (case sensitivity)
    files = sorted(list(set(files)))
    
    total_files = len(files)
    print(f"Found {total_files} files to process.")
    
    if total_files == 0:
        print("Nothing to do.")
        return

    confirm = input("Start conversion? (y/n): ").strip().lower()
    if confirm != 'y':
        print("Aborted.")
        return

    # 2. Parallel Processing
    start_time = time.time()
    cpu_count = os.cpu_count() or 1
    # Leave one core free for system stability if high core count
    workers = max(1, cpu_count - 1) if cpu_count > 4 else cpu_count
    
    print(f"\nStarting conversion using {workers} CPU cores...")

    errors = []
    
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(process_file, f, input_dir, output_dir, quality): f 
            for f in files
        }

        for future in tqdm(as_completed(futures), total=total_files, unit="img"):
            file_path = futures[future]
            try:
                success, error_msg = future.result()
                if not success:
                    errors.append(f"{file_path}: {error_msg}")
            except Exception as e:
                errors.append(f"{file_path}: Crash - {e}")

    end_time = time.time()
    duration = end_time - start_time
    
    print("\n" + "="*40)
    print(f"Processing Complete!")
    print(f"Time taken: {duration:.2f} seconds")
    if duration > 0:
        print(f"Average speed: {total_files / duration:.1f} fps")
    print(f"Output saved to: {output_dir}")
    
    if errors:
        print(f"\n{len(errors)} Errors encountered:")
        for err in errors[:10]:
            print(f" - {err}")
        if len(errors) > 10:
            print(f" ... and {len(errors) - 10} more.")
    else:
        print("0 Errors.")

if __name__ == "__main__":
    main()