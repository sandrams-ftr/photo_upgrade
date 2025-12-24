"""
Image Gray and Red Color Filter
Accepts a photo and converts it to gray and red color coding.
Includes image enhancement and 4K upscaling options.
"""

import sys
from PIL import Image, ImageEnhance, ImageFilter  # pyright: ignore[reportMissingImports]
import numpy as np  # pyright: ignore[reportMissingImports]


def enhance_image_quality(img):
    """
    Enhance image quality with sharpening, contrast, and color adjustments.
    
    Args:
        img (PIL.Image): Input image
    
    Returns:
        PIL.Image: Enhanced image
    """
    # Increase sharpness
    enhancer = ImageEnhance.Sharpness(img)
    img = enhancer.enhance(1.5)  # 1.5x sharpness
    
    # Increase contrast
    enhancer = ImageEnhance.Contrast(img)
    img = enhancer.enhance(1.2)  # 1.2x contrast
    
    # Slight color enhancement
    enhancer = ImageEnhance.Color(img)
    img = enhancer.enhance(1.1)  # 1.1x color saturation
    
    # Apply unsharp mask for detail enhancement
    img = img.filter(ImageFilter.UnsharpMask(radius=2, percent=150, threshold=3))
    
    return img


def upscale_to_4k(img):
    """
    Upscale image to 4K resolution (3840x2160) while maintaining aspect ratio.
    
    Args:
        img (PIL.Image): Input image
    
    Returns:
        PIL.Image: Upscaled image
    """
    target_width = 3840
    target_height = 2160
    
    # Get current dimensions
    current_width, current_height = img.size
    
    # Calculate aspect ratios
    current_ratio = current_width / current_height
    target_ratio = target_width / target_height
    
    # Determine new dimensions to fit within 4K while maintaining aspect ratio
    if current_ratio > target_ratio:
        # Image is wider than 4K ratio
        new_width = target_width
        new_height = int(target_width / current_ratio)
    else:
        # Image is taller than 4K ratio
        new_height = target_height
        new_width = int(target_height * current_ratio)
    
    # Use LANCZOS for high-quality upscaling
    upscaled = img.resize((new_width, new_height), Image.Resampling.LANCZOS)
    
    return upscaled


def apply_gray_red_filter(image_path, output_path=None, red_threshold=128, 
                          enhance=False, upscale_4k=False, filter_mode='gray_red'):
    """
    Apply a color filter to an image.
    
    Args:
        image_path (str): Path to the input image
        output_path (str): Path to save the output image (optional)
        red_threshold (int): Brightness threshold for red coloring (0-255)
        enhance (bool): Apply image quality enhancement
        upscale_4k (bool): Upscale to 4K resolution
        filter_mode (str): Filter mode - 'gray_red', 'red_only', 'gray_only', or 'original'
    
    Returns:
        PIL.Image: The processed image
    """
    try:
        # Load the image
        img = Image.open(image_path)
        print(f"Loaded image: {image_path}")
        print(f"Original size: {img.size}")
        
        # Apply 4K upscaling if requested (before other processing)
        if upscale_4k:
            print("Upscaling to 4K resolution...")
            img = upscale_to_4k(img)
            print(f"Upscaled size: {img.size}")
        
        # Apply quality enhancement if requested
        if enhance:
            print("Enhancing image quality...")
            img = enhance_image_quality(img)
        
        # If original mode, just return the enhanced/upscaled image
        if filter_mode == 'original':
            print("Mode: Original (no filter applied)")
            if output_path:
                img.save(output_path, quality=95)
                print(f"Saved processed image to: {output_path}")
            return img
        
        # Convert to RGB if not already
        if img.mode != 'RGB':
            img = img.convert('RGB')
        
        # Convert to numpy array for processing
        img_array = np.array(img)
        
        # Create grayscale version
        # Using standard luminosity method: 0.299*R + 0.587*G + 0.114*B
        gray = np.dot(img_array[...,:3], [0.299, 0.587, 0.114])
        
        # Create output array
        output = np.zeros_like(img_array)
        
        if filter_mode == 'gray_only':
            # Pure grayscale mode
            print("Mode: Gray Only")
            output[:, :, 0] = gray  # Red channel
            output[:, :, 1] = gray  # Green channel
            output[:, :, 2] = gray  # Blue channel
            
        elif filter_mode == 'red_only':
            # Red tint only mode
            print("Mode: Red Only")
            output[:, :, 0] = gray  # Keep red channel
            output[:, :, 1] = gray * 0.3  # Reduce green
            output[:, :, 2] = gray * 0.3  # Reduce blue
            
        else:  # gray_red mode (default)
            # Gray and red combined mode
            print("Mode: Gray & Red")
            mask = gray > red_threshold
            
            # Set all channels to grayscale value first
            output[:, :, 0] = gray  # Red channel
            output[:, :, 1] = gray  # Green channel
            output[:, :, 2] = gray  # Blue channel
            
            # Apply red tint to pixels above threshold
            output[mask, 1] = gray[mask] * 0.3  # Reduce green
            output[mask, 2] = gray[mask] * 0.3  # Reduce blue
        
        # Convert back to uint8
        output = output.astype(np.uint8)
        
        # Create PIL image from array
        result_img = Image.fromarray(output)
        
        # Save if output path provided
        if output_path:
            result_img.save(output_path, quality=95)
            print(f"Saved processed image to: {output_path}")
        
        return result_img
        
    except FileNotFoundError:
        print(f"Error: File '{image_path}' not found.")
        sys.exit(1)
    except Exception as e:
        print(f"Error processing image: {str(e)}")
        sys.exit(1)


def main():
    """Main function to handle command-line usage."""
    if len(sys.argv) < 2:
        print("Usage: python gray_red_filter.py <input_image> [output_image] [red_threshold] [--enhance] [--4k] [--mode MODE]")
        print("\nExample:")
        print("  python gray_red_filter.py photo.jpg")
        print("  python gray_red_filter.py photo.jpg output.jpg")
        print("  python gray_red_filter.py photo.jpg output.jpg 150")
        print("  python gray_red_filter.py photo.jpg output.jpg 150 --enhance")
        print("  python gray_red_filter.py photo.jpg output.jpg 150 --enhance --4k")
        print("  python gray_red_filter.py photo.jpg output.jpg 150 --mode red_only")
        print("\nParameters:")
        print("  input_image    - Path to the input photo")
        print("  output_image   - Path to save the result (optional, default: input_gray_red.jpg)")
        print("  red_threshold  - Brightness threshold for red coloring, 0-255 (optional, default: 128)")
        print("  --enhance      - Apply image quality enhancement")
        print("  --4k           - Upscale to 4K resolution (3840x2160)")
        print("  --mode MODE    - Filter mode: gray_red (default), red_only, gray_only, or original")
        sys.exit(1)
    
    input_path = sys.argv[1]
    
    # Determine output path
    if len(sys.argv) >= 3 and not sys.argv[2].startswith('--'):
        output_path = sys.argv[2]
        next_arg_index = 3
    else:
        # Create default output filename
        input_parts = input_path.rsplit('.', 1)
        if len(input_parts) == 2:
            output_path = f"{input_parts[0]}_processed.{input_parts[1]}"
        else:
            output_path = f"{input_path}_processed.jpg"
        next_arg_index = 2
    
    # Get red threshold if provided
    red_threshold = 128  # Default
    if len(sys.argv) > next_arg_index and not sys.argv[next_arg_index].startswith('--'):
        try:
            red_threshold = int(sys.argv[next_arg_index])
            if not 0 <= red_threshold <= 255:
                print("Warning: red_threshold should be between 0 and 255. Using default (128).")
                red_threshold = 128
            next_arg_index += 1
        except ValueError:
            print("Warning: Invalid red_threshold value. Using default (128).")
    
    # Check for flags
    enhance = '--enhance' in sys.argv
    upscale_4k = '--4k' in sys.argv
    
    # Get filter mode
    filter_mode = 'gray_red'  # Default
    if '--mode' in sys.argv:
        mode_index = sys.argv.index('--mode')
        if mode_index + 1 < len(sys.argv):
            filter_mode = sys.argv[mode_index + 1]
            if filter_mode not in ['gray_red', 'red_only', 'gray_only', 'original']:
                print(f"Warning: Invalid mode '{filter_mode}'. Using default 'gray_red'.")
                filter_mode = 'gray_red'
    
    # Process the image
    print(f"\nProcessing image...")
    print(f"Filter mode: {filter_mode}")
    if filter_mode == 'gray_red':
        print(f"Red threshold: {red_threshold}")
    if enhance:
        print("Enhancement: ON")
    if upscale_4k:
        print("4K Upscaling: ON")
    
    result = apply_gray_red_filter(input_path, output_path, red_threshold, enhance, upscale_4k, filter_mode)
    
    print("\n✅ Processing complete!")
    print(f"Mode: {filter_mode}")
    if filter_mode == 'gray_red':
        print(f"Red threshold used: {red_threshold}")
        print("(Lower values = more red, higher values = more gray)")
    if enhance:
        print("Image quality enhanced")
    if upscale_4k:
        print("Image upscaled to 4K resolution")


if __name__ == "__main__":
    main()

