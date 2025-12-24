"""
Flask Web App for Gray and Red Color Filter
Provides a browser-based UI for the gray_red_filter.py functionality
Includes image enhancement and 4K upscaling options
"""

from flask import Flask, render_template, request, send_file, jsonify
from werkzeug.utils import secure_filename
import os
from PIL import Image, ImageEnhance, ImageFilter
import numpy as np
import io
import base64

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['OUTPUT_FOLDER'] = 'outputs'

# Create folders if they don't exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['OUTPUT_FOLDER'], exist_ok=True)

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'webp'}


def allowed_file(filename):
    """Check if file extension is allowed."""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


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


def apply_gray_red_filter(image_path, red_threshold=128, enhance=False, upscale_4k=False, filter_mode='gray_red'):
    """
    Apply color filter to an image.
    
    Args:
        image_path (str): Path to the input image
        red_threshold (int): Brightness threshold for red coloring (0-255)
        enhance (bool): Apply image quality enhancement
        upscale_4k (bool): Upscale to 4K resolution
        filter_mode (str): Filter mode - 'gray_red', 'red_only', 'gray_only', or 'original'
    
    Returns:
        PIL.Image: The processed image
    """
    # Load the image
    img = Image.open(image_path)
    
    # Apply 4K upscaling if requested (before other processing)
    if upscale_4k:
        img = upscale_to_4k(img)
    
    # Apply quality enhancement if requested
    if enhance:
        img = enhance_image_quality(img)
    
    # If original mode, just return the enhanced/upscaled image
    if filter_mode == 'original':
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
        output[:, :, 0] = gray  # Red channel
        output[:, :, 1] = gray  # Green channel
        output[:, :, 2] = gray  # Blue channel
        
    elif filter_mode == 'red_only':
        # Red tint only mode
        output[:, :, 0] = gray  # Keep red channel
        output[:, :, 1] = gray * 0.3  # Reduce green
        output[:, :, 2] = gray * 0.3  # Reduce blue
        
    else:  # gray_red mode (default)
        # Gray and red combined mode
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
    
    return result_img


def image_to_base64(img):
    """Convert PIL Image to base64 string for display in browser."""
    buffered = io.BytesIO()
    img.save(buffered, format="PNG")
    img_str = base64.b64encode(buffered.getvalue()).decode()
    return f"data:image/png;base64,{img_str}"


@app.route('/')
def index():
    """Render the main page."""
    return render_template('index.html')


@app.route('/process', methods=['POST'])
def process_image():
    """Process uploaded image with the gray-red filter."""
    try:
        # Check if file was uploaded
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400
        
        file = request.files['file']
        
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if not allowed_file(file.filename):
            return jsonify({'error': 'Invalid file type. Please upload an image file.'}), 400
        
        # Get parameters from form
        red_threshold = int(request.form.get('threshold', 128))
        enhance = request.form.get('enhance', 'false').lower() == 'true'
        upscale_4k = request.form.get('upscale4k', 'false').lower() == 'true'
        filter_mode = request.form.get('filterMode', 'gray_red')
        
        # Validate filter mode
        if filter_mode not in ['gray_red', 'red_only', 'gray_only', 'original']:
            filter_mode = 'gray_red'
        
        # Save uploaded file
        filename = secure_filename(file.filename)
        input_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(input_path)
        
        # Process the image
        result_img = apply_gray_red_filter(input_path, red_threshold, enhance, upscale_4k, filter_mode)
        
        # Save processed image
        output_filename = f"processed_{filename}"
        output_path = os.path.join(app.config['OUTPUT_FOLDER'], output_filename)
        result_img.save(output_path, quality=95)  # High quality save
        
        # Convert to base64 for preview
        result_base64 = image_to_base64(result_img)
        
        # Get original image dimensions
        original_img = Image.open(input_path)
        
        return jsonify({
            'success': True,
            'original_size': f"{original_img.size[0]} x {original_img.size[1]}",
            'processed_size': f"{result_img.size[0]} x {result_img.size[1]}",
            'processed_image': result_base64,
            'download_filename': output_filename,
            'enhanced': enhance,
            'upscaled_4k': upscale_4k,
            'filter_mode': filter_mode
        })
    
    except Exception as e:
        return jsonify({'error': f'Error processing image: {str(e)}'}), 500


@app.route('/download/<filename>')
def download_file(filename):
    """Download processed image."""
    try:
        file_path = os.path.join(app.config['OUTPUT_FOLDER'], secure_filename(filename))
        return send_file(file_path, as_attachment=True, download_name=filename)
    except Exception as e:
        return jsonify({'error': f'Error downloading file: {str(e)}'}), 404


if __name__ == '__main__':
    import os
    
    print("\n" + "="*60)
    print("Gray and Red Filter - Web Interface")
    print("="*60)
    print("\nStarting server...")
    
    # Get port from environment variable (for cloud deployment) or use 5000
    port = int(os.environ.get('PORT', 5000))
    host = os.environ.get('HOST', '0.0.0.0')
    
    # Check if running in production
    is_production = os.environ.get('DYNO') or os.environ.get('RAILWAY_ENVIRONMENT') or os.environ.get('RENDER')
    
    if is_production:
        print(f"Running in PRODUCTION mode on port {port}")
    else:
        print(f"Open your browser and go to: http://localhost:{port}")
        print("\nTips:")
        print("   - Upload any image (JPG, PNG, etc.)")
        print("   - Adjust the red threshold slider (0-255)")
        print("   - Lower values = more red, higher values = more gray")
        print("\nPress Ctrl+C to stop the server\n")
    
    print("="*60 + "\n")
    
    # Run with debug mode only in development
    app.run(debug=not is_production, host=host, port=port)

