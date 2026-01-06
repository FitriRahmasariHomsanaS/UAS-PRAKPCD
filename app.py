import streamlit as st
import numpy as np
from PIL import Image
import cv2
from scipy.ndimage import median_filter
import io

# ==================== KONFIGURASI HALAMAN ====================
st.set_page_config(
    page_title="Digital Image Processing Laboratory",
    page_icon="�",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================== CUSTOM CSS ====================
st.markdown("""
<style>
    /* Main Theme */
    .main {
        background: linear-gradient(135deg, #f5f7fa 0%, #f0f4f8 100%);
    }
    
    /* Header Styling */
    .header-container {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2.5rem;
        border-radius: 15px;
        margin-bottom: 2rem;
        box-shadow: 0 12px 35px rgba(102, 126, 234, 0.2);
    }
    
    .header-title {
        color: white;
        font-size: 2.8rem;
        font-weight: 800;
        margin: 0;
        letter-spacing: -1px;
    }
    
    .header-subtitle {
        color: rgba(255,255,255,0.9);
        font-size: 1.15rem;
        margin-top: 0.8rem;
        font-weight: 500;
    }
    
    .header-badge {
        background: rgba(255,255,255,0.15);
        border: 2px solid rgba(255,255,255,0.3);
        padding: 0.6rem 1.3rem;
        border-radius: 25px;
        color: white;
        font-size: 0.9rem;
        font-weight: 600;
        display: inline-block;
        margin-top: 1.2rem;
        backdrop-filter: blur(10px);
    }
    
    /* Method Cards */
    .method-card {
        background: white;
        border: 2px solid #e8e8f0;
        border-radius: 14px;
        padding: 1.8rem;
        margin-bottom: 1rem;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(0,0,0,0.05);
    }
    
    .method-card:hover {
        transform: translateY(-6px);
        box-shadow: 0 15px 35px rgba(102, 126, 234, 0.15);
        border-color: #667eea;
    }
    
    .method-title {
        font-size: 1.3rem;
        font-weight: 700;
        color: #667eea;
        margin-bottom: 0.6rem;
    }
    
    .method-category {
        font-size: 0.85rem;
        color: #764ba2;
        font-weight: 600;
        margin-bottom: 0.8rem;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    .method-desc {
        font-size: 0.95rem;
        color: #505060;
        line-height: 1.7;
    }
    
    /* Sidebar Styling */
    .css-1d391kg {
        background: linear-gradient(180deg, #f8f9fd 0%, #f0f3f8 100%);
    }
    
    /* Info Box */
    .info-box {
        background: linear-gradient(135deg, #e3f2fd 0%, #f3e5f5 100%);
        border-left: 5px solid #667eea;
        border-radius: 10px;
        padding: 1.2rem;
        margin: 1rem 0;
        box-shadow: 0 4px 12px rgba(102, 126, 234, 0.1);
    }
    
    .success-box {
        background: linear-gradient(135deg, #f0fdf4 0%, #f5f3ff 100%);
        border-left: 5px solid #22c55e;
        border-radius: 10px;
        padding: 1.2rem;
        margin: 1rem 0;
        box-shadow: 0 4px 12px rgba(34, 197, 94, 0.1);
    }
    
    /* Button Customization */
    .stButton button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.8rem 2rem;
        font-weight: 600;
        font-size: 1rem;
        transition: all 0.3s ease;
        box-shadow: 0 6px 20px rgba(102, 126, 234, 0.3);
    }
    
    .stButton button:hover {
        transform: translateY(-3px);
        box-shadow: 0 10px 30px rgba(102, 126, 234, 0.4);
    }
    
    .stButton button:active {
        transform: translateY(-1px);
    }
    
    /* Image Container */
    .image-container {
        border: 2px solid #e8e8f0;
        border-radius: 14px;
        padding: 1.5rem;
        background: white;
        text-align: center;
        box-shadow: 0 4px 15px rgba(0,0,0,0.05);
    }
    
    /* Metric Cards */
    .metric-card {
        background: white;
        border-radius: 12px;
        padding: 1.3rem;
        text-align: center;
        box-shadow: 0 4px 12px rgba(0,0,0,0.05);
        border: 2px solid #e8e8f0;
    }
    
    /* Footer */
    .footer {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 2.5rem;
        border-radius: 15px;
        margin-top: 3rem;
        text-align: center;
        box-shadow: 0 12px 35px rgba(102, 126, 234, 0.2);
    }
    
    .footer h3 {
        margin-top: 0;
        font-size: 1.5rem;
    }
    
    .footer p {
        margin: 0.5rem 0;
        opacity: 0.95;
    }
    
    /* Section Headers */
    .section-header {
        color: #667eea;
        font-size: 1.4rem;
        font-weight: 700;
        margin: 1.5rem 0 1rem 0;
        border-bottom: 3px solid #667eea;
        padding-bottom: 0.8rem;
    }
</style>
""", unsafe_allow_html=True)

# ==================== IMAGE PROCESSING ALGORITHMS ====================

def apply_mean_filter(image, kernel_size=5):
    """
    Mean Filter (Modul 2 - Noise Reduction)
    Menghitung rata-rata nilai piksel dalam kernel untuk menghaluskan citra
    dan mengurangi noise. Efektif untuk Gaussian noise.
    """
    if len(image.shape) == 3:
        result = np.zeros_like(image)
        for i in range(3):
            result[:, :, i] = cv2.blur(image[:, :, i], (kernel_size, kernel_size))
        return result
    else:
        return cv2.blur(image, (kernel_size, kernel_size))

def apply_median_filter(image, kernel_size=5):
    """
    Median Filter (Modul 2 - Noise Reduction)
    Mengambil nilai tengah (median) dari piksel dalam kernel.
    Sangat efektif untuk menghilangkan salt & pepper noise
    tanpa mengaburkan tepi objek.
    """
    if len(image.shape) == 3:
        result = np.zeros_like(image)
        for i in range(3):
            result[:, :, i] = cv2.medianBlur(image[:, :, i], kernel_size)
        return result
    else:
        return cv2.medianBlur(image, kernel_size)

def apply_erosion(image, kernel_size=3):
    """
    Erosion (Modul 5 - Images Analysis)
    Operasi morfologi yang mengecilkan objek dengan mengambil
    nilai minimum piksel dalam kernel.
    Berguna untuk menghilangkan noise kecil dan memisahkan objek yang terhubung tipis.
    """
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    
    if len(image.shape) == 3:
        result = np.zeros_like(image)
        for i in range(3):
            result[:, :, i] = cv2.erode(image[:, :, i], kernel, iterations=1)
        return result
    else:
        return cv2.erode(image, kernel, iterations=1)

def apply_dilation(image, kernel_size=3):
    """
    Dilation (Modul 5 - Images Analysis)
    Operasi morfologi yang memperbesar objek dengan mengambil
    nilai maksimum piksel dalam kernel.
    Berguna untuk mengisi lubang kecil dan menghubungkan objek yang terpisah tipis.
    """
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    
    if len(image.shape) == 3:
        result = np.zeros_like(image)
        for i in range(3):
            result[:, :, i] = cv2.dilate(image[:, :, i], kernel, iterations=1)
        return result
    else:
        return cv2.dilate(image, kernel, iterations=1)

def apply_threshold(image, threshold_value=127):
    """
    Thresholding (Modul 7 - Segmentasi)
    Memisahkan objek dari background berdasarkan nilai ambang.
    Piksel dengan intensitas di atas threshold menjadi putih (255),
    di bawah threshold menjadi hitam (0).
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image
    
    _, binary = cv2.threshold(gray, threshold_value, 255, cv2.THRESH_BINARY)
    result = cv2.cvtColor(binary, cv2.COLOR_GRAY2RGB)
    return result

# ==================== UTILITY FUNCTIONS ====================

def convert_image_to_bytes(image):
    """Konversi numpy array ke bytes untuk download"""
    pil_image = Image.fromarray(image.astype('uint8'))
    buf = io.BytesIO()
    pil_image.save(buf, format="PNG")
    return buf.getvalue()

# ==================== MAIN APPLICATION ====================

def main():
    # Header
    st.markdown("""
    <div class="header-container">
        <h1 class="header-title">Digital Image Processing Laboratory</h1>
        <p class="header-subtitle">Sistem Pengolahan Citra Digital - Universitas Islam Riau</p>
        <span class="header-badge">UAS Pengolahan Citra Digital</span>
    </div>
    """, unsafe_allow_html=True)
    
    # Informasi Metode
    st.markdown('<h2 class="section-header">Metode Pengolahan Citra yang Tersedia</h2>', unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class="method-card">
            <div class="method-title">Noise Reduction</div>
            <div class="method-category">Module 2</div>
            <div class="method-desc">
                <strong>Mean Filter:</strong> Menghitung rata-rata piksel untuk mengurangi Gaussian noise<br><br>
                <strong>Median Filter:</strong> Menghilangkan salt & pepper noise tanpa blur tepi
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="method-card">
            <div class="method-title">Image Analysis</div>
            <div class="method-category">Module 5</div>
            <div class="method-desc">
                <strong>Erosion:</strong> Mengecilkan objek dan menghilangkan noise kecil<br><br>
                <strong>Dilation:</strong> Memperbesar objek dan mengisi lubang kecil
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="method-card">
            <div class="method-title">Segmentation</div>
            <div class="method-category">Module 7</div>
            <div class="method-desc">
                <strong>Thresholding:</strong> Memisahkan objek dari background berdasarkan nilai intensitas piksel
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Sidebar - Controls
    with st.sidebar:
        st.markdown('<h2 class="section-header">Control Panel</h2>', unsafe_allow_html=True)
        
        # Upload Image
        st.markdown("#### Upload Image")
        uploaded_file = st.file_uploader(
            "Pilih gambar (PNG, JPG, JPEG)",
            type=['png', 'jpg', 'jpeg'],
            help="Maksimal ukuran file 10MB"
        )
        
        st.markdown("---")
        
        # Algorithm Selection
        st.markdown("#### Pilih Algoritma")
        algorithm = st.selectbox(
            "Metode Pengolahan",
            [
                "Mean Filter (Noise Reduction)",
                "Median Filter (Noise Reduction)",
                "Erosion (Image Analysis)",
                "Dilation (Image Analysis)",
                "Thresholding (Segmentation)"
            ],
            help="Pilih metode pengolahan citra yang ingin digunakan"
        )
        
        st.markdown("---")
        
        # Parameters
        st.markdown("#### Parameter")
        
        # Extract algorithm name
        algo_name = algorithm.split(" (")[0].lower().replace(" ", "_")
        
        if "mean" in algo_name or "median" in algo_name:
            kernel_size = st.slider(
                "Kernel Size",
                min_value=3,
                max_value=15,
                value=5,
                step=2,
                help="Ukuran kernel untuk filtering (harus ganjil)"
            )
            st.info(f"Kernel yang digunakan: **{kernel_size} × {kernel_size}**")
        elif "threshold" in algo_name:
            threshold_value = st.slider(
                "Threshold Value",
                min_value=0,
                max_value=255,
                value=127,
                help="Nilai ambang untuk segmentasi (0-255)"
            )
            st.info(f"Threshold: **{threshold_value}**")
        else:
            st.info("Algoritma ini menggunakan kernel default 3×3")
        
        st.markdown("---")
        
        # Process Button
        process_btn = st.button("Proses Gambar", use_container_width=True)
        
        st.markdown("---")
        
        # Information
        st.markdown("#### Informasi")
        st.markdown("""
        <div class="info-box">
            <strong>Cara Penggunaan:</strong><br>
            1. Upload gambar<br>
            2. Pilih algoritma<br>
            3. Atur parameter<br>
            4. Klik tombol proses<br>
            5. Download hasil
        </div>
        """, unsafe_allow_html=True)
    
    # Main Content Area
    if uploaded_file is not None:
        # Load image
        image = Image.open(uploaded_file)
        image_array = np.array(image)
        
        # Convert to RGB if needed
        if len(image_array.shape) == 2:
            image_array = cv2.cvtColor(image_array, cv2.COLOR_GRAY2RGB)
        elif image_array.shape[2] == 4:
            image_array = cv2.cvtColor(image_array, cv2.COLOR_RGBA2RGB)
        
        # Display original and processed images side by side
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown('<h3 style="color: #667eea;">Gambar Asli</h3>', unsafe_allow_html=True)
            st.image(image_array, use_container_width=True, caption="Source Image")
            st.markdown(f"**Dimensi:** {image_array.shape[1]} × {image_array.shape[0]} piksel")
        
        with col2:
            st.markdown('<h3 style="color: #667eea;">Hasil Pemrosesan</h3>', unsafe_allow_html=True)
            
            if process_btn:
                with st.spinner("Sedang memproses gambar..."):
                    # Process image based on selected algorithm
                    if "mean" in algo_name:
                        result = apply_mean_filter(image_array, kernel_size)
                        algo_display = f"Mean Filter (Kernel: {kernel_size}×{kernel_size})"
                    elif "median" in algo_name:
                        result = apply_median_filter(image_array, kernel_size)
                        algo_display = f"Median Filter (Kernel: {kernel_size}×{kernel_size})"
                    elif "erosion" in algo_name:
                        result = apply_erosion(image_array, kernel_size=3)
                        algo_display = "Erosion (Kernel: 3×3)"
                    elif "dilation" in algo_name:
                        result = apply_dilation(image_array, kernel_size=3)
                        algo_display = "Dilation (Kernel: 3×3)"
                    elif "threshold" in algo_name:
                        result = apply_threshold(image_array, threshold_value)
                        algo_display = f"Thresholding (Threshold: {threshold_value})"
                    
                    # Store result in session state
                    st.session_state['result'] = result
                    st.session_state['algo_display'] = algo_display
                
                st.success("Pemrosesan selesai!")
            
            # Display result if available
            if 'result' in st.session_state:
                st.image(st.session_state['result'], use_container_width=True, caption="Processed Image")
                st.markdown(f"**Algoritma:** {st.session_state['algo_display']}")
                
                # Download button
                result_bytes = convert_image_to_bytes(st.session_state['result'])
                st.download_button(
                    label="Download Hasil",
                    data=result_bytes,
                    file_name=f"processed_{algo_name}_{uploaded_file.name}",
                    mime="image/png",
                    use_container_width=True
                )
            else:
                st.info("Klik tombol 'Proses Gambar' untuk memulai")
        
        # Statistics
        if 'result' in st.session_state:
            st.markdown("---")
            st.markdown('<h2 class="section-header">Statistik Pemrosesan</h2>', unsafe_allow_html=True)
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Lebar", f"{image_array.shape[1]} px")
            with col2:
                st.metric("Tinggi", f"{image_array.shape[0]} px")
            with col3:
                st.metric("Channel", f"{image_array.shape[2] if len(image_array.shape) > 2 else 1}")
            with col4:
                st.metric("Ukuran", f"{len(result_bytes) / 1024:.1f} KB")
    
    else:
        # Placeholder when no image uploaded
        st.info("Silakan upload gambar melalui sidebar untuk memulai pengolahan citra")
        
        # Display sample information
        st.markdown('<h2 class="section-header">Tentang Aplikasi</h2>', unsafe_allow_html=True)
        
        st.markdown("""
        <div class="success-box">
            Aplikasi ini merupakan implementasi dari praktikum Pengolahan Citra Digital 
            yang mencakup 3 modul utama:
            <ul>
                <li><strong>Module 2:</strong> Teknik reduksi noise menggunakan Mean dan Median Filter</li>
                <li><strong>Module 5:</strong> Analisis morfologi citra dengan Erosion dan Dilation</li>
                <li><strong>Module 7:</strong> Segmentasi citra menggunakan Binary Thresholding</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div class="footer">
        <h3>Digital Image Processing Laboratory</h3>
        <p>Program Studi Teknik Informatika<br>
        Universitas Islam Riau<br>
        © 2026 - Laboratorium Pengolahan Citra</p>
    </div>
    """, unsafe_allow_html=True)

# ==================== RUN APPLICATION ====================

if __name__ == "__main__":
    # Initialize session state
    if 'result' not in st.session_state:
        st.session_state['result'] = None
    
    # Run main app
    main()
    
    # Console output
    print("=" * 60)
    print("Digital Image Processing Laboratory - Streamlit App")
    print("=" * 60)
    print("Metode yang tersedia:")
    print("1. Mean Filter (Modul 2 - Noise Reduction)")
    print("2. Median Filter (Modul 2 - Noise Reduction)")
    print("3. Erosion (Modul 5 - Images Analysis)")
    print("4. Dilation (Modul 5 - Images Analysis)")
    print("5. Thresholding (Modul 7 - Segmentasi)")
    print("=" * 60)