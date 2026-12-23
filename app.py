import streamlit as st
import numpy as np
import joblib
from PIL import Image, ImageOps
from streamlit_drawable_canvas import st_canvas

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Draw2Digit | Digit Recognition",
    page_icon="✍️",
    layout="wide"
)

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>

/* Main application */
.block-container {
    max-width: 1200px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* Headings */
h1, h2, h3 {
    letter-spacing: -0.5px;
}

/* Cards */
div[data-testid="stMetric"],
div[data-testid="stVerticalBlockBorderWrapper"] {
    border: 1px solid var(--border-color);
    border-radius: 16px;
    padding: 16px;
    background: var(--secondary-background-color);
}

/* Buttons */
.stButton > button {
    border-radius: 10px;
    border: 1px solid var(--primary-color);
    font-weight: 600;
    transition: all 0.2s ease;
}

.stButton > button:hover {
    border-color: var(--primary-color);
    transform: translateY(-2px);
}

/* Sidebar */
section[data-testid="stSidebar"] {
    border-right: 1px solid var(--border-color);
}

/* Inputs */
.stTextInput input,
.stSelectbox div[data-baseweb="select"],
.stFileUploader section {
    border-radius: 10px;
}

/* Tabs */
button[data-baseweb="tab"] {
    font-weight: 600;
}

/* Images */
img {
    border-radius: 12px;
}

/* Alerts */
div[data-testid="stAlert"] {
    border-radius: 12px;
}

/* Footer spacing */
footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)



# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model():
    return joblib.load("mnist_digit_classifier.pkl")


model = load_model()


# ---------------- PREPROCESSING ----------------
def preprocess_image(image):

    # Convert to grayscale
    image = image.convert("L")
    image_array = np.array(image)

    # Detect background using border pixels
    border = np.concatenate([
        image_array[0, :],
        image_array[-1, :],
        image_array[:, 0],
        image_array[:, -1]
    ])

    if np.median(border) > 127:
        image = ImageOps.invert(image)

    image_array = np.array(image)

    # Identify digit pixels
    binary = image_array > 30

    if not binary.any():
        blank = Image.new("L", (28, 28), 0)
        return np.zeros((1, 784), dtype=np.float32), blank

    # Crop digit
    rows, cols = np.where(binary)

    cropped = image.crop((
        cols.min(),
        rows.min(),
        cols.max() + 1,
        rows.max() + 1
    ))

    # Resize while maintaining aspect ratio
    cropped.thumbnail((20, 20), Image.Resampling.LANCZOS)

    # Place digit on 28x28 black canvas
    canvas = Image.new("L", (28, 28), 0)

    x = (28 - cropped.width) // 2
    y = (28 - cropped.height) // 2

    canvas.paste(cropped, (x, y))

    # Calculate center of mass
    arr = np.array(canvas, dtype=np.float32)

    total = arr.sum()

    if total > 0:
        cy, cx = np.indices(arr.shape)

        center_x = (cx * arr).sum() / total
        center_y = (cy * arr).sum() / total

        # Shift digit towards the center
        shift_x = 13.5 - center_x
        shift_y = 13.5 - center_y

        canvas = canvas.transform(
            (28, 28),
            Image.Transform.AFFINE,
            (1, 0, -shift_x, 0, 1, -shift_y),
            resample=Image.Resampling.BICUBIC,
            fillcolor=0
        )

    # Normalize and flatten
    processed = np.array(canvas, dtype=np.float32) / 255.0

    return processed.reshape(1, 784), canvas


# ---------------- SIDEBAR ----------------
st.sidebar.markdown("# ✍️ Draw2Digit")
st.sidebar.caption("AI Handwritten Digit Recognition")

st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    [
        "Digit Recognition",
        "Model Information",
        "About Project"
    ]
)

st.sidebar.divider()

st.sidebar.markdown("### Project Overview")
st.sidebar.markdown("""
- Digit Classes: 0–9
- Image Size: 28 × 28
- Model: SGDClassifier
- Dataset: MNIST
""")

st.sidebar.caption("Built with Python & Streamlit")


# ---------------- PAGE 1 ----------------
if page == "Digit Recognition":

    st.title("Draw2Digit")
    st.markdown(
        "### Turn your handwriting into digital predictions."
    )

    st.divider()

    st.markdown("## Recognize Your Digit")
    st.write(
        "Draw a handwritten digit or upload an existing image."
    )

    tab1, tab2 = st.tabs([
        "✏️ Draw a Digit",
        "📁 Upload an Image"
    ])

    # DRAWING SECTION    

    with tab1:

        st.subheader("Drawing Board")
        st.caption("Draw one digit between 0 and 9.")

        if "canvas_version" not in st.session_state:
            st.session_state.canvas_version = 0

        canvas_result = st_canvas(
            fill_color="rgba(0, 0, 0, 0)",
            stroke_width=22,
            stroke_color="#FFFFFF",
            background_color="#000000",
            height=280,
            width=280,
            drawing_mode="freedraw",
            display_toolbar=False,
            key=f"digit_canvas_{st.session_state.canvas_version}"
        )

        col1, col2 = st.columns([1, 2])

        with col1:
            if st.button("🗑️ Clear Drawing", use_container_width=True):
                st.session_state.canvas_version += 1
                st.rerun()

        with col2:
            predict_clicked = st.button(
                "✏️ Predict Digit",
                key="draw_predict",
                type="primary",
                use_container_width=True
            )

        if predict_clicked:

            if canvas_result.image_data is not None:

                image = Image.fromarray(
                    canvas_result.image_data.astype("uint8")
                ).convert("RGBA")

                image = Image.alpha_composite(
                    Image.new("RGBA", image.size, (0, 0, 0, 255)),
                    image
                ).convert("L")

                processed, display_image = preprocess_image(image)

                if np.max(processed) == 0:
                    st.warning("Please draw a digit first.")
                else:
                    prediction = model.predict(processed)[0]

                    st.success(f"Predicted Digit: {prediction}")

                    st.image(
                        display_image,
                        caption="Processed MNIST Image",
                        width=150
                    )

            else:
                st.warning("Please draw a digit first.")

    # UPLOAD SECTION
    with tab2:

        st.subheader("Upload Handwritten Digit")

        uploaded_file = st.file_uploader(
            "Choose an image",
            type=["png", "jpg", "jpeg"]
        )

        if uploaded_file is not None:

            image = Image.open(uploaded_file).convert("RGB")

            st.image(
                image,
                caption="Uploaded Image",
                width=280
            )

            if st.button("Predict Uploaded Digit"):

                processed, display_image = preprocess_image(image)

                prediction = model.predict(processed)[0]

                st.success(f"Predicted Digit: {prediction}")

                st.image(
                    display_image,
                    caption="Processed MNIST Image",
                    width=150
                )


# ---------------- PAGE 2 ----------------
elif page == "Model Information":

    st.title("Model Information")
    st.markdown(
        "### Understanding the technology behind Draw2Digit."
    )

    st.divider()

    st.subheader("Model Overview")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Dataset", "MNIST", border=True)

    with col2:
        st.metric("Classes", "10", border=True)

    with col3:
        st.metric("Image Size", "28 × 28", border=True)

    st.markdown("### Machine Learning Algorithm")

    st.write("SGDClassifier with log_loss")

    st.markdown("### Model Training")

    st.write("""
    The model was trained using 60,000 MNIST handwritten
    digit images and evaluated using 10,000 test images.
    """)

    st.markdown("### Preprocessing")

    st.write("""
    1. Grayscale conversion
    2. Background inversion when required
    3. Digit cropping and resizing
    4. Pixel normalization
    5. Flattening into 784 features
    """)

    st.markdown("### Evaluation")

    st.write("""
    Model performance was evaluated using accuracy,
    precision, recall, F1-score and a confusion matrix.
    """)


# ---------------- PAGE 3 ----------------
elif page == "About Project":

    st.title("About Draw2Digit")

    st.markdown(
        "### Making handwritten digit recognition simple."
    )

    st.divider()

    st.subheader("Project Overview")

    st.write("""
    Draw2Digit is a Machine Learning application designed
    to recognize handwritten numerical digits.

    Users can either draw a digit directly on the drawing
    board or upload an image to receive a prediction.
    """)

    st.subheader("Project Objectives")

    st.markdown("""
    - Understand image preprocessing.
    - Apply traditional Machine Learning.
    - Recognize handwritten digits.
    - Build an interactive prediction application.
    """)

    st.subheader("Technology Stack")

    st.markdown("""
    - Python
    - NumPy
    - Pandas
    - Scikit-learn
    - TensorFlow / Keras (MNIST dataset)
    - Pillow
    - Streamlit
    """)

    st.subheader("Dataset")

    st.write("""
    MNIST contains 70,000 grayscale handwritten digit
    images representing numbers from 0 to 9.
    """)

    st.divider()

    st.caption("Draw2Digit | Handwritten Digit Classification Project")