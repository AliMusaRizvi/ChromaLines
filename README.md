# ChromaLines :art:
**"Your lines. Our colour."**

ChromaLines is an intelligent manga and anime line-art colourisation platform built with Streamlit. Designed for artists, accessibility advocates, and digital creators, it uses a pre-trained Pix2Pix model (trained with hint dropout on the Anime Sketch Colorization Pair dataset) to convert black-and-white line art into vibrant, stylistically accurate illustrations.

## ✨ Features
* **Studio Workspace:** Choose between "Auto" (AI decides colours) and "Guided" (upload a colour reference or pick a custom 6-colour palette) modes.
* **Accessibility Mode:** A specialised interface designed for artists with colour vision deficiency (Deuteranopia, Protanopia, Tritanopia). Simulates vision types and remaps model outputs to safe colour spaces.
* **Session Gallery:** Automatically saves your generations during a session, filterable by mode, with one-click export to a ZIP file.
* **Interactive UI:** Built-in before/after sliders, custom colour pill badges, and an elegant editorial design.

## 🛠 Requirements
* Python 3.11+
* Git LFS (Large File Storage) for handling the model weights (`.pth` file).

## 🚀 Installation & Setup

1. **Clone the repository:**
   Ensure you have Git LFS installed before cloning to properly download the model weights.
   ```bash
   git lfs install
   git clone https://github.com/<YOUR-USERNAME>/<YOUR-REPO-NAME>.git
   cd <YOUR-REPO-NAME>
   ```

2. **Verify model weights:**
   Ensure the model file `ep26.pth` (downloaded via LFS) is present in the root directory alongside `app.py`.

3. **Install dependencies:**
   Install the required Python packages using pip:
   ```bash
   pip install -r requirements.txt
   ```
   *(Note: This project relies on `torch`, `streamlit`, `Pillow`, and `numpy`. CPU inference is supported and used by default.)*

## 🎨 Running the Application

Start the Streamlit server:
```bash
streamlit run app.py
```
The application will automatically open in your default web browser at `http://localhost:8501`.

## 📂 Project Structure
* `app.py` — The main Streamlit application containing the UI layout, PyTorch model definitions, and image processing logic.
* `ep26.pth` — The trained Pix2Pix generator weights (managed via Git LFS).
* `requirements.txt` — Python package dependencies.
* `README.md` — Project documentation.

## 📝 Usage Tips
* **Line Art:** Works best with clean, high-contrast line art with white or transparent backgrounds.
* **Color Hints:** If the AI's default colors aren't what you envisioned, switch to **Guided Mode** and use the exact ChromaLines palette or upload a reference image.
* **Preprocess:** Use the "Preprocess" button in the Studio to automatically convert fuzzy pencil sketches to high-contrast lines before colorising.