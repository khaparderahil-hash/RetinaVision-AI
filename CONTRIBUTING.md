# 🤝 Contributing to RetinaVision AI

Thank you for your interest in contributing to **RetinaVision AI**! This document provides guidelines for contributing to this project.

## 📋 How to Contribute

### Reporting Bugs

1. Check if the bug has already been reported in [Issues](../../issues).
2. If not, open a new issue with:
   - A clear, descriptive title
   - Steps to reproduce the problem
   - Expected vs. actual behavior
   - Your environment (OS, Python version, etc.)

### Suggesting Features

Open an issue with the `enhancement` label and describe:
- The feature you'd like to see
- Why it would be useful
- How it might be implemented

### Pull Requests

1. **Fork** the repository
2. Create a **feature branch** from `main`:
   ```bash
   git checkout -b feature/your-feature-name
   ```
3. Make your changes following the code style below
4. **Test** your changes locally (run both backend and frontend)
5. Submit a **Pull Request** with a clear description of your changes

## 🧑‍💻 Code Style

- **Python**: Follow [PEP 8](https://peps.python.org/pep-0008/) conventions
- **Docstrings**: Use Google-style docstrings for all functions and classes
- **Type Hints**: Add type annotations to function signatures
- **Naming**: Use `snake_case` for functions/variables, `PascalCase` for classes

## 🏗️ Development Setup

```bash
# Clone the repo
git clone https://github.com/YOUR_USERNAME/RetinaVision-AI.git
cd RetinaVision-AI

# Create virtual environment
python -m venv venv
venv\Scripts\activate      # Windows
source venv/bin/activate   # macOS/Linux

# Install dependencies
pip install -r requirements.txt

# Start backend (Terminal 1)
cd backend && python main.py

# Start frontend (Terminal 2)
cd frontend && streamlit run app.py --server.port 8501
```

## 📁 Project Structure

| Directory     | Purpose                                |
|---------------|----------------------------------------|
| `backend/`    | FastAPI server, ONNX inference, Grad-CAM |
| `frontend/`   | Streamlit dashboard, CSS, components     |
| `colab/`      | Training scripts for Kaggle/Colab        |
| `models/`     | ONNX model and classifier weights       |

## ⚠️ Important Notes

- **Do NOT** commit large binary files (`.onnx`, `.npy`, dataset images). These are excluded via `.gitignore`.
- If adding a new dependency, update `requirements.txt`.
- All medical disclaimer text must remain intact in the UI.

## 📄 License

By contributing, you agree that your contributions will be licensed under the [MIT License](LICENSE).
