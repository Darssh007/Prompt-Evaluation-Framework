# Prompt Evaluation Framework

An automated framework for evaluating, comparing, and analyzing different prompts used with Large Language Models (LLMs).

## 🚀 Project Overview

The Prompt Evaluation Framework is designed to evaluate the performance of multiple prompt templates systematically. It helps developers compare prompt outputs using evaluation metrics and identify which prompts produce better results.

The framework aims to make prompt testing more structured, consistent, and measurable.

## ✨ Key Features

- **Multiple Prompt Templates:** Create and compare different prompt variations.
- **Automated Evaluation:** Evaluate prompt responses using a structured evaluation workflow.
- **LLM Integration:** Connect with Large Language Models through API integration.
- **Evaluation Metrics:** Assess prompt quality using defined evaluation criteria.
- **Comparative Analysis:** Compare outputs from different prompt templates.
- **Evaluation Reports:** Organize and present evaluation results.
- **Testing:** Includes automated tests to validate application functionality.

## 🛠️ Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| LLM Integration | Groq API |
| Frontend | Streamlit |
| Data Processing | Python |
| Testing | Pytest |
| Development Tools | Git, GitHub |

## 📂 Project Structure

The project is organized into modules for prompt management, evaluation, application functionality, and testing.

```text
Prompt-Evaluation-Framework/
│
├── app.py
├── README.md
├── requirements.txt
├── .gitignore
├── tests/
├── docs/
└── other project modules/
```

*Note: Update this structure to match the actual folders and files in the repository.*

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Darssh007/Prompt-Evaluation-Framework.git
```

### 2. Navigate to the Project Directory

```bash
cd Prompt-Evaluation-Framework
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

For Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Configure Environment Variables

Create a `.env` file in the project root directory and configure your API key:

```env
GROQ_API_KEY=your_groq_api_key
```

**Security:** Never commit your `.env` file or expose API keys on GitHub.

## ▶️ Running the Application

If the application entry point is `app.py`, run:

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal to access the application.

## 🧪 Running Tests

Execute the automated test suite:

```bash
pytest
```

## 🎯 Learning Outcomes

- Understanding Large Language Models and prompt engineering.
- Designing and testing multiple prompt templates.
- Building an automated prompt evaluation workflow.
- Comparing LLM responses using evaluation metrics.
- Integrating LLM APIs with Python applications.
- Developing and testing Python applications.
- Understanding systematic evaluation and reporting.

## 👨‍💻 Author

**Darshan Narode**

B.E. – Information Technology

GitHub: https://github.com/Darssh007

---

⭐ If you find this project useful, consider giving the repository a star.
