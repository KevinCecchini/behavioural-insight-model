🚀 Features
🟦 Facial Analysis (Real-Time)
468-point FaceMesh tracking
Blink-rate detection
Yawn detection
Brow contraction / relaxation
Lip movement intensity
Facial micro-expression classifier (surprise, fear, anger, happiness, sadness, disgust, neutral)
Temporal KPI tracking and CSV export

🟧 Textual Analysis (NLP)
Sentiment score (positive, negative)
Emotion classification
Toxicity detection
Uncertainty score
Linguistic confidence
Full behavioural summary (JSON report)


🟩 Multimodal Fusion
Combines CV + NLP into a single behavioural vector
Generates a merged behavioural_insight_report.json
Computes overall confidence, stress, emotional stability, and coherence


📂 Project Structure
behavioural-insight-model/
│-- src/
│   ├── face_analysis/
│   ├── nlp_analysis/
│   ├── behavioural_insight_report.py
│   ├── multimodal_fusion.py
│-- facial_kpis_output.csv
│-- landmarks_output.csv
│-- behavioural_report.json
│-- requirements.txt


🛠 Tech Stack
Python
OpenCV
MediaPipe
PyTorch / Transformers
Sentence-Transformers
NLP pipelines (HuggingFace)
Pandas / NumPy / Matplotlib


🎯 Use Cases
Behavioural analysis
AI-assisted interviews
Stress & confidence tracking
User research & UX testing
Affective computing
Human-AI interaction studies


👤 Author
Kevin Cecchini
AI Developer & Behavioural Computing Enthusiast
GitHub: https://github.com/KevinCecchini
