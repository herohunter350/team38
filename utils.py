import re
import PyPDF2
import docx
import nltk
from nltk.corpus import stopwords

# --- NLTK Setup ---
# Download NLTK stopwords (only first time needed)
try:
    nltk.data.find('corpora/stopwords')
except nltk.downloader.DownloadError:
    nltk.download('stopwords', quiet=True)

stop_words = set(stopwords.words('english'))


def extract_text_from_pdf(file_path):
    """
    Extract text from a PDF file by reading page content.
    Returns: string
    """
    text = ""
    try:
        with open(file_path, 'rb') as f:
            reader = PyPDF2.PdfReader(f)
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + " " # Add a space between pages
    except Exception as e:
        print(f"Error reading PDF file {file_path}: {e}")
        return ""
    return text.strip()

def extract_text_from_docx(file_path):
    """
    Extract text from a DOCX file by joining paragraph texts.
    Returns: string
    """
    try:
        doc = docx.Document(file_path)
        # Join all paragraph texts with a space
        text = " ".join([para.text for para in doc.paragraphs])
        return text.strip()
    except Exception as e:
        print(f"Error reading DOCX file {file_path}: {e}")
        return ""

def clean_text(text):
    """
    Clean and preprocess the extracted text:
    1. Remove numbers.
    2. Remove punctuation/special characters.
    3. Convert to lowercase.
    4. Remove English stop words.
    Returns: string
    """
    # 1. Remove numbers
    text = re.sub(r'\d+', '', text)             
    # 2. Remove non-word characters (punctuation, etc.)
    text = re.sub(r'[^\w\s]', '', text)         
    # 3. Lowercase
    text = text.lower()                         
    # 4. Remove stop words
    cleaned_words = [word for word in text.split() if word not in stop_words and len(word) > 1]
    return " ".join(cleaned_words)

# --- Curated Skills Dictionary for 25 Dream Job Categories ---
DREAM_JOB_SKILLS = {
    'Advocate': ['Legal Research', 'Litigation', 'Contract Drafting', 'Negotiation', 'Court Rules', 'Case Management', 'Legal Advisory', 'Brief Writing', 'Mediation', 'Corporate Law', 'Client Counseling', 'Due Diligence'],
    'Arts': ['Illustration', 'Graphic Design', 'Color Theory', 'Typography', 'Adobe Creative Suite', 'Fine Arts', 'Digital Art', 'Visual Communication', 'Creative Direction', 'Sketching', 'Composition', 'Branding'],
    'Automation Testing': ['Selenium', 'Cypress', 'Test Automation', 'Appium', 'CI/CD', 'Jenkins', 'API Testing', 'Postman', 'TestNG', 'Cucumber', 'JMeter', 'Python', 'Java', 'Git'],
    'Blockchain': ['Smart Contracts', 'Solidity', 'Ethereum', 'Cryptography', 'Web3.js', 'Decentralized Apps (dApps)', 'Hyperledger', 'Consensus Algorithms', 'EVM', 'Rust', 'Golang', 'Node.js'],
    'Business Analyst': ['Requirement Gathering', 'Agile Methodology', 'SQL', 'Data Analytics', 'Tableau', 'Power BI', 'Process Modeling', 'UML', 'JIRA', 'Stakeholder Management', 'Excel', 'User Acceptance Testing (UAT)'],
    'Civil Engineer': ['AutoCAD', 'Structural Engineering', 'Project Management', 'Construction Management', 'Surveying', 'STAAD.Pro', 'Revit', 'Geotechnical Engineering', 'Cost Estimation', 'Quality Control', 'Material Testing', 'Site Supervision'],
    'Data Science': ['Machine Learning', 'Python', 'Data Visualization', 'SQL', 'Deep Learning', 'Pandas', 'TensorFlow', 'Scikit-learn', 'NLP', 'Statistics', 'R', 'Data Wrangling', 'PyTorch'],
    'Database': ['SQL', 'Database Administration', 'MySQL', 'PostgreSQL', 'Oracle', 'NoSQL', 'MongoDB', 'Data Warehousing', 'Performance Tuning', 'ETL', 'Backup & Recovery', 'Database Design'],
    'DevOps Engineer': ['AWS', 'Docker', 'Kubernetes', 'CI/CD', 'Jenkins', 'Linux', 'Terraform', 'Ansible', 'Git', 'Bash Scripting', 'Monitoring', 'Cloud Infrastructure', 'Azure'],
    'DotNet Developer': ['C#', '.NET Core', 'ASP.NET', 'MVC', 'SQL Server', 'Entity Framework', 'Web API', 'LINQ', 'JavaScript', 'Azure', 'RESTful Services', 'Microservices'],
    'ETL Developer': ['ETL', 'Data Warehousing', 'SQL', 'Informatica', 'Talend', 'Data Integration', 'Python', 'Apache Spark', 'Data Modeling', 'SSIS', 'Data Pipeline', 'Hadoop'],
    'Electrical Engineering': ['AutoCAD Electrical', 'MATLAB', 'Circuit Design', 'Power Systems', 'PLC', 'Control Systems', 'C/C++', 'Microcontrollers', 'PCB Design', 'Simulink', 'Power Electronics', 'Transformer Analysis'],
    'HR': ['Talent Acquisition', 'Employee Relations', 'Performance Management', 'HR Policies', 'Onboarding', 'Payroll Management', 'Sourcing', 'Interviewing', 'HRIS', 'Labor Laws', 'Employee Engagement', 'Training & Development'],
    'Hadoop': ['Hadoop', 'Apache Spark', 'Hive', 'Big Data', 'HDFS', 'MapReduce', 'Scala', 'Pig', 'Kafka', 'Python', 'Sqoop', 'NoSQL', 'Java'],
    'Health and fitness': ['Personal Training', 'Nutrition Planning', 'CPR/AED', 'Fitness Assessment', 'Kinesiology', 'Wellness Coaching', 'Group Fitness', 'Client Motivation', 'Anatomy', 'Dietary Guidelines', 'Rehabilitation', 'Exercise Physiology'],
    'Java Developer': ['Java', 'Spring Boot', 'Microservices', 'Hibernate', 'REST API', 'SQL', 'Git', 'Maven', 'JPA', 'Object-Oriented Programming (OOP)', 'JUnit', 'Docker', 'AWS'],
    'Mechanical Engineer': ['SolidWorks', 'AutoCAD', 'Thermodynamics', 'Fluid Mechanics', 'ANSYS', 'CAD/CAM', 'HVAC', 'Manufacturing Processes', 'Finite Element Analysis (FEA)', 'Project Management', 'Machine Design', 'Quality Assurance'],
    'Network Security Engineer': ['Cybersecurity', 'Firewalls', 'Network Administration', 'Vulnerability Assessment', 'Penetration Testing', 'Cisco', 'VPN', 'Intrusion Detection (IDS/IPS)', 'Linux Management', 'Risk Assessment', 'Cryptography', 'SIEM'],
    'Operations Manager': ['Operations Management', 'Process Improvement', 'Team Leadership', 'Supply Chain Management', 'Budgeting', 'Project Management', 'Quality Control', 'Strategic Planning', 'Inventory Management', 'Lean Six Sigma', 'Vendor Management', 'Risk Management'],
    'PMO': ['Project Management', 'Agile/Scrum', 'Risk Management', 'Stakeholder Communication', 'Resource Allocation', 'Budget Monitoring', 'JIRA', 'MS Project', 'KPI Tracking', 'Process Optimization', 'Reporting', 'Governance'],
    'Python Developer': ['Python', 'Django', 'Flask', 'REST API', 'SQL', 'PostgreSQL', 'Git', 'Docker', 'AWS', 'Linux', 'Data Structures', 'Microservices', 'Unit Testing'],
    'SAP Developer': ['SAP ABAP', 'SAP HANA', 'SAP ERP', 'Fiori', 'OData Services', 'SAP UI5', 'BAPI', 'IDoc', 'Data Dictionary', 'Module Pool Programming', 'SAP NetWeaver', 'Performance Tuning'],
    'Sales': ['B2B Sales', 'CRM', 'Lead Generation', 'Cold Calling', 'Account Management', 'Negotiation', 'Salesforce', 'Business Development', 'Client Retention', 'Sales Strategy', 'Market Research', 'Closing Skills'],
    'Testing': ['Manual Testing', 'Software Testing Life Cycle (STLC)', 'Bug Tracking', 'Test Cases', 'JIRA', 'Regression Testing', 'Quality Assurance (QA)', 'Agile', 'SQL', 'User Acceptance Testing', 'API Testing', 'Black Box Testing'],
    'Web Designing': ['HTML5', 'CSS3', 'JavaScript', 'React', 'Responsive Design', 'UI/UX', 'Bootstrap', 'Figma', 'Adobe Photoshop', 'SASS/LESS', 'Web Development', 'Wireframing', 'Typography']
}
